from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.ref cimport Py_XDECREF, Py_XINCREF
from libc.stdlib cimport calloc, free, realloc
from libc.string cimport memset

from cbase.allocator_protocol cimport c_ap_protocol_from_ptr

from algo_engine.base.c_allocator_protocol cimport MD_DEFAULT_ALLOCATOR, MD_SHM_ALLOCATOR
from algo_engine.base.c_intern_string cimport C_INTRA_POOL as HEAP_POOL, C_POOL as SHM_POOL

from .c_market_data cimport MarketData, c_md_deserialize, c_md_serialized_size, md_ret_code


class InvalidBufferError(Exception):
    pass


class NotInSharedMemoryError(Exception):
    pass


class BufferFull(Exception):
    pass


class BufferEmpty(Exception):
    pass


class PipeTimeoutError(Exception):
    pass


class BufferCorruptedError(Exception):
    pass


cdef class MarketDataBufferCache:
    def __cinit__(self, size_t capacity, object parent):
        self.parent = parent
        self.py_array = <PyObject**> calloc(capacity, sizeof(PyObject*))
        self.c_array = <const md_variant**> calloc(capacity, sizeof(md_variant*))
        self.capacity = capacity

    def __dealloc__(self):
        cdef size_t i
        if self.py_array:
            for i in range(self.size):
                Py_XDECREF(self.py_array[i])
            free(self.py_array)

        if self.c_array:
            free(self.c_array)

    cdef int c_write_block_buffer(self, MarketDataBuffer buffer):
        # Step 1: Calculate required capacities
        cdef const md_variant* md
        cdef size_t i = 0
        cdef size_t data_cap = 0
        cdef size_t ptr_cap = self.size

        if not ptr_cap:
            return 0

        for i in range(ptr_cap):
            md = self.c_array[i]
            data_cap += c_md_serialized_size(md)

        cdef md_block_buffer* header = buffer.header
        ptr_cap += header.ptr_array.idx_tail
        data_cap += header.data_array.occupied

        # Step 2: Extend buffer if needed
        cdef int ret_code = c_md_block_buffer_extend(header, ptr_cap, data_cap)
        if ret_code == md_ret_code.MD_ERR_OOM:
            raise MemoryError("Failed to allocate new buffer for MarketDataBuffer")

        # Step 3: Copy cached data into buffer
        for i in range(self.size):
            md = self.c_array[i]
            c_md_block_buffer_put(header, md)
        return 0

    def __iter__(self):
        cdef size_t i
        for i in range(self.size):
            yield MarketData.c_from_header(self.c_array[i], False)

    def __len__(self):
        return self.size

    def __getitem__(self, ssize_t idx):
        return self.get(idx)

    def __enter__(self):
        self.clear()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if isinstance(self.parent, MarketDataBuffer):
            self.c_write_block_buffer(self.parent)
        self.clear()

    def put(self, MarketData market_data):
        cdef PyObject** py_array = self.py_array
        cdef const md_variant** c_array = self.c_array
        cdef size_t capacity = self.capacity

        if self.size >= capacity:
            capacity *= 2

            py_array = <PyObject**> realloc(py_array, capacity * sizeof(PyObject*))
            if not py_array:
                raise MemoryError("Failed to reallocate MarketDataBufferCache arrays")
            self.py_array = py_array

            c_array = <const md_variant**> realloc(c_array, capacity * sizeof(md_variant*))
            if not c_array:
                raise MemoryError("Failed to reallocate MarketDataBufferCache arrays")
            self.c_array = c_array
            self.capacity = capacity

        self.c_array[self.size] = market_data.header
        self.py_array[self.size] = <PyObject*> market_data
        Py_XINCREF(<PyObject*> market_data)
        self.size += 1

    def get(self, ssize_t idx):
        cdef ssize_t total = self.size
        if idx >= total or idx < -total:
            raise IndexError(f'{self.__class__.__name__} index {idx} out of range {total}')
        if idx < 0:
            idx += total
        cdef const md_variant* md = self.c_array[idx]
        return MarketData.c_from_header(md, False)

    def clear(self):
        cdef size_t i
        for i in range(self.size):
            Py_XDECREF(self.py_array[i])
        memset(self.py_array, 0, self.capacity * sizeof(PyObject*))
        memset(self.c_array, 0, self.capacity * sizeof(md_variant*))
        self.size = 0


cdef class MarketDataBuffer:
    __type_params__ = MarketData

    def __cinit__(self, size_t ptr_cap=MD_BUF_PTR_DEFAULT_CAP, size_t data_cap=MD_BUF_DATA_DEFAULT_CAP):
        if not ptr_cap and not data_cap:
            return

        self.header = c_md_block_buffer_new(ptr_cap, data_cap, MD_DEFAULT_ALLOCATOR)
        if not self.header:
            raise MemoryError("Failed to allocate MarketDataBuffer")

        self.owner = True
        self.iter_idx = 0

    def __dealloc__(self):
        if not self.owner:
            return

        if self.header:
            c_md_block_buffer_free(self.header)

    cdef void c_sort(self):
        cdef int ret_code = c_md_block_buffer_sort(self.header)

        if ret_code == md_ret_code.MD_OK:
            return
        elif ret_code == md_ret_code.MD_ERR_INVALID_INPUT:
            raise InvalidBufferError('Invalid buffer')
        else:
            raise RuntimeError(f'Failed to sort MarketDataBuffer, error code: {ret_code}')

    cdef void c_put(self, const md_variant* market_data):
        cdef int ret_code = c_md_block_buffer_put(self.header, market_data)

        if ret_code == md_ret_code.MD_OK:
            return
        elif ret_code == md_ret_code.MD_ERR_INVALID_INPUT:
            raise ValueError('Invalid args')
        elif ret_code == md_ret_code.MD_ERR_BUF_FULL:
            raise BufferFull('Buffer is full')
        elif ret_code == md_ret_code.MD_ERR_OOM:
            raise MemoryError(f'Failed to extend {self.__class__.__name__}')
        else:
            raise RuntimeError(f'Failed to put a MarketData into block buffer, error code: {ret_code}')

    cdef const md_variant* c_get(self, ssize_t idx):
        # The buffer stores serialized records: every access deserializes a
        # fresh md_variant. The CALLER owns that copy (free it with c_ap_free /
        # an owning MarketData view) -- never wrap it as a borrowed view, every
        # leaked copy is one block per access (a whole session's iteration
        # adds one md per event to the allocator).
        cdef ssize_t total = self.header.ptr_array.idx_tail
        if idx >= total or idx < -total:
            raise IndexError(f'{self.__class__.__name__} index {idx} out of range {total}')
        if idx < 0:
            idx += total
        cdef const char* blob = NULL
        cdef const md_variant* market_data
        cdef int ret_code = c_md_block_buffer_get(self.header, idx, &blob)
        if ret_code == md_ret_code.MD_OK:
            market_data = c_md_deserialize(blob, SHM_POOL if MD_DEFAULT_ALLOCATOR.with_shm else HEAP_POOL, MD_DEFAULT_ALLOCATOR)
            if not market_data:
                raise MemoryError('Failed to deserialize the market data copy.')
            return market_data
        elif ret_code == md_ret_code.MD_ERR_INVALID_INPUT:
            raise ValueError('Invalid args')
        elif ret_code == md_ret_code.MD_ERR_BUF_EMPTY:
            raise BufferEmpty('Buffer is empty')
        elif ret_code == md_ret_code.MD_ERR_OOR:
            raise IndexError(f'Index {idx} out of range')
        else:
            raise RuntimeError(f'c_md_block_buffer_get failed with err code: {ret_code}')

    cdef void c_clear(self):
        cdef int ret_code = c_md_block_buffer_clear(self.header)

        if ret_code == md_ret_code.MD_OK:
            return
        elif ret_code == md_ret_code.MD_ERR_INVALID_INPUT:
            raise ValueError('Invalid args')
        else:
            raise RuntimeError(f'Failed to clear MarketDataBuffer, error code: {ret_code}')

    # --- python interface ---

    def __class_getitem__(cls, type md_variant):
        ...

    def __iter__(self):
        self.c_sort()
        self.iter_idx = 0
        return self

    def __getitem__(self, ssize_t idx):
        cdef const md_variant* md = self.c_get(idx)
        return MarketData.c_from_header(md, True)

    def __len__(self):
        return self.header.ptr_array.idx_tail

    def __next__(self):
        if self.iter_idx >= self.header.ptr_array.idx_tail:
            raise StopIteration

        cdef const md_variant* md = self.c_get(self.iter_idx)
        self.iter_idx += 1
        return MarketData.c_from_header(md, True)

    def cache(self):
        return MarketDataBufferCache.__new__(MarketDataBufferCache, 4096, self)

    def put(self, MarketData market_data):
        self.c_put(market_data.header)

    def get(self, ssize_t idx):
        cdef const md_variant* md = self.c_get(idx)
        return MarketData.c_from_header(md, True)

    def sort(self):
        c_md_block_buffer_sort(self.header)

    def to_bytes(self):
        cdef size_t serialized_size = c_md_block_buffer_serialized_size(self.header)
        cdef bytes result = PyBytes_FromStringAndSize(NULL, serialized_size)
        c_md_block_buffer_serialize(self.header, <char*> result)
        return result

    @classmethod
    def from_bytes(cls, bytes data):
        cdef md_block_buffer* header = c_md_block_buffer_deserialize(<const char*> data, MD_DEFAULT_ALLOCATOR)
        if header == NULL:
            raise ValueError(
                f'Failed to deserialize <{cls.__name__}>: incompatible or corrupted blob, '
                f'expected block-buffer format v{MD_BLOCK_BUFFER_FORMAT_VERSION}.'
            )
        cdef MarketDataBuffer instance = MarketDataBuffer.__new__(MarketDataBuffer, 0, 0)
        instance.header = header
        instance.owner = True
        return instance

    property ptr_capacity:
        def __get__(self):
            return self.header.ptr_array.capacity

    property ptr_tail:
        def __get__(self):
            return self.header.ptr_array.idx_tail

    property data_capacity:
        def __get__(self):
            return self.header.data_array.capacity

    property data_tail:
        def __get__(self):
            return self.header.data_array.occupied

    property is_sorted:
        def __get__(self):
            return <bint> self.header.sorted


cdef class MarketDataRingBuffer:
    def __cinit__(self, size_t ptr_cap, size_t data_cap):
        self.header = c_md_ring_buffer_new(ptr_cap, data_cap, MD_DEFAULT_ALLOCATOR)
        if not self.header:
            raise MemoryError("Failed to allocate MarketDataBuffer")

        self.owner = True
        self.iter_idx = 0

    def __dealloc__(self):
        if not self.owner:
            return

        if self.header:
            c_md_ring_buffer_free(self.header)

    cdef bint c_is_empty(self):
        if not self.header:
            raise RuntimeError(f'{self.__class__.__name__} uninitialized')
        return c_md_ring_buffer_is_empty(self.header)

    cdef bint c_is_full(self, const md_variant* market_data):
        if not self.header:
            raise RuntimeError(f'{self.__class__.__name__} uninitialized')
        return c_md_ring_buffer_is_full(self.header, market_data)

    cdef void c_put(self, const md_variant* market_data, bint block=True, double timeout=0.0):
        cdef int ret_code = c_md_ring_buffer_put(self.header, market_data, block, timeout)

        if ret_code == md_ret_code.MD_OK:
            return
        elif ret_code == md_ret_code.MD_ERR_INVALID_INPUT:
            raise ValueError("Invalid args")
        elif ret_code == md_ret_code.MD_ERR_BUF_FULL:
            raise BufferFull('Ring buffer is full')
        elif ret_code == md_ret_code.MD_ERR_TIMEOUT:
            raise PipeTimeoutError('Timeout while putting to ring buffer')
        else:
            raise RuntimeError(f'Failed to put MarketData, error code: {ret_code}')

    cdef const md_variant* c_get(self, ssize_t idx):
        # Same ownership contract as MarketDataBuffer.c_get: the deserialized
        # copy belongs to the caller.
        cdef ssize_t total = c_md_ring_buffer_size(self.header)
        if idx >= total or idx < -total:
            raise IndexError(f'{self.__class__.__name__} index {idx} out of range {total}')
        if idx < 0:
            idx += total
        cdef const char* blob = NULL
        cdef const md_variant* market_data
        cdef int ret_code = c_md_ring_buffer_get(self.header, idx, &blob)
        if ret_code == md_ret_code.MD_OK:
            market_data = c_md_deserialize(blob, SHM_POOL if MD_DEFAULT_ALLOCATOR.with_shm else HEAP_POOL, MD_DEFAULT_ALLOCATOR)
            if not market_data:
                raise MemoryError('Failed to deserialize the market data copy.')
            return market_data
        elif ret_code == md_ret_code.MD_ERR_INVALID_INPUT:
            raise ValueError('Invalid args')
        elif ret_code == md_ret_code.MD_ERR_BUF_EMPTY:
            raise BufferEmpty('Buffer is empty')
        elif ret_code == md_ret_code.MD_ERR_OOR:
            raise IndexError(f'Index {idx} out of range')
        else:
            raise RuntimeError(f'c_md_ring_buffer_get failed with err code: {ret_code}')

    cdef const md_variant* c_listen(self, bint block=True, double timeout=0):
        cdef const char* blob = NULL
        cdef int ret_code = c_md_ring_buffer_listen(self.header, block, timeout, &blob)
        cdef const md_variant* md

        if not ret_code:
            md = c_md_deserialize(blob, SHM_POOL if MD_DEFAULT_ALLOCATOR.with_shm else HEAP_POOL, MD_DEFAULT_ALLOCATOR)
            if not md:
                raise MemoryError('Failed to deserialize the market data copy.')
            return md

        if ret_code == md_ret_code.MD_ERR_INVALID_INPUT:
            raise ValueError('Invalid args')
        elif ret_code == md_ret_code.MD_ERR_BUF_EMPTY:
            raise BufferEmpty('Empty buffer')
        elif ret_code == md_ret_code.MD_ERR_BUF_CORRUPTED:
            raise BufferCorruptedError('Corrupted buffer')
        elif ret_code == md_ret_code.MD_ERR_TIMEOUT:
            raise PipeTimeoutError('Timeout')
        else:
            raise RuntimeError(f'Failed to fetch a MarketData from buffer, error code: {ret_code}')

    def __iter__(self):
        self.iter_idx = 0
        return self

    def __getitem__(self, idx: int):
        cdef const md_variant* md = self.c_get(idx)
        return MarketData.c_from_header(md, True)

    def __len__(self):
        return c_md_ring_buffer_size(self.header)

    def __next__(self):
        cdef size_t total = c_md_ring_buffer_size(self.header)
        if self.iter_idx >= total:
            raise StopIteration
        cdef const md_variant* md = self.c_get(self.iter_idx)
        self.iter_idx += 1
        return MarketData.c_from_header(md, True)

    def put(self, MarketData market_data, bint block=True, double timeout=0.0):
        self.c_put(market_data.header, block, timeout)

    def get(self, idx: int):
        cdef const md_variant* md = self.c_get(idx)
        return MarketData.c_from_header(md, True)

    def listen(self, bint block=True, double timeout=0.0):
        cdef const md_variant* md = self.c_listen(block, timeout)
        return MarketData.c_from_header(md, True)

    property ptr_capacity:
        def __get__(self):
            return self.header.ptr_array.capacity

    property ptr_head:
        def __get__(self):
            return self.header.ptr_array.idx_head

    property ptr_tail:
        def __get__(self):
            return self.header.ptr_array.idx_tail

    property data_capacity:
        def __get__(self):
            return self.header.data_array.capacity

    property data_tail:
        def __get__(self):
            return self.header.data_array.occupied

    property is_empty:
        def __get__(self):
            return self.c_is_empty()


cdef class MarketDataConcurrentBuffer:
    def __cinit__(self, size_t n_workers, size_t capacity):
        if n_workers == capacity == 0:
            return

        self.header = c_md_concurrent_buffer_new(n_workers, capacity, MD_SHM_ALLOCATOR)
        if not self.header:
            raise MemoryError("Failed to allocate MarketDataBuffer")

        self.owner = True
        self.iter_idx = 0

    @staticmethod
    cdef inline MarketDataConcurrentBuffer c_from_header(md_concurrent_buffer* header, bint owner=False):
        cdef MarketDataConcurrentBuffer instance = MarketDataConcurrentBuffer.__new__(MarketDataConcurrentBuffer, 0, 0)
        instance.header = header
        instance.owner = owner
        return instance

    def __dealloc__(self):
        if not self.owner:
            return

        if self.header:
            c_md_concurrent_buffer_free(self.header)

    cdef bint c_is_worker_empty(self, size_t worker_id):
        if not self.header:
            raise RuntimeError(f'{self.__class__.__name__} uninitialized')
        cdef int ret_code = c_md_concurrent_buffer_is_empty(self.header, worker_id)

        if ret_code >= 0:
            return <bint> ret_code
        elif ret_code == md_ret_code.MD_ERR_OOR:
            raise IndexError(f'worker_id {worker_id} out of range {self.header.n_workers}')
        elif ret_code == md_ret_code.MD_ERR_DISABLED:
            raise ValueError(f'worker {worker_id} disabled')
        else:
            raise RuntimeError(f'c_is_worker_empty failed, err code: {ret_code}')

    cdef bint c_is_empty(self):
        if not self.header:
            raise RuntimeError(f'{self.__class__.__name__} uninitialized')
        cdef size_t worker_id
        cdef md_concurrent_buffer_worker_ctx* worker
        for worker_id in range(self.header.n_workers):
            worker = self.header.workers + worker_id
            if worker.enabled and not c_md_concurrent_buffer_is_empty(self.header, worker_id):
                return False
        return True

    cdef bint c_is_full(self):
        if not self.header:
            raise RuntimeError(f'{self.__class__.__name__} uninitialized')
        return <bint> c_md_concurrent_buffer_is_full(self.header)

    cdef void c_put(self, const md_variant* market_data, bint block=True, double timeout=0):
        cdef allocator_protocol* md_allocator = c_ap_protocol_from_ptr(market_data)
        if not md_allocator.with_shm:
            market_data = c_md_send_to_shm(<md_variant*> market_data, MD_SHM_ALLOCATOR, SHM_POOL)
        cdef int ret_code = c_md_concurrent_buffer_put(self.header, market_data, block, timeout)

        if ret_code == md_ret_code.MD_OK:
            return
        elif ret_code == md_ret_code.MD_ERR_INVALID_INPUT:
            raise ValueError("Invalid args")
        elif ret_code == md_ret_code.MD_ERR_INVALID_ALLOCATOR:
            raise NotInSharedMemoryError('Must put a shm backed market data.')
        elif ret_code == md_ret_code.MD_ERR_BUF_FULL:
            raise BufferFull(f'{self.__class__.__name__} is full')
        elif ret_code == md_ret_code.MD_ERR_TIMEOUT:
            raise PipeTimeoutError('Timeout while putting to ring buffer')
        else:
            raise RuntimeError(f'Failed to put MarketData, error code: {ret_code}')

    cdef const md_variant* c_listen(self, size_t worker_id, bint block=True, double timeout=0):
        cdef const md_variant* market_data = NULL
        cdef int ret_code = c_md_concurrent_buffer_listen(
            self.header,
            worker_id,
            block,
            timeout,
            &market_data
        )
        if not ret_code:
            return market_data

        if ret_code == md_ret_code.MD_ERR_INVALID_INPUT:
            raise ValueError('Invalid args')
        elif ret_code == md_ret_code.MD_ERR_OOR:
            raise IndexError(f'Worker_id {worker_id} out of range')
        elif ret_code == md_ret_code.MD_ERR_DISABLED:
            raise ValueError(f'Worker {worker_id} disabled')
        elif ret_code == md_ret_code.MD_ERR_BUF_EMPTY:
            raise BufferEmpty('Empty buffer')
        elif ret_code == md_ret_code.MD_ERR_TIMEOUT:
            raise PipeTimeoutError('Timeout')
        else:
            raise RuntimeError(f'Failed to fetch a MarketData from buffer, error code: {ret_code}')

    cdef void c_disable_worker(self, size_t worker_id):
        if not self.header:
            raise RuntimeError(f'{self.__class__.__name__} uninitialized')
        cdef int ret_code = c_md_concurrent_buffer_disable_worker(self.header, worker_id)

        if ret_code == md_ret_code.MD_OK:
            return
        elif ret_code == md_ret_code.MD_ERR_OOR:
            raise IndexError(f'Worker_id {worker_id} out of range')
        else:
            raise RuntimeError(f'Failed to disable worker, error code: {ret_code}')

    cdef void c_enable_worker(self, size_t worker_id):
        if not self.header:
            raise RuntimeError(f'{self.__class__.__name__} uninitialized')
        cdef int ret_code = c_md_concurrent_buffer_enable_worker(self.header, worker_id)

        if ret_code == md_ret_code.MD_OK:
            return
        elif ret_code == md_ret_code.MD_ERR_OOR:
            raise IndexError(f'Worker_id {worker_id} out of range')
        else:
            raise RuntimeError(f'Failed to enable worker, error code: {ret_code}')

    def put(self, MarketData market_data, bint block=True, double timeout=0):
        self.c_put(market_data.header, block, timeout)

    def listen(self, size_t worker_id, bint block=True, double timeout=0.0):
        cdef const md_variant* md = self.c_listen(worker_id, block, timeout)
        return MarketData.c_from_header(md, False)

    def is_worker_empty(self, size_t worker_id):
        return self.c_is_worker_empty(worker_id)

    def is_empty(self):
        return self.c_is_empty()

    def is_full(self):
        return self.c_is_full()

    def disable_worker(self, size_t worker_id):
        self.c_disable_worker(worker_id)

    def enable_worker(self, size_t worker_id):
        self.c_enable_worker(worker_id)
