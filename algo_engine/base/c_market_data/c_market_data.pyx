import enum
import uuid

from libc.stdint cimport INT64_MIN, UINT64_MAX, int64_t
from libc.string cimport memcpy, memset

from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.datetime cimport datetime
from cpython.unicode cimport PyUnicode_AsUTF8AndSize, PyUnicode_FromString

from cbase.allocator_protocol cimport c_ap_free
from cbase.backports.pylong cimport PyLong_AsInt128, PyLong_AsUInt128, PyLong_FromInt128, PyLong_FromUInt128, _INT128_MIN, _UINT128_MAX
from cbase.int128 cimport c_read_int128, c_read_uint128, c_write_int128, c_write_uint128, int128_t, uint128_t

from algo_engine.base.c_allocator_protocol cimport MD_DEFAULT_ALLOCATOR
from algo_engine.base.c_intern_string cimport C_INTRA_POOL as HEAP_POOL, C_POOL as SHM_POOL, c_istr, c_istr_synced
from algo_engine.exchange_profile.c_exchange_profile cimport (
    PROFILE, SessionDate, SessionDateTime, SessionTime, c_ex_profile_unix_to_datetime, session_type,
    SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_MINUTE,
    NANOS_PER_SECOND, MICROS_PER_SECOND, UNIX_EPOCH_ORDINAL,
    EX_PROFILE_ID_SIZE, EX_PROFILE_MIN_YEAR, EX_PROFILE_MAX_YEAR, EX_PROFILE_MAX_ORDINAL,
)
from algo_engine.base.c_market_data.c_market_data_buffer cimport (
    MD_BUF_PTR_DEFAULT_CAP, MD_BUF_DATA_DEFAULT_CAP,
)


class DataType(enum.IntEnum):
    DTYPE_UNKNOWN = md_data_type.DTYPE_UNKNOWN
    DTYPE_INTERNAL = md_data_type.DTYPE_INTERNAL
    DTYPE_MARKET_DATA = md_data_type.DTYPE_MARKET_DATA
    DTYPE_TRANSACTION = md_data_type.DTYPE_TRANSACTION
    DTYPE_ORDER = md_data_type.DTYPE_ORDER
    DTYPE_TICK_LITE = md_data_type.DTYPE_TICK_LITE
    DTYPE_TICK = md_data_type.DTYPE_TICK
    DTYPE_BAR = md_data_type.DTYPE_BAR
    DTYPE_REPORT = md_data_type.DTYPE_REPORT
    DTYPE_INSTRUCTION = md_data_type.DTYPE_INSTRUCTION


cdef size_t MD_CFG_BOOK_SIZE = BOOK_SIZE


cdef class BookConfigContext(EnvConfigContext):
    cdef void c_activate(self):
        if 'book_size' in self.overrides:
            global MD_CFG_BOOK_SIZE
            self.originals['book_size'] = MD_CFG_BOOK_SIZE
            MD_CFG_BOOK_SIZE = self.overrides['book_size']

    cdef void c_deactivate(self):
        if 'book_size' in self.originals:
            global MD_CFG_BOOK_SIZE
            MD_CFG_BOOK_SIZE = self.originals.pop('book_size')


cdef BookConfigContext MD_BOOK5     = BookConfigContext(book_size=5)
cdef BookConfigContext MD_BOOK10    = BookConfigContext(book_size=10)
cdef BookConfigContext MD_BOOK20    = BookConfigContext(book_size=20)


globals()['MD_BOOK5'] = MD_BOOK5
globals()['MD_BOOK10'] = MD_BOOK10
globals()['MD_BOOK20'] = MD_BOOK20


cdef inline md_variant* c_init_buffer(md_data_type dtype, const char* ticker, double timestamp):
    cdef md_variant* market_data

    market_data = c_md_new(dtype, MD_DEFAULT_ALLOCATOR)
    if not market_data:
        raise MemoryError(f'Failed to allocate shared memory for {PyUnicode_FromString(c_md_dtype_name(dtype))}')
    cdef md_meta* meta_data = <md_meta*> market_data

    if MD_DEFAULT_ALLOCATOR.with_shm:
        if MD_DEFAULT_ALLOCATOR.with_lock:
            meta_data.ticker = c_istr_synced(SHM_POOL, ticker, 0, NULL)
        else:
            meta_data.ticker = c_istr(SHM_POOL, ticker, 0, NULL)
    else:
        if MD_DEFAULT_ALLOCATOR.with_lock:
            meta_data.ticker = c_istr_synced(HEAP_POOL, ticker, 0, NULL)
        else:
            meta_data.ticker = c_istr(HEAP_POOL, ticker, 0, NULL)

    if not meta_data.ticker:
        raise MemoryError('Failed to intern ticker string')

    meta_data.dtype = dtype
    c_ex_profile_unix_to_datetime(timestamp, &meta_data.dt)
    meta_data.dt.date.stype = session_type.SESSION_TYPE_NORMINAL
    return market_data


cdef inline const md_variant* c_deserialize_buffer(const char* src):
    cdef md_variant* market_data = <md_variant*> c_md_deserialize(src, MD_DEFAULT_ALLOCATOR)

    if not market_data:
        raise MemoryError('Failed to deserialize market data from bytes')
    cdef md_meta* meta_data = <md_meta*> market_data

    cdef const char* ticker = meta_data.ticker
    if not ticker:
        raise ValueError('Deserialized market data has null ticker string')
    # Original deserialized const char* ticker is a borrowed reference, pointed to the const char* src, so no need for freeing
    if MD_DEFAULT_ALLOCATOR.with_shm:
        if MD_DEFAULT_ALLOCATOR.with_lock:
            meta_data.ticker = c_istr_synced(SHM_POOL, ticker, 0, NULL)
        else:
            meta_data.ticker = c_istr(SHM_POOL, ticker, 0, NULL)
    else:
        if MD_DEFAULT_ALLOCATOR.with_lock:
            meta_data.ticker = c_istr_synced(HEAP_POOL, ticker, 0, NULL)
        else:
            meta_data.ticker = c_istr(HEAP_POOL, ticker, 0, NULL)

    if not meta_data.ticker:
        raise MemoryError('Failed to intern ticker string')

    return market_data


cdef inline void c_set_id(md_id* id_ptr, object id_value):
    cdef bytes id_bytes
    cdef const char* id_chars
    cdef Py_ssize_t id_len
    cdef uint128_t _uval
    cdef int128_t _ival
    cdef Py_ssize_t _nb

    memset(<void*> id_ptr, 0, sizeof(md_id))

    if id_value is None:
        # None type
        id_ptr.id_type = md_id_type.MID_UNKNOWN
    elif isinstance(id_value, int):
        if id_value >= 0:
            if id_value < UINT64_MAX and MID_ALLOW_INT64:
                # uint64_t type
                id_ptr.id_type = md_id_type.MID_UINT64
                (<uint64_t*> id_ptr.data)[0] = <uint64_t> id_value
                return
            elif id_value < _UINT128_MAX and MID_ALLOW_INT128:
                # uint128_t type
                id_ptr.id_type = md_id_type.MID_UINT128
                _nb = PyLong_AsUInt128(<PyObject*> id_value, &_uval)
                if _nb < 0:
                    raise OverflowError(f'Integer ID {id_value} out of range for uint128_t')
                c_write_uint128(<void*> id_ptr.data, _uval)
                return
            else:
                raise ValueError(f'Integer ID {id_value} is too large to fit in the ID buffer.')
        else:
            if id_value > INT64_MIN and MID_ALLOW_INT64:
                id_ptr.id_type = md_id_type.MID_INT64
                (<int64_t*> id_ptr.data)[0] = <int64_t> id_value
                return
            elif id_value > _INT128_MIN and MID_ALLOW_INT128:
                id_ptr.id_type = md_id_type.MID_INT128
                _nb = PyLong_AsInt128(<PyObject*> id_value, &_ival)
                if _nb < 0:
                    raise OverflowError(f'Integer ID {id_value} out of range for int128_t')
                c_write_int128(<void*> id_ptr.data, _ival)
                return
            else:
                raise ValueError(f'Integer ID {id_value} is too small to fit in the ID buffer.')
    elif isinstance(id_value, str):
        # str type
        id_ptr.id_type = md_id_type.MID_STRING
        id_chars = PyUnicode_AsUTF8AndSize(id_value, &id_len)
        if id_len <= ID_SIZE:
            memcpy(<void*> id_ptr.data, id_chars, id_len)
            return
        else:
            raise ValueError(f'String ID {id_value} is too long to fit in the ID buffer.')
    elif isinstance(id_value, bytes):
        # bytes type
        id_ptr.id_type = md_id_type.MID_BYTE
        id_chars = <const char*> id_value
        id_len = len(id_value)
        if id_len <= ID_SIZE:
            memcpy(<void*> id_ptr.data, id_chars, id_len)
            return
        else:
            raise ValueError(f'Byte ID {id_value} is too long to fit in the ID buffer.')
    elif isinstance(id_value, uuid.UUID):
        # uuid type
        id_ptr.id_type = md_id_type.MID_UUID
        id_bytes = id_value.bytes_le
        if MID_ALLOW_INT128:
            memcpy(<void*> id_ptr.data, <const char*> id_bytes, 16)
            return
        else:
            raise ValueError(f'UUID ID {id_value} is too long to fit in the ID buffer.')
    else:
        raise TypeError(f'Unsupported id type {type(id_value).__name__}.')


cdef object c_get_id(const md_id* id_ptr):
    cdef uint128_t _uv
    cdef int128_t _iv

    if id_ptr.id_type == md_id_type.MID_UNKNOWN:
        return None
    elif id_ptr.id_type == md_id_type.MID_UINT64:
        return (<uint64_t*> id_ptr.data)[0]
    elif id_ptr.id_type == md_id_type.MID_INT64:
        return (<int64_t*> id_ptr.data)[0]
    elif id_ptr.id_type == md_id_type.MID_UINT128:
        _uv = c_read_uint128(<const void*> id_ptr.data)
        return PyLong_FromUInt128(_uv)
    elif id_ptr.id_type == md_id_type.MID_INT128:
        _iv = c_read_int128(<const void*> id_ptr.data)
        return PyLong_FromInt128(_iv)
    elif id_ptr.id_type == md_id_type.MID_STRING:
        return PyUnicode_FromString(&id_ptr.data[0])
    elif id_ptr.id_type == md_id_type.MID_BYTE:
        return PyBytes_FromStringAndSize(&id_ptr.data[0], ID_SIZE).rstrip(b'\0')
    elif id_ptr.id_type == md_id_type.MID_UUID:
        return uuid.UUID(bytes_le=id_ptr.data[:16])
    raise ValueError(f'Cannot decode the id buffer with type {id_ptr.id_type}.')


cdef inline void c_set_long_id(long_md_id* id_ptr, object id_value):
    cdef bytes id_bytes
    cdef const char* id_chars
    cdef Py_ssize_t id_len
    cdef uint128_t _uval
    cdef int128_t _ival
    cdef Py_ssize_t _nb

    memset(<void*> id_ptr, 0, sizeof(long_md_id))

    if id_value is None:
        # None type
        id_ptr.id_type = md_id_type.MID_UNKNOWN
    elif isinstance(id_value, int):
        if id_value >= 0:
            if id_value < UINT64_MAX and MID_ALLOW_INT64:
                # uint64_t type
                id_ptr.id_type = md_id_type.MID_UINT64
                (<uint64_t*> id_ptr.data)[0] = <uint64_t> id_value
                return
            elif id_value < _UINT128_MAX and MID_ALLOW_INT128:
                # uint128_t type
                id_ptr.id_type = md_id_type.MID_UINT128
                _nb = PyLong_AsUInt128(<PyObject*> id_value, &_uval)
                if _nb < 0:
                    raise OverflowError(f'Integer ID {id_value} out of range for uint128_t')
                c_write_uint128(<void*> id_ptr.data, _uval)
                return
            else:
                raise ValueError(f'Integer ID {id_value} is too large to fit in the ID buffer.')
        else:
            if id_value > INT64_MIN and MID_ALLOW_INT64:
                id_ptr.id_type = md_id_type.MID_INT64
                (<int64_t*> id_ptr.data)[0] = <int64_t> id_value
                return
            elif id_value > _INT128_MIN and MID_ALLOW_INT128:
                id_ptr.id_type = md_id_type.MID_INT128
                _nb = PyLong_AsInt128(<PyObject*> id_value, &_ival)
                if _nb < 0:
                    raise OverflowError(f'Integer ID {id_value} out of range for int128_t')
                c_write_int128(<void*> id_ptr.data, _ival)
                return
            else:
                raise ValueError(f'Integer ID {id_value} is too small to fit in the ID buffer.')
    elif isinstance(id_value, str):
        # str type
        id_ptr.id_type = md_id_type.MID_STRING
        id_chars = PyUnicode_AsUTF8AndSize(id_value, &id_len)
        if id_len <= LONG_ID_SIZE:
            memcpy(<void*> id_ptr.data, id_chars, id_len)
            return
        else:
            raise ValueError(f'String ID {id_value} is too long to fit in the ID buffer.')
    elif isinstance(id_value, bytes):
        # bytes type
        id_ptr.id_type = md_id_type.MID_BYTE
        id_chars = <const char*> id_value
        id_len = len(id_value)
        if id_len <= LONG_ID_SIZE:
            memcpy(<void*> id_ptr.data, id_chars, id_len)
            return
        else:
            raise ValueError(f'Byte ID {id_value} is too long to fit in the ID buffer.')
    elif isinstance(id_value, uuid.UUID):
        # uuid type
        id_ptr.id_type = md_id_type.MID_UUID
        id_bytes = id_value.bytes_le
        if MID_ALLOW_INT128:
            memcpy(<void*> id_ptr.data, <const char*> id_bytes, 16)
            return
        else:
            raise ValueError(f'UUID ID {id_value} is too long to fit in the ID buffer.')
    else:
        raise TypeError(f'Unsupported id type {type(id_value).__name__}.')


cdef inline object c_get_long_id(const long_md_id* id_ptr):
    cdef uint128_t _uv
    cdef int128_t _iv

    if id_ptr.id_type == md_id_type.MID_UNKNOWN:
        return None
    elif id_ptr.id_type == md_id_type.MID_UINT64:
        return (<uint64_t*> id_ptr.data)[0]
    elif id_ptr.id_type == md_id_type.MID_INT64:
        return (<int64_t*> id_ptr.data)[0]
    elif id_ptr.id_type == md_id_type.MID_UINT128:
        _uv = c_read_uint128(<const void*> id_ptr.data)
        return PyLong_FromUInt128(_uv)
    elif id_ptr.id_type == md_id_type.MID_INT128:
        _iv = c_read_int128(<const void*> id_ptr.data)
        return PyLong_FromInt128(_iv)
    elif id_ptr.id_type == md_id_type.MID_STRING:
        return PyUnicode_FromString(&id_ptr.data[0])
    elif id_ptr.id_type == md_id_type.MID_BYTE:
        return PyBytes_FromStringAndSize(&id_ptr.data[0], LONG_ID_SIZE).rstrip(b'\0')
    elif id_ptr.id_type == md_id_type.MID_UUID:
        return uuid.UUID(bytes_le=id_ptr.data[:16])
    raise ValueError(f'Cannot decode the id buffer with type {id_ptr.id_type}.')


cdef class MarketData:
    def __dealloc__(self):
        if not self.owner:
            return

        if self.header:
            # The owning free releases the variant and every payload block it
            # owns (a full tick's bid/ask books). A subclass that owns those
            # books through its Python wrappers detaches them first and then
            # calls c_md_free itself, leaving this header NULL for the base.
            c_md_free(<md_variant*> self.header)

    def __reduce__(self):
        return MarketData.from_bytes, (self.to_bytes(),), (<object> self).__dict__

    def __setstate__(self, state):
        if state:
            (<object> self).__dict__.update(state)

    def __copy__(self):
        cdef md_data_type dtype = self.header.meta_info.dtype
        cdef md_variant* header = c_md_new(dtype, MD_DEFAULT_ALLOCATOR)
        cdef size_t size = c_md_get_size(self.header.meta_info.dtype)
        memcpy(<void*> header, <void*> self.header, size)
        cdef MarketData instance = MarketData.c_from_header(header, True)
        (<object> instance).__dict__.update((<object> self).__dict__)
        return instance

    @staticmethod
    cdef inline object c_from_header(const md_variant* market_data, bint owner=False):
        cdef md_data_type dtype = market_data.meta_info.dtype

        if dtype == md_data_type.DTYPE_INTERNAL:
            return internal_from_header(market_data, owner)
        elif dtype == md_data_type.DTYPE_TRANSACTION:
            return transaction_from_header(market_data, owner)
        elif dtype == md_data_type.DTYPE_ORDER:
            return order_from_header(market_data, owner)
        elif dtype == md_data_type.DTYPE_TICK_LITE:
            return tick_lite_from_header(market_data, owner)
        elif dtype == md_data_type.DTYPE_TICK:
            return tick_from_header(market_data, owner)
        elif dtype == md_data_type.DTYPE_BAR:
            return bar_from_header(market_data, owner)
        elif dtype == md_data_type.DTYPE_REPORT:
            return report_from_header(market_data, owner)
        elif dtype == md_data_type.DTYPE_INSTRUCTION:
            return instruction_from_header(market_data, owner)
        else:
            raise NotImplementedError()

    cdef inline size_t c_get_size(self):
        cdef md_data_type dtype = self.header.meta_info.dtype
        cdef size_t size = c_md_get_size(dtype)
        if not size:
            raise ValueError(f'Unknown data type {dtype}')
        return size

    cdef inline str c_dtype_name(self):
        cdef md_data_type dtype = self.header.meta_info.dtype
        cdef const char* dtype_name = c_md_dtype_name(dtype)
        if not dtype_name:
            raise ValueError(f'Unknown data type {dtype}')
        return PyUnicode_FromString(dtype_name)

    cdef inline void c_to_bytes(self, char* out):
        c_md_serialize(self.header, out)

    @staticmethod
    cdef inline const md_variant* c_from_bytes(bytes data):
        return c_deserialize_buffer(<const char*> data)

    @staticmethod
    def buffer_size(md_data_type dtype):
        cdef size_t size = c_md_get_size(dtype)
        if not size:
            raise ValueError(f'Unknown data type {dtype}')
        return size

    def to_bytes(self) -> bytes:
        cdef size_t size = c_md_serialized_size(self.header)
        cdef bytes data = PyBytes_FromStringAndSize(NULL, size)
        c_md_serialize(self.header, <char*> data)
        return data

    @classmethod
    def from_bytes(cls, bytes data):
        cdef const md_variant* header = MarketData.c_from_bytes(data)
        cdef MarketData instance = MarketData.c_from_header(header, owner=True)
        return instance

    @staticmethod
    def from_ptr(uintptr_t addr):
        cdef const md_variant* header = <const md_variant*> addr
        cdef MarketData instance = MarketData.c_from_header(header, owner=False)
        return instance

    property ticker:
        def __get__(self):
            if self.header.meta_info.ticker:
                return PyUnicode_FromString(self.header.meta_info.ticker)
            return None

        def __set__(self, str value):
            cdef md_variant* header = <md_variant*> self.header
            if value is None:
                header.meta_info.ticker = NULL
                return
            cdef Py_ssize_t length
            cdef const char* scr = PyUnicode_AsUTF8AndSize(value, &length)
            cdef const char* istr = c_istr_synced(SHM_POOL if MD_DEFAULT_ALLOCATOR.with_shm else HEAP_POOL, scr, length, NULL)
            header.meta_info.ticker = istr

    property timestamp:
        def __get__(self):
            return self.header.meta_info.dt.unix_ts

    property session_time:
        def __get__(self):
            return SessionTime.c_from_header(&self.header.meta_info.dt.time, False)

    property session_date:
        def __get__(self):
            return SessionDate.c_from_header(&self.header.meta_info.dt.date, False)

    property session_datetime:
        def __get__(self):
            return SessionDateTime.c_from_header(<session_datetime_t*> &self.header.meta_info.dt, False)

    property dtype:
        def __get__(self):
            return DataType(self.header.meta_info.dtype)

    property topic:
        def __get__(self):
            return f'{self.ticker}.{self.c_dtype_name()}'

    property market_time:
        def __get__(self):
            cdef const session_datetime_t* dt = &self.header.meta_info.dt
            return datetime(dt.date.year, dt.date.month, dt.date.day, dt.time.hour, dt.time.minute, dt.time.second, dt.time.nanosecond // 1000, PROFILE.time_zone)

    property market_price:
        def __get__(self):
            return c_md_get_price(self.header)

    property price:
        def __get__(self):
            return c_md_get_price(self.header)

    property address:
        def __get__(self):
            if self.header:
                return f'{<uintptr_t> self.header:#0x}'
            return None


cdef class FilterMode:
    # Class-level constants for flags
    AUTO        = FilterMode.__new__(FilterMode, md_filter_flag.MD_FILTER_AUTO)
    NO_INTERNAL = FilterMode.__new__(FilterMode, md_filter_flag.MD_FILTER_NO_INTERNAL)
    NO_CANCEL   = FilterMode.__new__(FilterMode, md_filter_flag.MD_FILTER_NO_CANCEL)
    NO_AUCTION  = FilterMode.__new__(FilterMode, md_filter_flag.MD_FILTER_NO_AUCTION)
    NO_BREAK    = FilterMode.__new__(FilterMode, md_filter_flag.MD_FILTER_NO_BREAK)
    NO_ORDER    = FilterMode.__new__(FilterMode, md_filter_flag.MD_FILTER_NO_ORDER)
    NO_TRADE    = FilterMode.__new__(FilterMode, md_filter_flag.MD_FILTER_NO_TRADE)
    NO_TICK     = FilterMode.__new__(FilterMode, md_filter_flag.MD_FILTER_NO_TICK)

    def __cinit__(self, md_filter_flag value):
        self.value = value
        self.frozen = True

    @staticmethod
    cdef inline bint c_mask_data(const md_variant* market_data, md_filter_flag filter_mode):
        cdef c_bool passed = c_md_filter(market_data, filter_mode)
        return passed

    cdef inline void c_enable_flag(self, md_filter_flag flag_to_enable):
        c_md_filter_enable(&self.value, flag_to_enable)

    cdef inline void c_disable_flag(self, md_filter_flag flag_to_disable):
        c_md_filter_disable(&self.value, flag_to_disable)

    cdef list c_get_flags(self):
        cdef flags = []
        cdef md_filter_flag flag = self.value
        if md_filter_flag.MD_FILTER_AUTO & flag:
            flags.append("AUTO")
        if md_filter_flag.MD_FILTER_NO_INTERNAL & flag:
            flags.append("NO_INTERNAL")
        if md_filter_flag.MD_FILTER_NO_CANCEL & flag:
            flags.append("NO_CANCEL")
        if md_filter_flag.MD_FILTER_NO_AUCTION & flag:
            flags.append("NO_AUCTION")
        if md_filter_flag.MD_FILTER_NO_BREAK & flag:
            flags.append("NO_BREAK")
        if md_filter_flag.MD_FILTER_NO_ORDER & flag:
            flags.append("NO_ORDER")
        if md_filter_flag.MD_FILTER_NO_TRADE & flag:
            flags.append("NO_TRADE")
        if md_filter_flag.MD_FILTER_NO_TICK & flag:
            flags.append("NO_TICK")
        return flags

    # === Python Interfaces ===

    def __int__(self):
        return self.value

    def __eq__(self, md_filter_flag other):
        return self.value == other

    def __or__(self, md_filter_flag other):
        return FilterMode.__new__(FilterMode, self.value | other)

    def __and__(self, md_filter_flag other):
        return FilterMode.__new__(FilterMode, self.value & other)

    def __xor__(self, md_filter_flag other):
        return FilterMode.__new__(FilterMode, self.value ^ other)

    def __ior__(self, md_filter_flag other):
        if self.frozen:
            raise ValueError('Cannot modify a frozen FilterMode instance. Create a new instance instead.')
        self.value = <md_filter_flag> (self.value | other)
        return self

    def __iand__(self, md_filter_flag other):
        if self.frozen:
            raise ValueError('Cannot modify a frozen FilterMode instance. Create a new instance instead.')
        self.value = <md_filter_flag> (self.value & other)
        return self

    def __ixor__(self, md_filter_flag other):
        if self.frozen:
            raise ValueError('Cannot modify a frozen FilterMode instance. Create a new instance instead.')
        self.value = <md_filter_flag> (self.value ^ other)
        return self

    def __invert__(self):
        # Invert all known bits except AUTO, then preserve the original AUTO bit.
        # AUTO is a meta-flag — it should not be toggled by inversion.
        cdef md_filter_flag auto_bit = <md_filter_flag> (self.value & md_filter_flag.MD_FILTER_AUTO)
        inverted_value = ~self.value & (
            md_filter_flag.MD_FILTER_NO_INTERNAL |
            md_filter_flag.MD_FILTER_NO_CANCEL |
            md_filter_flag.MD_FILTER_NO_AUCTION |
            md_filter_flag.MD_FILTER_NO_BREAK |
            md_filter_flag.MD_FILTER_NO_ORDER |
            md_filter_flag.MD_FILTER_NO_TRADE |
            md_filter_flag.MD_FILTER_NO_TICK
        )
        return FilterMode.__new__(FilterMode, inverted_value | auto_bit)

    def __contains__(self, md_filter_flag other):
        return (self.value & other) == other

    def __repr__(self):
        return f"<{self.__class__.__name__}: {self.value:#0x}>({self.name})"

    def __dir__(self):
        return [
            'name', 'flags', 'value',
            '__int__', '__eq__', '__or__', '__and__', '__xor__', '__ior__', '__iand__', '__ixor__', '__invert__', '__contains__',
            'all', 'get_flags', 'enable_flags', 'disable_flag', 'mask_data'
        ]

    def __class_getitem__(cls, md_filter_flag value):
        return cls.__new__(cls, value)

    @classmethod
    def all(cls):
        return FilterMode.__new__(FilterMode, MD_FILTER_ALL)

    def get_flags(self):
        return self.c_get_flags()

    cpdef bint enable_flags(self, md_filter_flag flag_to_enable):
        if self.frozen:
            raise ValueError('Cannot modify a frozen FilterMode instance. Create a new instance instead.')
        c_md_filter_enable(&self.value, flag_to_enable)

    cpdef bint disable_flag(self, md_filter_flag flag_to_disable):
        if self.frozen:
            raise ValueError('Cannot modify a frozen FilterMode instance. Create a new instance instead.')
        c_md_filter_disable(&self.value, flag_to_disable)

    cpdef bint mask_data(self, MarketData market_data):
        cdef c_bool passed = c_md_filter(market_data.header, self.value)
        return passed

    cpdef void freeze(self):
        self.frozen = True

    cpdef void unfreeze(self):
        self.frozen = False

    property name:
        def __get__(self):
            return '|'.join(self.c_get_flags()) or 'None'

    property flags:
        def __get__(self):
            cdef flags = []
            cdef md_filter_flag flag = self.value
            if md_filter_flag.MD_FILTER_AUTO & flag:
                flags.append(FilterMode.AUTO)
            if md_filter_flag.MD_FILTER_NO_INTERNAL & flag:
                flags.append(FilterMode.NO_INTERNAL)
            if md_filter_flag.MD_FILTER_NO_CANCEL & flag:
                flags.append(FilterMode.NO_CANCEL)
            if md_filter_flag.MD_FILTER_NO_AUCTION & flag:
                flags.append(FilterMode.NO_AUCTION)
            if md_filter_flag.MD_FILTER_NO_BREAK & flag:
                flags.append(FilterMode.NO_BREAK)
            if md_filter_flag.MD_FILTER_NO_ORDER & flag:
                flags.append(FilterMode.NO_ORDER)
            if md_filter_flag.MD_FILTER_NO_TRADE & flag:
                flags.append(FilterMode.NO_TRADE)
            if md_filter_flag.MD_FILTER_NO_TICK & flag:
                flags.append(FilterMode.NO_TICK)
            return flags


# -- Config View -----------------------------------------------------------
# Compile-time macro registry — nested, read-only mapping proxy (v0.12.1).
# Runtime allocator state (MD_CFG_LOCKED / MD_CFG_SHARED / MD_CFG_FREELIST /
# MD_CFG_BOOK_SIZE) is available directly from MD_DEFAULT_ALLOCATOR and the
# module-level cdef globals; they are NOT frozen here.

cdef dict _config_view = {
    # === market data config ===
    'market_data': {
        'DEBUG':                       DEBUG,
        'BOOK_SIZE':                   BOOK_SIZE,
        'ID_SIZE':                     ID_SIZE,
        'LONG_ID_SIZE':                LONG_ID_SIZE,
        'MAX_WORKERS':                 MAX_WORKERS,
        'MID_ALLOW_INT64':             MID_ALLOW_INT64,
        'MID_ALLOW_INT128':            MID_ALLOW_INT128,
        'LONG_MID_ALLOW_INT64':        LONG_MID_ALLOW_INT64,
        'LONG_MID_ALLOW_INT128':       LONG_MID_ALLOW_INT128,
        'DTYPE_MIN_SIZE':              DTYPE_MIN_SIZE,
        'DTYPE_MAX_SIZE':              DTYPE_MAX_SIZE,
        'MD_FILTER_ALL':               <int> MD_FILTER_ALL,
    },

    # === market data buffer ===
    'market_data_buffer': {
        'MD_BUF_PTR_DEFAULT_CAP':      MD_BUF_PTR_DEFAULT_CAP,
        'MD_BUF_DATA_DEFAULT_CAP':     MD_BUF_DATA_DEFAULT_CAP,
    },

    # === exchange profile ===
    'exchange_profile': {
        'SECONDS_PER_DAY':             SECONDS_PER_DAY,
        'SECONDS_PER_HOUR':            SECONDS_PER_HOUR,
        'SECONDS_PER_MINUTE':          SECONDS_PER_MINUTE,
        'NANOS_PER_SECOND':            NANOS_PER_SECOND,
        'MICROS_PER_SECOND':           MICROS_PER_SECOND,
        'UNIX_EPOCH_ORDINAL':          UNIX_EPOCH_ORDINAL,
        'EX_PROFILE_ID_SIZE':          EX_PROFILE_ID_SIZE,
        'EX_PROFILE_MIN_YEAR':         EX_PROFILE_MIN_YEAR,
        'EX_PROFILE_MAX_YEAR':         EX_PROFILE_MAX_YEAR,
        'EX_PROFILE_MAX_ORDINAL':      EX_PROFILE_MAX_ORDINAL,
    },
}

from types import MappingProxyType
CONFIG = MappingProxyType({
    name: MappingProxyType(section) for name, section in _config_view.items()
})
globals()['CONFIG'] = CONFIG


# -- Runtime config accessor (reads live cdef globals) --------------------
class _RuntimeMarketDataConfig:
    """Property-based accessor for MD_CFG_BOOK_SIZE (may change at runtime)."""
    @property
    def MD_CFG_BOOK_SIZE(self):
        return MD_CFG_BOOK_SIZE


RUNTIME_MD_CONFIG = _RuntimeMarketDataConfig()
