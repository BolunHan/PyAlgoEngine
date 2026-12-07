from cpython.unicode cimport PyUnicode_AsUTF8
from libc.stdint cimport uintptr_t

from algo_engine.base.c_allocator_protocol cimport MD_DEFAULT_ALLOCATOR
from algo_engine.base.c_intern_string cimport C_INTRA_POOL as HEAP_POOL, C_POOL as SHM_POOL

from .c_market_data cimport c_md_new, md_data_type


cdef class InternalData(MarketData):
    def __init__(
            self,
            *,
            str ticker,
            double timestamp,
            uint32_t code,
            **kwargs
    ):
        cdef md_variant* header = c_md_new(
            md_data_type.DTYPE_INTERNAL,
            PyUnicode_AsUTF8(ticker),
            timestamp,
            SHM_POOL if MD_DEFAULT_ALLOCATOR.with_shm else HEAP_POOL,
            MD_DEFAULT_ALLOCATOR
        )
        if not header:
            raise MemoryError(f'Failed to allocate memory for <{self.__class__.__name__}>.')

        header.internal.code = code

        self.header = header
        self.data_addr = <uintptr_t> header
        self.owner = True

        if kwargs:
            (<object> self).__dict__.update(kwargs)

    def __repr__(self):
        return f"<{self.__class__.__name__}>([{self.market_time:%Y-%m-%d %H:%M:%S}] {self.ticker}, code={self.code})"

    property code:
        def __get__(self):
            return self.header.internal.code


from . cimport c_market_data

c_market_data.internal_from_header = internal_from_header
