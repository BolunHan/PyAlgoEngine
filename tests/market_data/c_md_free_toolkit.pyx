"""C-level reach into the market-data owning-free paths.

The raw accessor (``MarketDataBuffer.c_get``) and the owning free
(``c_md_free``) are cdef/static-inline surfaces, so a Cython toolkit is the
only way to exercise the replay-shaped sequence: deserialize one copy, then
release it.  The Python wrappers use the same two functions through their
dealloc implementations.
"""

from algo_engine.base.c_market_data.c_market_data cimport c_md_free, md_variant
from algo_engine.base.c_market_data.c_market_data_buffer cimport MarketDataBuffer


cpdef void release_owned(MarketDataBuffer buffer, ssize_t idx):
    """Deserialize the copy at ``idx`` and release its reference."""
    c_md_free(<md_variant*> buffer.c_get(idx))


cpdef void leak_copy(MarketDataBuffer buffer, ssize_t idx):
    """Deserialize the copy at ``idx`` and drop it without releasing it."""
    cdef const md_variant* leaked = buffer.c_get(idx)
    if not leaked:
        raise MemoryError('Failed to deserialize the market data copy.')
