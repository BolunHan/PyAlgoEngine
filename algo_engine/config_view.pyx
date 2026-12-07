# config_view.pyx - compile-time macro registry for PyAlgoEngine
#
# Exposes every overridable compile-time constant as a read-only,
# per-submodule nested mappingproxy (CONFIG) so that downstream code and
# diagnostics can inspect the build configuration at runtime.
#
# Runtime allocator state (MD_CFG_LOCKED / MD_CFG_SHARED / MD_CFG_FREELIST /
# MD_CFG_BOOK_SIZE) is NOT frozen here: it lives with the allocator protocol
# and the market-data module's runtime accessor.

from algo_engine.base.c_market_data.c_market_data cimport (
    DEBUG, BOOK_SIZE, ID_SIZE, LONG_ID_SIZE, MAX_WORKERS,
    MID_ALLOW_INT64, MID_ALLOW_INT128, LONG_MID_ALLOW_INT64, LONG_MID_ALLOW_INT128,
    DTYPE_MIN_SIZE, DTYPE_MAX_SIZE, MD_FILTER_ALL, MD_CFG_BOOK_SIZE,
)
from algo_engine.base.c_market_data.c_market_data_buffer cimport (
    MD_BUF_PTR_DEFAULT_CAP, MD_BUF_DATA_DEFAULT_CAP,
)
from algo_engine.exchange_profile.c_exchange_profile cimport (
    SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_MINUTE,
    NANOS_PER_SECOND, MICROS_PER_SECOND, UNIX_EPOCH_ORDINAL,
    EX_PROFILE_ID_SIZE, EX_PROFILE_MIN_YEAR, EX_PROFILE_MAX_YEAR, EX_PROFILE_MAX_ORDINAL,
)


# -- Internal (mutable) dict, nested per submodule -------------------------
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

    # === runtime config (snapshot at import; live state lives with its owner) ===
    'runtime': {
        'MD_CFG_BOOK_SIZE':            MD_CFG_BOOK_SIZE,
    },
}


# -- Public read-only view (nested proxies, immutable at every level) -----
from types import MappingProxyType
CONFIG = MappingProxyType({
    name: MappingProxyType(section) for name, section in _config_view.items()
})
