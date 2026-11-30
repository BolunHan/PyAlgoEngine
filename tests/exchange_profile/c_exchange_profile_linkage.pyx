from cpython.datetime cimport PyDateTime_GET_DAY, PyDateTime_GET_MONTH, PyDateTime_GET_YEAR, date as pydate
from libc.stdint cimport uintptr_t
from libc.stdlib cimport calloc
from libc.string cimport memset

# Windows: redirect EX_PROFILE to a pointer resolved at runtime via
# GetProcAddress (PE has no RTLD_GLOBAL-equivalent global symbol scope).
# Must precede the algo_engine cimport so the macro is defined before
# c_ex_profile_base.h's inline bodies are included. No-op on POSIX.
cdef extern from "tests/exchange_profile/c_exchange_profile_linkage_shim.h":
    int _pyx_test_resolve_ex_profile(uintptr_t module_handle)

from cbase.allocator_protocol cimport c_ap_free

from algo_engine.base.c_allocator_protocol cimport MD_DEFAULT_ALLOCATOR
from algo_engine.base.c_market_data.c_market_data cimport c_md_new, md_data_type, md_variant
from algo_engine.exchange_profile.c_exchange_profile cimport (
    SessionDate,
    c_ex_profile_session_date_init,
    c_session_dt_init,
    session_date_t,
    session_datetime_t,
    session_time_t,
)

# Resolve EX_PROFILE from the c_ex_profile_base DLL next to the imported
# package: several copies may be loaded (installed + source tree), so
# derive the DLL path from the exact module file the process imported.
# No-op on POSIX (the shim returns success; RTLD_GLOBAL resolves).
import sys
if sys.platform == "win32":
    import ctypes
    import pathlib
    import sysconfig
    import algo_engine.exchange_profile.c_exchange_profile as _c_ex  # ensure the package is loaded
    _ex_profile_dll = pathlib.Path(_c_ex.__file__).parent / f"c_ex_profile_base{sysconfig.get_config_var('EXT_SUFFIX')[:-4]}.dll"
    if not _pyx_test_resolve_ex_profile(ctypes.CDLL(str(_ex_profile_dll))._handle):
        raise ImportError("EX_PROFILE not exported by the c_ex_profile_base DLL — is the Windows build up to date?")


cpdef SessionDate pydate_to_cdate(pydate date):
    """Convert via the C interface: session_date_t init, then adopt the header."""
    cdef session_date_t * out = <session_date_t *> calloc(1, sizeof(session_date_t))
    c_ex_profile_session_date_init(out, PyDateTime_GET_YEAR(date), PyDateTime_GET_MONTH(date), PyDateTime_GET_DAY(date))
    return SessionDate.c_from_header(out, True)


cpdef int session_type_of(pydate date):
    """Resolve the session type through the shared C global (EX_PROFILE).

    This must observe the same EX_PROFILE the exchange_profile package mutates
    on activate()/deactivate() — a private copy of the global would keep
    returning the default profile's results.
    """
    cdef session_date_t out
    c_ex_profile_session_date_init(&out, PyDateTime_GET_YEAR(date), PyDateTime_GET_MONTH(date), PyDateTime_GET_DAY(date))
    return <int> out.stype


cpdef int session_date_sizeof():
    """C-side size of session_date_t, for the layout contract assertions."""
    return sizeof(session_date_t)


cpdef bytes session_date_raw_bytes(pydate date):
    """Raw memory image of a session_date_t initialized onto a 0xAA-poisoned stack buffer.

    With EX_PROFILE_SESSION_DATE_NO_PADDING every byte of the struct is a real
    field (no suffix padding), so no poison byte may survive and the image is
    fully determined by (year, month, day, stype).
    """
    cdef session_date_t out
    memset(<void*> &out, 0xAA, sizeof(out))
    c_ex_profile_session_date_init(&out, PyDateTime_GET_YEAR(date), PyDateTime_GET_MONTH(date), PyDateTime_GET_DAY(date))
    return bytes((<char*> &out)[:sizeof(out)])


cpdef bytes session_time_init_raw():
    """Raw image of the generic init on a 0xAA-poisoned session_time_t.

    session_time_t has no padding, so the image proves every clock field was
    cleared and phase carries the SESSION_PHASE_UNKNOWN sentinel.
    """
    cdef session_time_t out
    memset(<void*> &out, 0xAA, sizeof(out))
    c_session_dt_init(&out)
    return bytes((<char*> &out)[:sizeof(out)])


cpdef bytes session_date_init_raw():
    """Raw image of the generic init on a 0xAA-poisoned session_date_t.

    The date must become a valid epoch date (1970-01-01, NON_TRADING), never
    the all-zero 0000-00-00 the wrapper cannot represent.
    """
    cdef session_date_t out
    memset(<void*> &out, 0xAA, sizeof(out))
    c_session_dt_init(&out)
    return bytes((<char*> &out)[:sizeof(out)])


cpdef bytes session_datetime_init_raw():
    """Raw image of the generic init on a 0xAA-poisoned session_datetime_t.

    session_datetime_t has interior and trailing padding; the init zeroes the
    whole struct first, so every byte of the image is deterministic and the
    value is safe to hash raw.
    """
    cdef session_datetime_t out
    memset(<void*> &out, 0xAA, sizeof(out))
    c_session_dt_init(&out)
    return bytes((<char*> &out)[:sizeof(out)])


cpdef tuple session_datetime_init_fields():
    """Fields of the generic init on a 0xAA-poisoned session_datetime_t.

    Returns ((hour, minute, second, nanosecond, elapsed_seconds, phase),
    (year, month, day, stype), unix_ts, ts, ordinal).
    """
    cdef session_datetime_t out
    memset(<void*> &out, 0xAA, sizeof(out))
    c_session_dt_init(&out)
    return (
        (out.time.hour, out.time.minute, out.time.second, out.time.nanosecond,
         out.time.elapsed_seconds, out.time.phase),
        (out.date.year, out.date.month, out.date.day, out.date.stype),
        out.unix_ts, out.ts, out.ordinal,
    )


cpdef SessionDate session_date_init_instance():
    """Adopt a generic-initialized session_date_t as a bound SessionDate.

    This is the motivating contract: a buffer that was only initialized, never
    filled with a real date, must still convert to a Python date.
    """
    cdef session_date_t* out = <session_date_t*> calloc(1, sizeof(session_date_t))
    if not out:
        raise MemoryError('Failed to allocate a session_date_t.')
    c_session_dt_init(out)
    return SessionDate.c_from_header(out, True)


cpdef tuple market_data_default_dt():
    """The session datetime of a freshly allocated market data record.

    c_md_new initializes meta_info.dt, so even a record that has not been
    stamped with a timestamp carries a valid date. Returns the same shape as
    session_datetime_init_fields().
    """
    cdef md_variant* market_data = c_md_new(md_data_type.DTYPE_INTERNAL, MD_DEFAULT_ALLOCATOR)
    if not market_data:
        raise MemoryError('Failed to allocate market data.')
    cdef tuple out = (
        (market_data.meta_info.dt.time.hour, market_data.meta_info.dt.time.minute,
         market_data.meta_info.dt.time.second, market_data.meta_info.dt.time.nanosecond,
         market_data.meta_info.dt.time.elapsed_seconds, market_data.meta_info.dt.time.phase),
        (market_data.meta_info.dt.date.year, market_data.meta_info.dt.date.month,
         market_data.meta_info.dt.date.day, market_data.meta_info.dt.date.stype),
        market_data.meta_info.dt.unix_ts, market_data.meta_info.dt.ts,
        market_data.meta_info.dt.ordinal,
    )
    c_ap_free(<void*> market_data)
    return out
