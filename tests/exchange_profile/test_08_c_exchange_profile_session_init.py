import datetime
import importlib.util
import pathlib
import struct
import sys
import sysconfig
import unittest

# Ensure the repo-tree package is imported (not an installed copy). On POSIX
# this also promotes the C symbols to the dynamic linker's global scope so the
# linkage extension can resolve EX_PROFILE at load time.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import algo_engine.exchange_profile  # noqa: F401
from algo_engine.exchange_profile.c_exchange_profile import SessionDate, SessionPhase, SessionType

SO_PATH = pathlib.Path(__file__).parent / f"c_exchange_profile_linkage{sysconfig.get_config_var('EXT_SUFFIX')}"


def _load_linkage_module():
    """Load the linkage extension by file path (built only with --with-tests)."""
    spec = importlib.util.spec_from_file_location("c_exchange_profile_linkage", str(SO_PATH))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(
    SO_PATH.exists(),
    "linkage extension not built — rebuild with: setup.py build_ext --inplace --with-tests",
)
class TestSessionGenericInit(unittest.TestCase):
    """Contract: c_session_dt_init turns any zeroed session value into a
    representable one, selected by the pointer type.

    Expected behavior:
        - session_time_t init clears every clock field and leaves phase at
          SESSION_PHASE_UNKNOWN (0), the "not set" sentinel.
        - session_date_t init writes a valid epoch date (1970-01-01) with
          SESSION_TYPE_NON_TRADING, never the unrepresentable 0000-00-00.
        - session_datetime_t init resets the embedded time and date and zeroes
          unix_ts, ts and ordinal (ordinal 0 = no session datetime yet).
        - Every initializer zeroes the whole struct first, so padding bytes are
          deterministic; the raw image is a stable hash key over 0xAA-poisoned
          memory.
        - A buffer that was initialized but never filled converts to a bound
          SessionDate and keeps ordinal UNIX_EPOCH_ORDINAL.
        - A freshly allocated market data record carries the same valid
          datetime in meta_info.dt, so wrappers never see a zeroed date.

    Oracle: struct.pack little-endian images derived from the field types
    (session_time_t and session_date_t have no padding by construction;
    session_datetime_t's padding must read as zero after init), and the
    proleptic Gregorian ordinal of the Unix epoch (719163).
    """

    UNIX_EPOCH_ORDINAL = 719163

    @classmethod
    def setUpClass(cls):
        cls.linkage = _load_linkage_module()

    def test_00_time_init_clears_to_the_unknown_sentinel(self):
        """A poisoned session_time_t initializes to all-zero bytes."""
        raw = self.linkage.session_time_init_raw()
        self.assertEqual(len(raw), 16)
        self.assertNotIn(0xAA, raw)

        elapsed, nanosecond, hour, minute, second, phase = struct.unpack("<dIBBBB", raw)
        self.assertEqual(elapsed, 0.0)
        self.assertEqual((nanosecond, hour, minute, second), (0, 0, 0, 0))
        self.assertEqual(phase, int(SessionPhase.UNKNOWN))

    def test_01_date_init_is_a_valid_epoch_date(self):
        """A poisoned session_date_t initializes to 1970-01-01, NON_TRADING."""
        raw = self.linkage.session_date_init_raw()
        self.assertNotIn(0xAA, raw)

        expected = struct.pack("<HBBH", 1970, 1, 1, int(SessionType.NON_TRADING))
        self.assertEqual(raw, expected)

    def test_02_datetime_init_resets_embedded_time_date_and_scalars(self):
        """session_datetime_t init resets the embedded time/date and the scalars."""
        time_fields, date_fields, unix_ts, ts, ordinal = self.linkage.session_datetime_init_fields()

        self.assertEqual(time_fields[:4], (0, 0, 0, 0))
        self.assertEqual(time_fields[4], 0.0)
        self.assertEqual(time_fields[5], int(SessionPhase.UNKNOWN))
        self.assertEqual(date_fields, (1970, 1, 1, int(SessionType.NON_TRADING)))
        self.assertEqual(unix_ts, 0.0)
        self.assertEqual(ts, 0.0)
        self.assertEqual(ordinal, 0)

    def test_03_initialized_date_converts_to_a_bound_session_date(self):
        """An initialized-only date adopts cleanly as a SessionDate, not a husk."""
        session_date = self.linkage.session_date_init_instance()

        self.assertIsInstance(session_date, SessionDate)
        self.assertNotIn("Unbound", repr(session_date))
        self.assertEqual(session_date.to_pydate(), datetime.date(1970, 1, 1))
        self.assertEqual(session_date.to_ordinal(), self.UNIX_EPOCH_ORDINAL)
        self.assertTrue(session_date.is_valid())
        self.assertEqual(session_date.session_type, SessionType.NON_TRADING)

    def test_04_fresh_market_data_carries_the_initialized_datetime(self):
        """c_md_new leaves a valid, unstamped session datetime in meta_info.dt."""
        time_fields, date_fields, unix_ts, ts, ordinal = self.linkage.market_data_default_dt()

        self.assertEqual(time_fields[:4], (0, 0, 0, 0))
        self.assertEqual(time_fields[4], 0.0)
        self.assertEqual(time_fields[5], int(SessionPhase.UNKNOWN))
        self.assertEqual(date_fields, (1970, 1, 1, int(SessionType.NON_TRADING)))
        self.assertEqual(unix_ts, 0.0)
        self.assertEqual(ts, 0.0)
        self.assertEqual(ordinal, 0)

    def test_05_datetime_init_zeroes_padding_for_raw_hashing(self):
        """No poison byte survives: padding is zeroed, so the image is hashable."""
        raw = self.linkage.session_datetime_init_raw()
        self.assertNotIn(0xAA, raw)

        expected = (
            struct.pack("<dIBBBB", 0.0, 0, 0, 0, 0, 0)
            + struct.pack("<HBBH", 1970, 1, 1, int(SessionType.NON_TRADING))
            + bytes(len(raw) - 22)
        )
        self.assertGreaterEqual(len(raw), 22)
        self.assertEqual(raw, expected)


if __name__ == "__main__":
    unittest.main()
