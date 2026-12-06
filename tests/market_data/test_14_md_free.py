"""The owning-free contract for market-data copies.

Contract:
    - Every ``md_variant`` is reference-counted: the creator holds the
      allocator's initial reference. The variant owns its bid/ask order books
      as allocator children, so no per-book free is needed.
    - ``c_md_free`` releases one reference; the last release frees the variant
      with its owned payload.
    - ``MarketData.__dealloc__`` releases the wrapper's own reference;
      constructed and deserialized ticks share the same ownership tree.

Oracle: the MD shared-memory arena (``/dev/shm``) must not grow across the
calls.  The leaked-copy control is expected to grow by one copy per tick: it
proves the measurement detects exactly the leak the owning free prevents.
"""

import gc
import importlib.util
import os
import pathlib
import subprocess
import sys
import sysconfig
import textwrap
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from algo_engine.base.c_allocator_protocol import MDConfigContext
from algo_engine.base.c_market_data import MarketDataBuffer
from algo_engine.base.c_market_data.c_tick import TickData, TickDataLite

SO_PATH = pathlib.Path(__file__).parent / f"c_md_free_toolkit{sysconfig.get_config_var('EXT_SUFFIX')}"

N_EVENTS = 100_000
LIMIT = 8 << 20


def _load_toolkit():
    spec = importlib.util.spec_from_file_location("c_md_free_toolkit", str(SO_PATH))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


TOOLKIT = _load_toolkit() if SO_PATH.exists() else None


def _shm_used() -> int:
    info = os.statvfs('/dev/shm')
    return (info.f_blocks - info.f_bfree) * info.f_frsize


def _tick() -> TickData:
    """A five-level full tick: the copy carries two separate order books."""
    return TickData(
        ticker='IH_MAIN',
        timestamp=1704153600.0,
        last_price=100.0,
        **{f'bid_price_{i}': 100.0 - i for i in range(1, 6)},
        **{f'bid_volume_{i}': 10.0 * i for i in range(1, 6)},
        **{f'ask_price_{i}': 100.0 + i for i in range(1, 6)},
        **{f'ask_volume_{i}': 10.0 * i for i in range(1, 6)},
    )


def _tick_buffer(copies: int) -> MarketDataBuffer:
    """One heap buffer holding ``copies`` serialized full ticks."""
    with MDConfigContext(shared=False):
        buffer = MarketDataBuffer(2, 256)
        tick = _tick()
        for _ in range(copies):
            buffer.put(tick)
        buffer.sort()
        del tick
    gc.collect()
    return buffer


@unittest.skipUnless(TOOLKIT is not None, "build with --with-tests for the md-free toolkit")
class MdFreeToolkitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.buffer = _tick_buffer(N_EVENTS)

    def test_owned_free_does_not_grow_the_arena(self):
        baseline = _shm_used()
        with MDConfigContext(shared=True):
            for idx in range(len(self.buffer)):
                TOOLKIT.release_owned(self.buffer, idx)
        grown = _shm_used() - baseline
        self.assertLess(
            grown, LIMIT,
            f'the owning free leaked {grown / 2**20:.1f} MiB over {N_EVENTS:,d} '
            f'tick copies ({grown // N_EVENTS} B/event)',
        )

    def test_leaked_copy_grows_the_arena(self):
        """Control in a fresh process: a dropped copy grows, so the oracle is sound.

        A fresh interpreter is required: the suite's earlier tests have freed
        many same-sized blocks into this process's arena, so a leak here would
        consume those free blocks and show no page growth. A child process owns
        its own SHM region, so its leak must grow tmpfs.
        """
        script = textwrap.dedent(f"""
            import gc, importlib.util, os, sys
            sys.path.insert(0, {str(REPO_ROOT)!r})
            from algo_engine.base.c_allocator_protocol import MDConfigContext
            from algo_engine.base.c_market_data import MarketDataBuffer
            from algo_engine.base.c_market_data.c_tick import TickData

            spec = importlib.util.spec_from_file_location('c_md_free_toolkit', {str(SO_PATH)!r})
            toolkit = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(toolkit)

            def shm():
                info = os.statvfs('/dev/shm')
                return (info.f_blocks - info.f_bfree) * info.f_frsize

            with MDConfigContext(shared=False):
                buffer = MarketDataBuffer(2, 256)
                tick = TickData(
                    ticker='IH_MAIN', timestamp=1704153600.0, last_price=100.0,
                    **{{f'bid_price_{{i}}': 100.0 - i for i in range(1, 6)}},
                    **{{f'bid_volume_{{i}}': 10.0 * i for i in range(1, 6)}},
                    **{{f'ask_price_{{i}}': 100.0 + i for i in range(1, 6)}},
                    **{{f'ask_volume_{{i}}': 10.0 * i for i in range(1, 6)}},
                )
                for _ in range({N_EVENTS}):
                    buffer.put(tick)
                buffer.sort()
                del tick
            gc.collect()

            baseline = shm()
            with MDConfigContext(shared=True):
                for idx in range(len(buffer)):
                    toolkit.leak_copy(buffer, idx)
            grown = shm() - baseline
            print(grown)
            sys.exit(0 if grown > {LIMIT} else 1)
        """)
        result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
        grown = int(result.stdout.strip() or 0) if result.stdout.strip().isdigit() else 0
        self.assertEqual(
            result.returncode, 0,
            f'the leaked-copy control grew only {grown / 2**20:.1f} MiB over '
            f'{N_EVENTS:,d} tick copies; the oracle did not see the leak\n'
            f'{result.stderr}',
        )


class MarketDataDeallocTests(unittest.TestCase):
    """The Python wrappers free through the same owning free."""

    def test_buffer_accessor_copies_free_their_books(self):
        buffer = _tick_buffer(N_EVENTS)
        baseline = _shm_used()
        with MDConfigContext(shared=True):
            for idx in range(len(buffer)):
                copy = buffer[idx]
                del copy
        gc.collect()
        grown = _shm_used() - baseline
        self.assertLess(
            grown, LIMIT,
            f'owned buffer accessor copies leaked {grown / 2**20:.1f} MiB',
        )

    def test_constructed_ticks_free_their_books(self):
        baseline = _shm_used()
        with MDConfigContext(shared=True):
            for _ in range(N_EVENTS):
                tick = _tick()
                del tick
        gc.collect()
        grown = _shm_used() - baseline
        self.assertLess(
            grown, LIMIT,
            f'constructed ticks leaked {grown / 2**20:.1f} MiB (or double-freed)',
        )

    def test_lite_copies_free_the_variant_only(self):
        baseline = _shm_used()
        with MDConfigContext(shared=True):
            for _ in range(N_EVENTS):
                lite = TickDataLite(
                    ticker='IH_MAIN',
                    timestamp=1704153600.0,
                    last_price=100.0,
                    bid_price=99.9,
                    bid_volume=10.0,
                    ask_price=100.1,
                    ask_volume=10.0,
                )
                del lite
        gc.collect()
        grown = _shm_used() - baseline
        self.assertLess(
            grown, LIMIT,
            f'non-tick copies leaked {grown / 2**20:.1f} MiB',
        )


if __name__ == '__main__':
    unittest.main()
