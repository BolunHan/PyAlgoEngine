import copy
import gc
import unittest

from algo_engine.base.c_market_data.c_market_data_buffer import MarketDataBuffer
from algo_engine.base.c_market_data.c_tick import OrderBook, TickData
from algo_engine.base.c_market_data.c_transaction import TransactionDirection

from tests.c_state_access_toolkit import md_child_count, md_ref_count


class TestTickOwnership(unittest.TestCase):
    """The tick variant owns its order books as allocator children."""

    def _make_tick(self) -> TickData:
        return TickData(
            ticker='OWN.SH',
            timestamp=1.0,
            last_price=10.0,
            bid_price_1=9.5,
            bid_volume_1=100.0,
            ask_price_1=10.5,
            ask_volume_1=100.0,
        )

    def test_00_constructed_tick_owns_its_books(self) -> None:
        tick = self._make_tick()

        # The creator holds the only reference; the books are allocator children.
        self.assertEqual(md_ref_count(tick), 1)
        self.assertEqual(md_child_count(tick), 2)
        self.assertEqual(tick.bid.at_level(0)[0], 9.5)
        self.assertEqual(tick.ask.at_level(0)[0], 10.5)

    def test_01_deserialized_tick_owns_its_books(self) -> None:
        blob = self._make_tick().to_bytes()
        tick = TickData.from_bytes(blob)

        self.assertEqual(md_ref_count(tick), 1)
        self.assertEqual(md_child_count(tick), 2)
        self.assertEqual(tick.bid.at_level(0)[0], 9.5)

        del tick
        gc.collect()

    def test_02_lite_view_reads_the_owned_tick(self) -> None:
        tick = self._make_tick()
        lite = tick.lite(copy=False)

        self.assertEqual(lite.last_price, 10.0)
        self.assertEqual(md_ref_count(tick), 1)

    def test_03_copy_has_independent_books(self) -> None:
        blob = self._make_tick().to_bytes()
        tick = TickData.from_bytes(blob)
        clone = copy.copy(tick)

        self.assertEqual(md_ref_count(clone), 1)
        self.assertEqual(md_child_count(clone), 2)

        clone.parse({'bid_price_1': 8.0})
        self.assertEqual(clone.bid.at_level(0)[0], 8.0)
        self.assertEqual(tick.bid.at_level(0)[0], 9.5)

    def test_04_standalone_order_book_owns_its_block(self) -> None:
        book = OrderBook(
            direction=TransactionDirection.DIRECTION_LONG,
            price=[9.5, 9.0],
            volume=[100.0, 200.0],
            n_orders=[1, 1],
        )

        self.assertEqual(book.at_level(0)[0], 9.5)
        self.assertEqual(book.size, 2)

        del book
        gc.collect()

    def test_05_buffer_accessor_tick_owns_its_books(self) -> None:
        source = self._make_tick()
        buffer = MarketDataBuffer()
        buffer.put(source)

        tick = buffer[0]
        self.assertEqual(md_ref_count(tick), 1)
        self.assertEqual(md_child_count(tick), 2)
        self.assertEqual(tick.bid.at_level(0)[0], 9.5)
