from .c_market_data cimport MarketData, md_orderbook, md_variant


cdef class TickDataLite(MarketData):
    pass


cdef class OrderBook:
    cdef md_orderbook* header
    cdef bint owner
    cdef size_t iter_index

    @staticmethod
    cdef inline OrderBook c_from_header(md_orderbook* header, bint owner):
        cdef OrderBook instance = OrderBook.__new__(OrderBook)
        instance.header = header
        instance.owner = owner
        return instance

    cdef void c_sort(self)

    cdef double c_loc_volume(self, double p0, double p1)

    cdef bytes c_to_bytes(self)

    @staticmethod
    cdef OrderBook c_from_bytes(const char* data)

    cpdef tuple at_price(self, double price)

    cpdef tuple at_level(self, ssize_t idx)


cdef class TickData(MarketData):
    cdef readonly OrderBook bid
    cdef readonly OrderBook ask

    cpdef void parse(self, dict kwargs)

    cpdef TickDataLite lite(self, bint copy=?)


cdef inline object tick_lite_from_header(const md_variant* market_data, bint owner):
    cdef TickDataLite instance = TickDataLite.__new__(TickDataLite)
    instance.header = market_data
    instance.owner = owner
    return instance


cdef inline object tick_from_header(const md_variant* market_data, bint owner):
    cdef TickData instance = TickData.__new__(TickData)
    instance.header = market_data

    instance.bid = OrderBook.c_from_header(market_data.tick_data_full.bid, False)
    instance.ask = OrderBook.c_from_header(market_data.tick_data_full.ask, False)

    instance.owner = owner
    return instance
