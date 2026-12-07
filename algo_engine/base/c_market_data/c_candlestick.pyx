from cpython.datetime cimport PyDateTime_GET_DAY, PyDateTime_GET_MONTH, PyDateTime_GET_YEAR, date as py_date, timedelta as py_timedelta
from cpython.unicode cimport PyUnicode_AsUTF8
from libc.math cimport NAN
from libc.stdint cimport uint64_t, uintptr_t
from libc.string cimport memset

from algo_engine.base.c_allocator_protocol cimport MD_DEFAULT_ALLOCATOR
from algo_engine.base.c_intern_string cimport C_INTRA_POOL as HEAP_POOL, C_POOL as SHM_POOL
from algo_engine.exchange_profile.c_exchange_profile cimport PROFILE, c_ex_profile_session_date_init, session_datetime_t

from .c_market_data cimport c_md_new, md_data_type, md_variant


cdef class BarData(MarketData):
    def __init__(
            self,
            *,
            str ticker,
            double timestamp,
            double high_price,
            double low_price,
            double open_price,
            double close_price,
            double volume=0.0,
            double notional=0.0,
            uint64_t trade_count=0,
            double start_timestamp=0.,
            object bar_span=None,
            **kwargs
    ):
        cdef md_variant* header = c_md_new(
            md_data_type.DTYPE_BAR,
            PyUnicode_AsUTF8(ticker),
            timestamp,
            SHM_POOL if MD_DEFAULT_ALLOCATOR.with_shm else HEAP_POOL,
            MD_DEFAULT_ALLOCATOR
        )
        if not header:
            raise MemoryError(f'Failed to allocate memory for <{self.__class__.__name__}>.')

        cdef double bar_span_seconds
        if bar_span is None:
            if not start_timestamp:
                raise ValueError('Must assign either start_timestamp or bar_span or both.')
            else:
                bar_span_seconds = timestamp - start_timestamp
        else:
            if isinstance(bar_span, py_timedelta):
                bar_span_seconds = bar_span.total_seconds()
            else:
                bar_span_seconds = <double> bar_span

        # Initialize bar-specific fields
        header.bar_data.high_price = high_price
        header.bar_data.low_price = low_price
        header.bar_data.open_price = open_price
        header.bar_data.close_price = close_price
        header.bar_data.volume = volume
        header.bar_data.notional = notional
        header.bar_data.trade_count = trade_count
        header.bar_data.bar_span = bar_span_seconds

        self.header = header
        self.data_addr = <uintptr_t> header
        self.owner = True

        if kwargs:
            (<object> self).__dict__.update(kwargs)

    def __repr__(self):
        if not self.header:
            return f"<{self.__class__.__name__}>(Uninitialized)"
        return f"<{self.__class__.__name__}>([{self.market_time:%Y-%m-%d %H:%M:%S}] {self.ticker}, open={self.open_price}, high={self.high_price}, low={self.low_price}, close={self.close_price}, volume={self.volume})"

    def __setitem__(self, str key, object value):
        cdef md_variant* header = <md_variant*> self.header

        if key == 'high_price':
            header.bar_data.high_price = value
        elif key == 'low_price':
            header.bar_data.low_price = value
        elif key == 'open_price':
            header.bar_data.open_price = value
        elif key == 'close_price':
            header.bar_data.close_price = value
        elif key == 'volume':
            header.bar_data.volume = value
        elif key == 'notional':
            header.bar_data.notional = value
        elif key == 'trade_count':
            header.bar_data.trade_count = value
        else:
            raise KeyError(f'Can not set {key} to the value {value}.')

    def __getitem__(self, str key):
        if key == 'high_price':
            return self.header.bar_data.high_price
        elif key == 'low_price':
            return self.header.bar_data.low_price
        elif key == 'open_price':
            return self.header.bar_data.open_price
        elif key == 'close_price':
            return self.header.bar_data.close_price
        elif key == 'volume':
            return self.header.bar_data.volume
        elif key == 'notional':
            return self.header.bar_data.notional
        elif key == 'trade_count':
            return self.header.bar_data.trade_count
        else:
            raise KeyError(f'Can not get {key} value.')

    property high_price:
        def __get__(self):
            return self.header.bar_data.high_price

    property low_price:
        def __get__(self):
            return self.header.bar_data.low_price

    property open_price:
        def __get__(self):
            return self.header.bar_data.open_price

    property close_price:
        def __get__(self):
            return self.header.bar_data.close_price

    property volume:
        def __get__(self):
            return self.header.bar_data.volume

    property notional:
        def __get__(self):
            return self.header.bar_data.notional

    property trade_count:
        def __get__(self):
            return self.header.bar_data.trade_count

    property start_timestamp:
        def __get__(self):
            return self.header.bar_data.meta_info.dt.unix_ts - self.header.bar_data.bar_span

    property bar_span_seconds:
        def __get__(self):
            return self.header.bar_data.bar_span

    property bar_span:
        def __get__(self):
            return py_timedelta(seconds=self.header.bar_data.bar_span)

    property vwap:
        def __get__(self):
            if self.header.bar_data.volume <= 0:
                return NAN
            return self.header.bar_data.notional / self.header.bar_data.volume

    property bar_type:
        def __get__(self):
            cdef double bar_span = self.header.bar_data.bar_span
            if bar_span > 3600.0:
                return 'Hourly-Plus'
            elif bar_span == 3600.0:
                return 'Hourly'
            elif bar_span > 60.0:
                return 'Minute-Plus'
            elif bar_span == 60.0:
                return 'Minute'
            else:
                return 'Sub-Minute'

    property bar_end_time:
        def __get__(self):
            return PROFILE.c_timestamp_to_datetime(self.header.meta_info.dt.unix_ts)

    property bar_start_time:
        def __get__(self):
            return PROFILE.c_timestamp_to_datetime(self.header.meta_info.dt.unix_ts - self.header.bar_data.bar_span)


cdef class DailyBar(BarData):
    def __init__(
            self,
            *,
            str ticker,
            py_date market_date,
            double high_price,
            double low_price,
            double open_price,
            double close_price,
            double volume=0.0,
            double notional=0.0,
            uint64_t trade_count=0,
            int bar_span=1,
            **kwargs
    ):
        super().__init__(
            ticker=ticker,
            timestamp=0.,
            high_price=high_price,
            low_price=low_price,
            open_price=open_price,
            close_price=close_price,
            volume=volume,
            notional=notional,
            trade_count=trade_count,
            bar_span=bar_span,
            **kwargs
        )

        cdef md_variant* header = <md_variant*> self.header
        memset(&header.meta_info.dt, 0, sizeof(header.meta_info.dt))
        c_ex_profile_session_date_init(
            &header.meta_info.dt.date,
            PyDateTime_GET_YEAR(market_date),
            PyDateTime_GET_MONTH(market_date),
            PyDateTime_GET_DAY(market_date),
        )

    def __repr__(self) -> str:
        if not self.header:
            return f"<{self.__class__.__name__}>(Uninitialized)"
        cdef double bar_span_seconds = self.header.bar_data.bar_span
        cdef uint64_t bar_span = <uint64_t> bar_span_seconds
        if bar_span == 1:
            return f"<{self.__class__.__name__}>([{self.market_date}] {self.ticker}, open={self.open_price}, high={self.high_price}, low={self.low_price}, close={self.close_price}, volume={self.volume})"
        else:
            return f"<{self.__class__.__name__}>([{self.market_date}] {self.ticker}, span={bar_span}d, open={self.open_price}, high={self.high_price}, low={self.low_price}, close={self.close_price}, volume={self.volume})"

    property market_date:
        def __get__(self):
            cdef const session_datetime_t* dt = &self.header.meta_info.dt
            return py_date(year=dt.date.year, month=dt.date.month, day=dt.date.day)

    property market_time:
        def __get__(self):
            return self.market_date

    property bar_start_time:
        def __get__(self):
            return self.market_date - self.bar_span

    property bar_end_time:
        def __get__(self):
            return self.market_date

    property bar_span:
        def __get__(self):
            cdef double bar_span_seconds = self.header.bar_data.bar_span
            return py_timedelta(days=bar_span_seconds)

    property bar_type:
        def __get__(self):
            cdef double bar_span_seconds = self.header.bar_data.bar_span
            cdef uint64_t bar_span = <uint64_t> bar_span_seconds
            if bar_span_seconds == 1.0:
                return 'Daily'
            elif bar_span_seconds > 1.0:
                return 'Daily-Plus'
            else:
                raise ValueError(f'Invalid bar_span for {self.__class__.__name__}! Expect an int greater or equal to 1, got {bar_span_seconds}.')


from . cimport c_market_data

c_market_data.bar_from_header = bar_from_header
