import ctypes
import enum
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Self
from warnings import deprecated

from cbase.env import EnvConfigContext

from ...exchange_profile import SessionDate, SessionDateTime, SessionTime


@dataclass
class ValueRange:
    lo: int
    hi: int


UINTPTR_MAX = ctypes.c_void_p(-1).value
SIZE_MAX = ctypes.c_size_t(-1).value
uintptr_t = Annotated[int, ValueRange(0, UINTPTR_MAX), ctypes.c_void_p]
size_t = Annotated[int, ValueRange(0, SIZE_MAX), ctypes.c_size_t]


class DataType(enum.IntEnum):
    """Enum representing different market data types."""
    DTYPE_UNKNOWN: DataType
    DTYPE_INTERNAL: DataType
    DTYPE_MARKET_DATA: DataType
    DTYPE_TRANSACTION: DataType
    DTYPE_ORDER: DataType
    DTYPE_TICK_LITE: DataType
    DTYPE_TICK: DataType
    DTYPE_BAR: DataType
    DTYPE_REPORT: DataType
    DTYPE_INSTRUCTION: DataType


class BookConfigContext(EnvConfigContext):
    pass


class MarketData(object):
    """
    Base class for all market data types.

    This includes ``InternalData``, ``TransactionData``, ``OrderData``, ``BarData``, ``TickData``, and ``TickDataLite``.
    Also includes the ``ReportData`` and ``InstructionData`` for trade reporting and instructions.

    Any field in the underlying buffer cannot be set directly to avoid accidental reversed contamination.

    This is a python wrapper of the underlying C struct buffer.

    By default, the ticker field is interned.

    The initializing of a MarketData instance creates a new underlying data buffer, in a way defined by environment configuration.
    - If MD_SHARED is set, the buffer is allocated from shared memory. Defaults to True
    - If MD_LOCKED is set, the buffer initialization is thread-safe. Defaults to False
    - If MD_FREELIST is set, the uses a freelist when deallocating buffer. Note that MD_SHARED enforces its own freelist. Defaults to True.

    To config the environment for a block of code, use the EnvConfigContext as a context manager or decorator.
    e.g.
    >>> from algo_engine.base import InternalData, MD_SHARED, MD_LOCKED
    >>> with MD_SHARED | MD_LOCKED:
    ...     data = InternalData(...)

    Or as a decorator:

    >>> @(MD_SHARED | MD_LOCKED)
    ... def create_data(...) -> InternalData:
    ...     return InternalData(...)

    Attributes:
        owner (bool): Whether this instance owns the underlying data buffer.
        data_addr (uintptr_t): Internal address of the underlying data buffer.
    """

    owner: bool
    data_addr: uintptr_t

    def __init__(self) -> None:
        """
        Initialize an uninitialized empty MarketData instance.

        Should not be called directly.

        Use subclass constructors instead.
        """
        ...

    def __reduce__(self):
        """Support for pickle protocol."""
        ...

    def __setstate__(self, state):
        """Support for pickle protocol, for attributes, which not in the underlying buffer, assigned with python interface."""
        ...

    def __copy__(self):
        """
        Create a deep copy of the market data instance.

        The underlying buffer is also copied, but local-process only.
        Use ENV_SHARED context to initialize a market_data in shared memory.

        Returns:
            New instance with copied underlying buffer
        """
        ...

    @staticmethod
    def buffer_size(dtype: DataType) -> size_t:
        """
        Get the size of the underlying buffer for a given DataType.

        Args:
            dtype: DataType enum value

        Returns:
            Size of the buffer in bytes
        """
        ...

    def to_bytes(self) -> bytes:
        """
        Serialize the market data instance to bytes.

        Returns:
            Byte representation of the data
        """
        ...

    @classmethod
    def from_bytes(cls, data: bytes) -> Self:
        """
        Reconstruct a market data instance from bytes.

        Args:
            data: Serialized byte data

        Returns:
            Reconstructed market data instance
        """
        ...

    @staticmethod
    def from_ptr(ptr: uintptr_t) -> MarketData:  # undocumented
        """
        Reconstruct a MarketData instance from a raw pointer.

        Args:
            ptr: Pointer address to the underlying data buffer

        Returns:
            MarketData instance wrapping the buffer at the given pointer
        """
        ...

    @property
    def ticker(self) -> str:
        """Get the financial instrument identifier."""
        ...

    @property
    def timestamp(self) -> float:
        """
        Get the Unix timestamp of this market data.

        Note: Represents the "last time" (not start time) to prevent future data issues.
        Date-only records (``DailyBar``) return 0.0; their date lives in
        ``session_datetime.date``.
        """
        ...

    @property
    def session_time(self) -> SessionTime:
        """Get the Pre-calculated SessionTime object representing the session time of this market data."""
        ...

    @property
    def session_date(self) -> SessionDate:
        """Get the Pre-calculated SessionDate object representing the session date of this market data."""
        ...

    @property
    def session_datetime(self) -> SessionDateTime:
        """Get the Pre-calculated SessionDateTime object representing the session date and time of this market data."""
        ...

    @property
    def dtype(self) -> int:
        """Get the DataType int value for this market data class."""
        ...

    @property
    def topic(self) -> str:
        """
        Get the topic string identifying this market data.

        Example: "000016.SH.TickData"
        """
        ...

    @property
    def market_time(self) -> datetime:
        """
        Get the timestamp as a Python datetime object.

        The market_time is subjected to the timezone info. If necessary, set the tz in PROFILE.

        """
        ...

    @property
    def market_price(self) -> float:
        """
        Get the record's representative price.

        This is not a market-price guarantee:
        - TradeData / TransactionData: the trade price (a cancel report is
          not a trade);
        - TickData / TickDataLite: the tick's last price, which may be NaN;
        - BarData: the close price;
        - OrderData / TradeInstruction: the record's own limit price, NOT a
          market price;
        - InternalData and unknown records: 0.0.

        Gate on the concrete type before feeding this into a market-price
        aggregate. The C level exposes ``c_md_get_last_price`` for that.
        """
        ...

    @property
    def price(self) -> float:
        """Alias of market_price; the same type-dependent caveats apply."""
        ...

    @property
    def address(self) -> str | None:
        """Get hex address of the underlying data buffer. None if not initialized."""
        ...


class FilterMode(object):
    """
    A pseudo-IntEnum bitmask class for filtering different types of market data.

    Each filter flag corresponds to a specific type of market data:
    - AUTO: Empty placeholder, for subsequential process to update. with this flag on, the value of this FilterMode instance can be altered.
    - NO_INTERNAL: Filter out InternalData messages
    - NO_CANCEL: Filter out TransactionData messages with cancel actions
    - NO_AUCTION: Filter out open-call-auction, close-call-auction messages
    - NO_BREAK: Filter out pre-open, closed, session-break and session-suspended messages
    - NO_ORDER: Filter out all OrderData messages
    - NO_TRADE: Filter out all TransactionData messages
    - NO_TICK: Filter out all TickData messages
    """

    AUTO: FilterMode
    NO_INTERNAL: FilterMode
    NO_CANCEL: FilterMode
    NO_AUCTION: FilterMode
    NO_BREAK: FilterMode
    NO_ORDER: FilterMode
    NO_TRADE: FilterMode
    NO_TICK: FilterMode

    def __init__(self, value: int) -> None:
        """Initialize the filter with a bitmask value.

        Args:
            value: Initial bitmask value.
        """
        ...

    def __int__(self) -> int:
        """Get the integer value of the filter.

        Returns:
            int: The integer bitmask value
        """
        ...

    def __eq__(self, other: int | FilterMode) -> bool:
        """Check if two FilterMode instances are equal.

        Args:
            other: Another FilterMode instance or raw integer bitmask to compare with
        Returns:
            bool: True if both have the same bitmask value, False otherwise
        """
        ...

    def __or__(self, other: int | FilterMode) -> FilterMode:
        """Combine filters using bitwise OR.

        Args:
            other: Another FilterMode value or raw integer bitmask

        Returns:
            FilterMode: New combined filter
        """
        ...

    def __and__(self, other: int | FilterMode) -> FilterMode:
        """Intersect filters using bitwise AND.

        Args:
            other: Another FilterMode value or raw integer bitmask

        Returns:
            FilterMode: New intersected filter
        """
        ...

    def __xor__(self, other: int | FilterMode) -> FilterMode:
        """Combine filters using bitwise XOR.

        Args:
            other: Another FilterMode value or raw integer bitmask

        Returns:
            FilterMode: New filter with XOR'd bits
        """
        ...

    def __ior__(self, other: int | FilterMode) -> FilterMode:
        """In-place bitwise OR. Raises ValueError if instance is frozen.

        Args:
            other: Another FilterMode value or raw integer bitmask

        Returns:
            FilterMode: self (modified in-place)
        """
        ...

    def __iand__(self, other: int | FilterMode) -> FilterMode:
        """In-place bitwise AND. Raises ValueError if instance is frozen.

        Args:
            other: Another FilterMode value or raw integer bitmask

        Returns:
            FilterMode: self (modified in-place)
        """
        ...

    def __ixor__(self, other: int | FilterMode) -> FilterMode:
        """In-place bitwise XOR. Raises ValueError if instance is frozen.

        Args:
            other: Another FilterMode value or raw integer bitmask

        Returns:
            FilterMode: self (modified in-place)
        """
        ...

    def __invert__(self):
        """
        Bitwise NOT operator (~).

        Inverts all known filter flags. The AUTO meta-flag is **preserved as-is**
        and never toggled by inversion.

        Returns:
            FilterMode: a new inverted filter with AUTO bit unchanged.
        """
        ...

    def __contains__(self, other: int | FilterMode) -> bool:
        """Check if this filter contains all flags of another filter.

        Args:
            other: FilterMode or raw integer bitmask to test against

        Returns:
            bool: True if all flags in other are set in this filter
        """
        ...

    def __repr__(self) -> str:
        """Return a string representation of the filter.

        Returns:
            str: String showing hex value and active flags
        """
        ...

    def __class_getitem__(cls, value: int) -> FilterMode:
        """Allow instantiation using subscript notation, e.g. FilterMode[0x03].

        Args:
            value: Integer value to create the FilterMode from

        Returns:
            FilterMode: New instance with the given value
        """
        ...

    @classmethod
    def all(cls) -> FilterMode:
        """Create a FilterMode with all filter flags enabled.

        Returns:
            FilterMode: A filter that blocks all message types
        """
        ...

    def get_flags(self) -> list[str]:
        """Get a list of active filter flags in this FilterMode.

        Returns:
            list[str]: List of flag names that are active in this filter
        """
        ...

    def mask_data(self, market_data: MarketData) -> bool:
        """Check if market data passes through this filter.
        A wrapper of underlying C function ``c_md_filter``.

        Args:
            market_data: Market data object to check, Must be a instance of ``algo_engine.base.MarketData`` or its subclass.

        Returns:
            bool: True if data should pass through filter
        """
        ...

    def enable_flags(self, flag_to_enable: int | FilterMode) -> bool:
        """Enable a filter flag on this instance. Raises ValueError if frozen.

        Args:
            flag_to_enable: The flag bitmask to enable

        Returns:
            bool: Always True on success
        """
        ...

    def disable_flag(self, flag_to_disable: int | FilterMode) -> bool:
        """Disable a filter flag on this instance. Raises ValueError if frozen.

        Args:
            flag_to_disable: The flag bitmask to disable

        Returns:
            bool: Always True on success
        """
        ...

    def freeze(self) -> None:
        """Freeze this instance, preventing further mutation."""
        ...

    def unfreeze(self) -> None:
        """Unfreeze this instance, allowing mutation (enable/disable/in-place ops)."""
        ...

    @property
    def frozen(self) -> bool:
        """Whether this instance is frozen (immutable).

        Returns:
            bool: True if frozen, False if mutable
        """
        ...

    @property
    def value(self) -> int:
        """Get the integer bitmask value of this filter.

        Returns:
            int: The integer value representing the active filter flags
        """
        ...

    @property
    def name(self) -> str:
        """Get a human-readable name for this filter mode.

        Returns:
            str: A string representing the active filter flags
        """
        ...

    @property
    def flags(self) -> list[FilterMode]:
        """Get a list of individual FilterMode flags that are active in this filter.

        Returns:
            list[FilterMode]: List of FilterMode instances representing active flags
        """
        ...


class ConfigViewer(object):
    """
    Viewer for compile-time and runtime configuration constants.

    Provides read-only access to configuration parameters defined at compile time.
    """

    def __init__(self) -> None:
        """Initialize the ConfigViewer instance."""
        ...

    @property
    def DEBUG(self) -> bool:
        """[COMPILER DIRECTIVE] Whether the library is compiled in debug mode."""
        ...

    @property
    def BOOK_SIZE(self) -> int:
        """[COMPILER DIRECTIVE] The maximum number of price levels in the order book for OrderBook and TickData."""
        ...

    @property
    def ID_SIZE(self) -> int:
        """[COMPILER DIRECTIVE] The maximum size of OrderData and TransactionData."""
        ...

    @property
    def LONG_ID_SIZE(self) -> int:
        """[COMPILER DIRECTIVE] The maximum size of TradeReport and TradeInstruction (long_md_id supported)."""
        ...

    @deprecated
    @property
    def MAX_WORKERS(self) -> int:
        """[COMPILER DIRECTIVE] The maximum number of worker threads for concurrent processing. Deprecated, no longer has any effect."""
        ...

    @property
    def MD_CFG_LOCKED(self) -> bool:
        """[RUNTIME CONFIG] Whether the MarketData default allocator configured to run in thread-safe mode. Defaults to False."""
        ...

    @property
    def MD_CFG_SHARED(self) -> bool:
        """[RUNTIME CONFIG] Whether the MarketData default allocator configured to allocate buffer in shared memory. Defaults to True."""
        ...

    @property
    def MD_CFG_FREELIST(self) -> bool:
        """[RUNTIME CONFIG] Whether the MarketData default allocator configured to use freelist when deallocating buffer. Note that MD_CFG_SHARED enforces its own freelist. Defaults to True."""
        ...

    @property
    def MD_CFG_BOOK_SIZE(self) -> int:
        """[RUNTIME CONFIG] The default book size for a standalone OrderBook. TickData books are allocated by the C constructor at the compile-time BOOK_SIZE."""
        ...


CONFIG: ConfigViewer

MD_BOOK5: BookConfigContext
MD_BOOK10: BookConfigContext
MD_BOOK20: BookConfigContext
