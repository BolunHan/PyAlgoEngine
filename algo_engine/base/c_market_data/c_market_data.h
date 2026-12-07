#ifndef C_MARKET_DATA_H
#define C_MARKET_DATA_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <algo_engine/base/c_market_data/c_market_data_config.h>
#include <algo_engine/exchange_profile/c_ex_profile_base.h>
#include <cbase/allocator_protocol/c_allocator_protocol.h>
#include <cbase/int128.h>
#include <cbase/intern_string/c_intern_string.h>

#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
#else
#include <unistd.h>
#endif

// ========== Constants ==========

// clang-format off

static const int8_t sign_lut[4] = {
    -1,  // 0b00 -> -1
    0,   // 0b01 -> 0
    1,   // 0b10 -> 1
    0    // 0b11 -> 0
};

static const char dtype_name_internal[]     = "InternalData";
static const char dtype_name_transaction[]  = "TransactionData";
static const char dtype_name_order[]        = "OrderData";
static const char dtype_name_tick_lite[]    = "TickDataLite";
static const char dtype_name_tick[]         = "TickData";
static const char dtype_name_bar[]          = "BarData";
static const char dtype_name_report[]       = "TradeReport";
static const char dtype_name_instruction[]  = "TradeInstruction";
static const char dtype_name_generic[]      = "GenericMarketData";

static const char side_name_open[]          = "buy";
static const char side_name_close[]         = "sell";
static const char side_name_short[]         = "short";
static const char side_name_cover[]         = "cover";
static const char side_name_bid[]           = "bid";
static const char side_name_ask[]           = "ask";
static const char side_name_cancel[]        = "cancel";
static const char side_name_cancel_bid[]    = "cancel bid";
static const char side_name_cancel_ask[]    = "cancel ask";
static const char side_name_neutral_open[]  = "open";
static const char side_name_neutral_close[] = "close";
static const char side_name_unknown[]       = "unknown";

static const char order_name_unknown[]      = "unknown";
static const char order_name_cancel[]       = "cancel";
static const char order_name_generic[]      = "generic";
static const char order_name_limit[]        = "limit";
static const char order_name_limit_maker[]  = "limit_maker";
static const char order_name_market[]       = "market";
static const char order_name_fok[]          = "fok";
static const char order_name_fak[]          = "fak";
static const char order_name_ioc[]          = "ioc";

static const char direction_name_short[]    = "short";
static const char direction_name_long[]     = "long";
static const char direction_name_neutral[]  = "neutral";
static const char direction_name_unknown[]  = "unknown";

static const char offset_name_cancel[]      = "cancel";
static const char offset_name_order[]       = "order";
static const char offset_name_open[]        = "open";
static const char offset_name_close[]       = "close";
static const char offset_name_unknown[]     = "unknown";

static const char state_name_unknown[]      = "unknown";
static const char state_name_idle[]         = "idle";
static const char state_name_rejected[]     = "rejected";
static const char state_name_invalid[]      = "invalid";
static const char state_name_pending[]      = "pending";
static const char state_name_sent[]         = "sent";
static const char state_name_placed[]       = "placed";
static const char state_name_partfilled[]   = "part-filled";
static const char state_name_filled[]       = "filled";
static const char state_name_canceling[]    = "canceling";
static const char state_name_canceled[]     = "canceled";

#define DTYPE_MIN_SIZE (sizeof(md_internal))
#define DTYPE_MAX_SIZE (sizeof(md_variant))

// ========== Enums ==========

typedef enum md_direction {
    DIRECTION_SHORT     = 0,
    DIRECTION_UNKNOWN   = 1,
    DIRECTION_LONG      = 2,
    DIRECTION_NEUTRAL   = 3
} md_direction;

// Offset Enum
typedef enum md_offset {
    OFFSET_CANCEL       = 0,
    OFFSET_ORDER        = 4,
    OFFSET_OPEN         = 8,
    OFFSET_CLOSE        = 16
} md_offset;

// Side Enum (bitwise composition of direction + offset)
typedef enum md_side {
    // Long Side transaction
    SIDE_LONG_OPEN      = DIRECTION_LONG + OFFSET_OPEN,
    SIDE_LONG_CLOSE     = DIRECTION_LONG + OFFSET_CLOSE,
    SIDE_LONG_CANCEL    = DIRECTION_LONG + OFFSET_CANCEL,

    // Short Side transaction
    SIDE_SHORT_OPEN     = DIRECTION_SHORT + OFFSET_OPEN,
    SIDE_SHORT_CLOSE    = DIRECTION_SHORT + OFFSET_CLOSE,
    SIDE_SHORT_CANCEL   = DIRECTION_SHORT + OFFSET_CANCEL,

    // NEUTRAL transaction
    SIDE_NEUTRAL_OPEN   = DIRECTION_NEUTRAL + OFFSET_OPEN,
    SIDE_NEUTRAL_CLOSE  = DIRECTION_NEUTRAL + OFFSET_CLOSE,

    // Order
    SIDE_BID            = DIRECTION_LONG + OFFSET_ORDER,
    SIDE_ASK            = DIRECTION_SHORT + OFFSET_ORDER,

    // Generic Cancel
    SIDE_CANCEL         = DIRECTION_UNKNOWN + OFFSET_CANCEL,

    // Alias
    SIDE_UNKNOWN        = SIDE_CANCEL,
    SIDE_LONG           = SIDE_LONG_OPEN,
    SIDE_SHORT          = SIDE_SHORT_OPEN
} md_side;

typedef enum md_order_type {
    ORDER_UNKNOWN       = 2,
    ORDER_CANCEL        = 1,
    ORDER_GENERIC       = 0,
    ORDER_LIMIT         = 10,
    ORDER_LIMIT_MAKER   = 11,
    ORDER_MARKET        = 20,
    ORDER_FOK           = 21,
    ORDER_FAK           = 22,
    ORDER_IOC           = 23
} md_order_type;

typedef enum md_order_state {
    STATE_UNKNOWN       =   0,
    STATE_IDLE          = 100,
    STATE_PENDING       = 201,
    STATE_SENT          = 202,
    STATE_PLACED        = 300,
    STATE_PARTFILLED    = 301,
    STATE_FILLED        = 302,
    STATE_CANCELING     = 400,
    STATE_CANCELED      = 401,
    STATE_REJECTED      = 500,
    STATE_INVALID       = 501
} md_order_state;

typedef enum md_id_type {
    MID_UNKNOWN         = 0,
    MID_UINT128         = 1,
    MID_INT128          = 2,
    MID_UINT64          = 3,
    MID_INT64           = 4,
    MID_STRING          = 5,
    MID_BYTE            = 6,
    MID_UUID            = 7
} md_id_type;

typedef enum md_data_type {
    DTYPE_UNKNOWN       = 0,
    DTYPE_INTERNAL      = 1,
    DTYPE_MARKET_DATA   = 10,
    DTYPE_TRANSACTION   = 20,
    DTYPE_ORDER         = 30,
    DTYPE_TICK_LITE     = 31,
    DTYPE_TICK          = 32,
    DTYPE_BAR           = 40,
    DTYPE_REPORT        = 50,
    DTYPE_INSTRUCTION   = 51
} md_data_type;

typedef enum md_filter_flag {
    MD_FILTER_AUTO          = 1 << 0,
    MD_FILTER_NO_INTERNAL   = 1 << 1,
    MD_FILTER_NO_CANCEL     = 1 << 2,
    MD_FILTER_NO_AUCTION    = 1 << 3,
    MD_FILTER_NO_BREAK      = 1 << 4,
    MD_FILTER_NO_ORDER      = 1 << 5,
    MD_FILTER_NO_TRADE      = 1 << 6,
    MD_FILTER_NO_TICK       = 1 << 7,

    MD_FILTER_FLAG_COUNT = 8
} md_filter_flag;

#define MD_FILTER_ALL (((1 << MD_FILTER_FLAG_COUNT) - 1) & ~MD_FILTER_AUTO)

// clang-format on

// ========== Structs ==========

/**
 * @struct md_meta
 * @brief The common header of every market-data payload.
 *
 * `dt.unix_ts` carries the event time. A date-only record (DailyBar) leaves
 * every `dt` field zero except `dt.date`, which carries the market date.
 */
typedef struct md_meta {
    md_data_type       dtype;
    const char*        ticker;
    session_datetime_t dt;
} md_meta;

typedef struct md_id {
    md_id_type id_type;
    char       data[ID_SIZE + 1];
} md_id;

typedef struct long_md_id {
    md_id_type id_type;
    char       data[LONG_ID_SIZE + 1];
} long_md_id;

typedef struct md_internal {
    md_meta  meta_info;
    uint32_t code;
} md_internal;

typedef struct md_orderbook_entry {
    double   price;
    double   volume;
    uint64_t n_orders;
} md_orderbook_entry;

typedef struct md_orderbook {
    size_t             capacity;
    size_t             size;
    md_direction       direction;
    bool               sorted;
    md_orderbook_entry entries[];
} md_orderbook;

typedef struct md_candlestick {
    md_meta  meta_info;
    double   bar_span;
    double   high_price;
    double   low_price;
    double   open_price;
    double   close_price;
    double   volume;
    double   notional;
    uint64_t trade_count;
} md_candlestick;

typedef struct md_tick_data_lite {
    md_meta  meta_info;
    double   bid_price;
    double   bid_volume;
    double   ask_price;
    double   ask_volume;
    double   last_price;
    double   open_price;
    double   prev_close;
    double   total_traded_volume;
    double   total_traded_notional;
    uint64_t total_trade_count;
} md_tick_data_lite;

typedef struct md_tick_data {
    md_tick_data_lite lite;
    double            total_bid_volume;
    double            total_ask_volume;
    double            weighted_bid_price;
    double            weighted_ask_price;
    md_orderbook*     bid;
    md_orderbook*     ask;
} md_tick_data;

typedef struct md_transaction_data {
    md_meta meta_info;
    double  price;
    double  volume;
    md_side side;
    double  multiplier;
    double  notional;
    md_id   transaction_id;
    md_id   buy_id;
    md_id   sell_id;
} md_transaction_data;

typedef struct md_order_data {
    md_meta       meta_info;
    double        price;
    double        volume;
    md_side       side;
    md_id         order_id;
    md_order_type order_type;
} md_order_data;

typedef struct md_trade_report {
    md_meta    meta_info;
    double     price;
    double     volume;
    md_side    side;
    double     multiplier;
    double     notional;
    double     fee;
    long_md_id order_id;
    long_md_id trade_id;
} md_trade_report;

typedef struct md_trade_instruction {
    md_meta        meta_info;
    double         limit_price;
    double         volume;
    md_side        side;
    long_md_id     order_id;
    md_order_type  order_type;
    double         multiplier;
    md_order_state order_state;
    double         filled_volume;
    double         filled_notional;
    double         fee;
    double         ts_placed;
    double         ts_canceled;
    double         ts_finished;
} md_trade_instruction;

typedef union md_variant {
    md_meta              meta_info;
    md_internal          internal;
    md_transaction_data  transaction_data;
    md_order_data        order_data;
    md_candlestick       bar_data;
    md_tick_data_lite    tick_data_lite;
    md_tick_data         tick_data_full;
    md_trade_report      trade_report;
    md_trade_instruction trade_instruction;
} md_variant;

typedef enum md_ret_code {
    MD_OK                    = 0,
    MD_ERR_INVALID_INPUT     = -1,
    MD_ERR_INVALID_ALLOCATOR = -2,
    MD_ERR_BUF_FULL          = -3,
    MD_ERR_BUF_EMPTY         = -4,
    MD_ERR_BUF_CORRUPTED     = -5,
    MD_ERR_DISABLED          = -6,
    MD_ERR_TIMEOUT           = -7,
    MD_ERR_OOR               = -8,
    MD_ERR_OOM               = -9,
    MD_ERR_NO_PRICE          = -10,
} md_ret_code;

// ========== Forward Declarations (Public API) ==========

/**
 * @brief Sleep for a number of microseconds (cross-platform).
 * @param usec Microseconds to sleep.
 */
static inline void              c_usleep(unsigned int usec);

/**
 * @brief Allocate a new market_data buffer of the specified dtype.
 *
 * The ticker is interned into `istr_pool`, so the pool owns the string's
 * storage. A non-zero timestamp is converted into the session datetime and
 * marked NORMAL; zero leaves the initialized, unstamped datetime. A full tick
 * is born owning a bid and an ask order book of `BOOK_SIZE` levels — children
 * of the variant, so the books are always present and need no separate free.
 *
 * @param dtype Concrete data type to allocate.
 * @param ticker Ticker to intern, or NULL to leave the meta ticker unset.
 * @param timestamp Unix timestamp for meta_info.dt; 0 leaves it unstamped.
 * @param istr_pool Intern pool that owns the ticker; NULL adopts `ticker` as-is.
 * @param allocator Allocator schematic.
 * @return Pointer to allocated `md_variant`, or NULL on failure.
 */
static inline md_variant*       c_md_new(md_data_type dtype, const char* ticker, double timestamp, istr_map* istr_pool, allocator_protocol* allocator);

/**
 * @brief Release one reference to a market-data variant.
 *
 * The creator holds the reference `c_md_new` returns; the last release frees
 * the variant and every payload block it owns — a full tick's bid/ask books
 * are allocator children, so no per-book free is needed.
 *
 * @param market_data Variant to release; NULL is a no-op.
 */
static inline void              c_md_free(md_variant* market_data);

/**
 * @brief Copy a market-data variant into a fresh, caller-owned block.
 *
 * The copy is a full duplicate: dtype, session datetime, payload and — for a
 * full tick — both order books. The source ticker is re-interned into
 * `istr_pool`; a NULL pool adopts it as-is (the string is already interned).
 *
 * @param market_data Source variant (borrowed; never modified).
 * @param istr_pool Intern pool for the ticker; NULL adopts the source pointer.
 * @param allocator Allocator schematic for the copy.
 * @return The new variant, or NULL on failure.
 */
static inline const md_variant* c_md_copy(const md_variant* market_data, istr_map* istr_pool, allocator_protocol* allocator);

/**
 * @brief Get the representative price from a market_data union.
 *
 * This is a *representative* price, not a traded market price: an order and
 * an instruction yield their own limit price, and a cancel report yields the
 * cancelled order's price. Use `c_md_get_last_price` for market-state updates.
 *
 * @param market_data The data buffer.
 * @return Extracted price or 0.0 if unavailable.
 */
static inline double            c_md_get_price(const md_variant* market_data);

/**
 * @brief Resolve the record's last-price candidate for market-state updates.
 *
 * A last price comes only from a transaction fill, a tick's last price (with
 * a bid/ask fallback), or a bar's close. Orders and instructions carry their
 * own limit price and are refused; a cancel report — a transaction with a
 * cancel-offset side — is not a trade and is refused too.
 *
 * For a tick, `last_price` is used when present; a NaN last price falls back
 * to the bid/ask mid-point, or to the one present side when the other is NaN
 * (the price-limit case). The resolved price must be finite.
 *
 * @param market_data The data buffer (NULL-safe).
 * @param out_px Receives the price when the function returns MD_OK.
 * @return MD_OK when a last price was resolved, MD_ERR_NO_PRICE when the
 *         record carries none, or MD_ERR_INVALID_INPUT for NULL arguments.
 */
static inline int               c_md_get_last_price(const md_variant* market_data, double* out_px);

/**
 * @brief Extract the offset bits from a composed `md_side`.
 * @param side Composed side value.
 * @return `md_offset` component.
 */
static inline md_offset         c_md_side_offset(md_side side);

/**
 * @brief Extract the direction bits from a composed `md_side`.
 * @param side Composed side value.
 * @return `md_direction` component.
 */
static inline md_direction      c_md_side_direction(md_side side);

/**
 * @brief Get the opposite side of a composed `md_side`.
 * @param side Composed side value.
 * @return Opposite `md_side` value.
 */
static inline md_side           c_md_side_opposite(md_side side);

/**
 * @brief Map a direction to its sign (-1, 0, 1).
 * @param side Side value.
 * @return Sign as int8_t.
 */
static inline int8_t            c_md_side_sign(md_side side);

/**
 * @brief Get the size in bytes of a concrete dtype.
 * @param dtype Data type.
 * @return Size of the corresponding struct/union.
 */
static inline size_t            c_md_get_size(md_data_type dtype);

/**
 * @brief Ordering key for a session datetime.
 *
 * Returns `unix_ts` when set; otherwise, for a date-only record, the packed
 * YYYYMMDD date so DailyBar ordering matches the former timestamp.
 *
 * @param dt Session datetime (NULL-safe).
 * @return Sort key; 0 when neither a unix timestamp nor a date is set.
 */
static inline double            c_md_dt_sort_key(const session_datetime_t* dt);

/**
 * @brief Get the human-readable name of a dtype.
 * @param dtype Data type.
 * @return Constant string name, or NULL if unknown.
 */
static inline const char*       c_md_dtype_name(md_data_type dtype);

/**
 * @brief Get the human-readable name of a side.
 * @param side Side value.
 * @return Constant string name.
 */
static inline const char*       c_md_side_name(md_side side);

/**
 * @brief Get the human-readable name of an order type.
 * @param order_type Order type value.
 * @return Constant string name.
 */
static inline const char*       c_md_order_type_name(md_order_type order_type);

/**
 * @brief Get the human-readable name of a direction.
 * @param side Side value.
 * @return Constant string name.
 */
static inline const char*       c_md_direction_name(md_side side);

/**
 * @brief Get the human-readable name of an offset.
 * @param side Side value.
 * @return Constant string name.
 */
static inline const char*       c_md_offset_name(md_side side);

/**
 * @brief Get the human-readable name of an order state.
 * @param state Order state value.
 * @return Constant string name.
 */
static inline const char*       c_md_state_name(md_order_state state);

/**
 * @brief Compute serialized size of a market_data buffer.
 * @param market_data Buffer to measure.
 * @return Total bytes required for serialization.
 */
static inline size_t            c_md_serialized_size(const md_variant* market_data);

/**
 * @brief Serialize market_data into a contiguous buffer.
 * @param market_data Source buffer.
 * @param out Destination byte buffer (preallocated).
 * @return Number of bytes written.
 */
static inline size_t            c_md_serialize(const md_variant* market_data, char* out);

/**
 * @brief Deserialize market_data from a contiguous buffer.
 *
 * The wire ticker is borrowed from `src`; it is re-interned into `istr_pool`
 * so the returned variant owns its ticker. A full tick's books are filled
 * into the books the variant is born with.
 *
 * @param src Source byte buffer.
 * @param istr_pool Intern pool that owns the ticker string.
 * @param allocator Allocator schematic.
 * @return Newly allocated `md_variant*`, or NULL on failure.
 */
static inline const md_variant* c_md_deserialize(const char* src, istr_map* istr_pool, allocator_protocol* allocator);

/**
 * @brief Create a new order book with specified size and direction.
 * @param book_size Number of levels in the order book.
 * @param parent Tick data whose variant owns the book, or NULL for a standalone root block.
 * @param allocator Allocator schematic; NULL derives from the parent.
 * @return Pointer to allocated `md_orderbook`, or NULL on failure.
 */
static inline md_orderbook*     c_md_orderbook_new(size_t book_size, const md_tick_data* parent, allocator_protocol* allocator);

/**
 * @brief Ensure an order-book slot holds a book of the given capacity.
 *
 * A full tick is born owning its books; a path that learns the real capacity
 * later (deserialization, a copy) reuses the born book when its capacity
 * matches and swaps in a child of the requested capacity otherwise. The old
 * book is released in the swap.
 *
 * @param slot Destination book slot; NULL reports failure.
 * @param book_size Required number of levels.
 * @param parent Tick data whose variant owns the book, or NULL for a standalone root block.
 * @param allocator Allocator schematic; NULL derives from the parent.
 * @return The book of the requested capacity, or NULL on failure.
 */
static inline md_orderbook*     c_md_orderbook_resize(md_orderbook** slot, size_t book_size, const md_tick_data* parent, allocator_protocol* allocator);

/**
 * @brief Free or recycle a previously allocated order book.
 * @param orderbook Pointer returned by `c_md_orderbook_new`.
 */
static inline void              c_md_orderbook_free(md_orderbook* orderbook);

/**
 * @brief Sort the order book entries in place.
 * @param orderbook Pointer to the order book.
 * @return 0 on success, -1 on failure.
 */
static inline int               c_md_orderbook_sort(md_orderbook* orderbook);

/**
 * @brief Check if an order_state is a working state.
 * @param state Order state to check.
 * @return 1 if working, 0 otherwise.
 */
static inline bool              c_md_state_working(md_order_state state);

/**
 * @brief Check if an order_state is a placed state.
 * @param state Order state to check.
 * @return 1 if placed, 0 otherwise.
 */
static inline bool              c_md_state_placed(md_order_state state);

/**
 * @brief Check if an order_state is a done state.
 * @param state Order state to check.
 * @return 1 if done, 0 otherwise.
 */
static inline bool              c_md_state_done(md_order_state state);

/**
 * @brief Check if an order_state is cancellable at the exchange.
 * @param state Order state to check.
 * @return true for SENT, PLACED and PARTFILLED.
 */
static inline bool              c_md_state_cancellable(md_order_state state);

/**
 * @brief Compare two meta_info pointers by session datetime (ascending).
 * @param a Pointer to pointer of md_meta.
 * @param b Pointer to pointer of md_meta.
 * @return -1, 0, or 1 like strcmp semantics.
 */
static inline int               c_md_compare_ptr(const void* a, const void* b);

/**
 * @brief Order-book comparator for bids (descending price, non-empty first).
 * @param a Pointer to md_orderbook_entry.
 * @param b Pointer to md_orderbook_entry.
 * @return -1, 0, or 1 for sorting.
 */
static inline int               c_md_compare_bid(const void* a, const void* b);

/**
 * @brief Order-book comparator for asks (ascending price, non-empty first).
 * @param a Pointer to md_orderbook_entry.
 * @param b Pointer to md_orderbook_entry.
 * @return -1, 0, or 1 for sorting.
 */
static inline int               c_md_compare_ask(const void* a, const void* b);

/**
 * @brief Compare two md_id identifiers (qsort-compatible).
 * @param id1 Pointer to first md_id.
 * @param id2 Pointer to second md_id.
 * @return -1 if id1 < id2, 0 if equal, 1 if id1 > id2.
 * @note Both ids must have the same id_type. For numeric types (UINT64,
 *       INT64, UINT128, INT128), values are compared numerically via memcpy
 *       (safe regardless of platform endianness). For STRING, BYTE, and UUID,
 *       lexicographic byte comparison is used.
 */
static inline int               c_md_compare_id(const md_id* id1, const md_id* id2);

/**
 * @brief Compare two long_md_id identifiers (qsort-compatible).
 * @param id1 Pointer to first long_md_id.
 * @param id2 Pointer to second long_md_id.
 * @return -1 if id1 < id2, 0 if equal, 1 if id1 > id2.
 * @note Both ids must have the same id_type. For numeric types (UINT64,
 *       INT64, UINT128, INT128), values are compared numerically via memcpy
 *       (safe regardless of platform endianness). For STRING, BYTE, and UUID,
 *       lexicographic byte comparison is used.
 */
static inline int               c_md_compare_long_id(const long_md_id* id1, const long_md_id* id2);

/**
 * @brief Equality check for two md_id identifiers.
 * @param id1 Pointer to first md_id.
 * @param id2 Pointer to second md_id.
 * @return true if equal, false otherwise.
 * @note Both ids must have the same id_type.
 */
static inline bool              c_md_id_equal(const md_id* id1, const md_id* id2);

/**
 * @brief Equality check for two long_md_id identifiers.
 * @param id1 Pointer to first long_md_id.
 * @param id2 Pointer to second long_md_id.
 * @return true if equal, false otherwise.
 * @note Both ids must have the same id_type.
 */
static inline bool              c_md_long_id_equal(const long_md_id* id1, const long_md_id* id2);

/**
 * @brief Filter market_data based on specified flags.
 * @param market_data Pointer to the market data buffer.
 * @param flags Bitwise combination of md_filter_flag to exclude certain types.
 * @return true if the market_data passes the filter, false if it should be excluded.
 */
static inline bool              c_md_filter(const md_variant* market_data, md_filter_flag flags);

/**
 * @brief Enable specific filter flags for market data filtering.
 * @param flags Pointer to the current filter flags.
 * @param flag_to_enable The specific md_filter_flag to enable.
 * @details Cython has difficulty with manipulating enum values with bitwise ops. This simple helper function allows enabling flags without Cython needing to understand the enum definition.
 */
static inline void              c_md_filter_enable(md_filter_flag* flags, md_filter_flag flag_to_enable);

/**
 * @brief Disable specific filter flags for market data filtering.
 * @param flags Pointer to the current filter flags.
 * @param flag_to_disable The specific md_filter_flag to disable.
 * @details Cython has difficulty with manipulating enum values with bitwise ops. This simple helper function allows disabling flags without Cython needing to understand the enum definition.
 */
static inline void              c_md_filter_disable(md_filter_flag* flags, md_filter_flag flag_to_disable);

// ========== Utility Functions ==========

static inline void c_usleep(unsigned int usec) {
#if defined(_WIN32) || defined(_WIN64)
    Sleep(usec / 1000);  // Windows: Sleep in milliseconds
#else
    usleep(usec);  // POSIX: Sleep in microseconds
#endif
}

static inline md_variant* c_md_new(md_data_type dtype, const char* ticker, double timestamp, istr_map* istr_pool, allocator_protocol* allocator) {
    size_t size = c_md_get_size(dtype);
    if (size == 0) return NULL;
    md_meta* meta = (md_meta*) c_ap_alloc(size, allocator);
    if (!meta) return NULL;

    meta->dtype = dtype;
    c_session_dt_init(&meta->dt);

    if (timestamp != 0.) {
        if (c_ex_profile_session_datetime_from_unix(timestamp, &meta->dt) != 0) {
            c_ap_free(meta);
            return NULL;
        }
        meta->dt.date.stype = SESSION_TYPE_NORMINAL;
    }

    if (ticker) {
        // Without a pool the ticker is already interned and is adopted as-is.
        if (istr_pool) {
            const bool  locked   = allocator && allocator->with_lock;
            const char* interned = locked ? c_istr_synced(istr_pool, ticker, 0, NULL) : c_istr(istr_pool, ticker, 0, NULL);
            if (!interned) {
                c_ap_free(meta);
                return NULL;
            }
            meta->ticker = interned;
        }
        else {
            meta->ticker = ticker;
        }
    }

    md_variant* market_data = (md_variant*) meta;
    if (dtype == DTYPE_TICK) {
        // A full tick owns its two books from birth: they are children of the
        // variant, so the variant's release frees them too.
        md_tick_data* tick = &market_data->tick_data_full;
        md_orderbook* bid  = c_md_orderbook_new(BOOK_SIZE, (const md_tick_data*) market_data, allocator);
        md_orderbook* ask  = c_md_orderbook_new(BOOK_SIZE, (const md_tick_data*) market_data, allocator);
        if (!bid || !ask) {
            c_md_free(market_data);
            return NULL;
        }
        bid->direction = DIRECTION_LONG;
        ask->direction = DIRECTION_SHORT;
        tick->bid      = bid;
        tick->ask      = ask;
    }

    return market_data;
}

static inline void c_md_free(md_variant* market_data) {
    if (!market_data) return;

#if AP_DECREF_AUTOFREE
    c_ap_decref(market_data);
#else
    // Autofree is off: drop the reference here and free the variant with its
    // owned books when this was the last reference.
    allocator_protocol* protocol = c_ap_protocol_from_ptr(market_data);
    int64_t             previous = atomic_fetch_sub_explicit(&protocol->ref_count, 1, memory_order_acq_rel);
#if AP_ALLOC_VIGILANT > 0
    if (previous < 1) {
        fprintf(stderr, "[AP_ALLOC_VIGILANT] ERROR: c_md_free on an over-released md_variant!\n");
        fflush(stderr);
        abort();
    }
#endif
    if (previous == 1) c_ap_free_owned(market_data);
#endif
}

static inline const md_variant* c_md_copy(const md_variant* market_data, istr_map* istr_pool, allocator_protocol* allocator) {
    if (!market_data) return NULL;

    md_data_type dtype = market_data->meta_info.dtype;
    size_t       size  = c_md_get_size(dtype);
    if (size == 0) return NULL;

    md_variant* payload = c_md_new(dtype, market_data->meta_info.ticker, 0., istr_pool, allocator);
    if (!payload) return NULL;
    const char*   interned_ticker = payload->meta_info.ticker;

    // A full tick is born owning its books; the source's pointers copied below
    // are borrowed, so keep the born books across the payload copy.
    md_orderbook* bid_slot = dtype == DTYPE_TICK ? payload->tick_data_full.bid : NULL;
    md_orderbook* ask_slot = dtype == DTYPE_TICK ? payload->tick_data_full.ask : NULL;

    memcpy((void*) payload, (const void*) market_data, size);
    payload->meta_info.ticker = interned_ticker;

    if (dtype == DTYPE_TICK) {
        const md_tick_data* src_tick = &market_data->tick_data_full;
        md_tick_data*       dst_tick = &payload->tick_data_full;
        dst_tick->bid                = bid_slot;
        dst_tick->ask                = ask_slot;

        if (src_tick->bid) {
            md_orderbook* ob = c_md_orderbook_resize(&dst_tick->bid, src_tick->bid->capacity, (const md_tick_data*) payload, allocator);
            if (!ob) {
                c_md_free(payload);
                return NULL;
            }
            memcpy(ob, src_tick->bid, sizeof(md_orderbook) + src_tick->bid->capacity * sizeof(md_orderbook_entry));
        }
        else {
            c_md_orderbook_free(dst_tick->bid);
            dst_tick->bid = NULL;
        }

        if (src_tick->ask) {
            md_orderbook* ob = c_md_orderbook_resize(&dst_tick->ask, src_tick->ask->capacity, (const md_tick_data*) payload, allocator);
            if (!ob) {
                c_md_free(payload);
                return NULL;
            }
            memcpy(ob, src_tick->ask, sizeof(md_orderbook) + src_tick->ask->capacity * sizeof(md_orderbook_entry));
        }
        else {
            c_md_orderbook_free(dst_tick->ask);
            dst_tick->ask = NULL;
        }
    }

    return payload;
}

static inline double c_md_dt_sort_key(const session_datetime_t* dt) {
    if (!dt) return 0.;
    if (dt->unix_ts != 0.) return dt->unix_ts;
    if (dt->date.year) return (double) (10000u * dt->date.year + 100u * dt->date.month + dt->date.day);
    return 0.;
}

static inline double c_md_get_price(const md_variant* market_data) {
    if (!market_data) return 0.0;

    switch (market_data->meta_info.dtype) {
        case DTYPE_INTERNAL:
            return 0.0;
        case DTYPE_TRANSACTION:
            return market_data->transaction_data.price;
        case DTYPE_ORDER:
            return market_data->order_data.price;
        case DTYPE_TICK_LITE:
            return market_data->tick_data_lite.last_price;
        case DTYPE_TICK:
            return market_data->tick_data_full.lite.last_price;
        case DTYPE_BAR:
            return market_data->bar_data.close_price;
        case DTYPE_REPORT:
            return market_data->trade_report.price;
        case DTYPE_INSTRUCTION:
            return market_data->trade_instruction.limit_price;
        case DTYPE_UNKNOWN:
        case DTYPE_MARKET_DATA:
        default:
            return 0.0;
    }
}

static inline int c_md_get_last_price(const md_variant* market_data, double* out_px) {
    if (!market_data || !out_px) return MD_ERR_INVALID_INPUT;

    double price = NAN;

    switch (market_data->meta_info.dtype) {
        case DTYPE_TRANSACTION:
            if (c_md_side_offset(market_data->transaction_data.side) != OFFSET_CANCEL) {
                price = market_data->transaction_data.price;
            }
            break;
        case DTYPE_TICK_LITE:
        case DTYPE_TICK: {
            const md_tick_data_lite* lite = (const md_tick_data_lite*) market_data;
            price                         = lite->last_price;
            if (isnan(price)) {
                if (isnan(lite->bid_price)) price = lite->ask_price;
                else if (isnan(lite->ask_price)) price = lite->bid_price;
                else price = (lite->bid_price + lite->ask_price) * 0.5;
            }
            break;
        }
        case DTYPE_BAR:
            price = market_data->bar_data.close_price;
            break;
        case DTYPE_INTERNAL:
        case DTYPE_ORDER:
        case DTYPE_REPORT:
        case DTYPE_INSTRUCTION:
        case DTYPE_UNKNOWN:
        case DTYPE_MARKET_DATA:
        default:
            break;
    }

    if (!isfinite(price)) return MD_ERR_NO_PRICE;

    *out_px = price;
    return MD_OK;
}

static inline md_offset c_md_side_offset(md_side side) {
    return (md_offset) (side & 0xFC);
}

static inline md_direction c_md_side_direction(md_side side) {
    return (md_direction) (side & 0x03);
}

static inline md_side c_md_side_opposite(md_side side) {
    md_offset    offset    = (md_offset) (side & 0xFC);     // Extract the offset bits      (0xFC = 11111100)
    md_direction direction = (md_direction) (side & 0x03);  // Extract the direction bits   (0x03 = 00000011)

    if (direction == DIRECTION_LONG) {
        direction = DIRECTION_SHORT;
    }
    else if (direction == DIRECTION_SHORT) {
        direction = DIRECTION_LONG;
    }
    return (md_side) (direction | offset);
}

static inline int8_t c_md_side_sign(md_side side) {
    return sign_lut[side & 0b11];
}

static inline size_t c_md_get_size(md_data_type dtype) {
    switch (dtype) {
        case DTYPE_INTERNAL:
            return sizeof(md_internal);
        case DTYPE_TRANSACTION:
            return sizeof(md_transaction_data);
        case DTYPE_ORDER:
            return sizeof(md_order_data);
        case DTYPE_TICK_LITE:
            return sizeof(md_tick_data_lite);
        case DTYPE_TICK:
            return sizeof(md_tick_data);
        case DTYPE_BAR:
            return sizeof(md_candlestick);
        case DTYPE_REPORT:
            return sizeof(md_trade_report);
        case DTYPE_INSTRUCTION:
            return sizeof(md_trade_instruction);
        case DTYPE_UNKNOWN:
        case DTYPE_MARKET_DATA:
            return sizeof(md_variant);
        default:
            return 0;
    }
}

static inline const char* c_md_dtype_name(md_data_type dtype) {
    switch (dtype) {
        case DTYPE_INTERNAL:
            return dtype_name_internal;
        case DTYPE_TRANSACTION:
            return dtype_name_transaction;
        case DTYPE_ORDER:
            return dtype_name_order;
        case DTYPE_TICK_LITE:
            return dtype_name_tick_lite;
        case DTYPE_TICK:
            return dtype_name_tick;
        case DTYPE_BAR:
            return dtype_name_bar;
        case DTYPE_REPORT:
            return dtype_name_report;
        case DTYPE_INSTRUCTION:
            return dtype_name_instruction;
        case DTYPE_UNKNOWN:
        case DTYPE_MARKET_DATA:
            return dtype_name_generic;
        default:
            return NULL;
    }
}

static inline const char* c_md_side_name(md_side side) {
    switch (side) {
        case SIDE_LONG_OPEN:
            return side_name_open;
        case SIDE_LONG_CLOSE:
            return side_name_cover;
        case SIDE_LONG_CANCEL:
            return side_name_cancel_bid;
        case SIDE_SHORT_OPEN:
            return side_name_short;
        case SIDE_SHORT_CLOSE:
            return side_name_close;
        case SIDE_SHORT_CANCEL:
            return side_name_cancel_ask;
        case SIDE_NEUTRAL_OPEN:
            return side_name_neutral_open;
        case SIDE_NEUTRAL_CLOSE:
            return side_name_neutral_close;
        case SIDE_BID:
            return side_name_bid;
        case SIDE_ASK:
            return side_name_ask;
        case SIDE_CANCEL:
            return side_name_cancel;
        default:
            return side_name_unknown;
    }
}

static inline const char* c_md_order_type_name(md_order_type order_type) {
    switch (order_type) {
        case ORDER_CANCEL:
            return order_name_cancel;
        case ORDER_GENERIC:
            return order_name_generic;
        case ORDER_LIMIT:
            return order_name_limit;
        case ORDER_LIMIT_MAKER:
            return order_name_limit_maker;
        case ORDER_MARKET:
            return order_name_market;
        case ORDER_FOK:
            return order_name_fok;
        case ORDER_FAK:
            return order_name_fak;
        case ORDER_IOC:
            return order_name_ioc;
        case ORDER_UNKNOWN:
        default:
            return order_name_unknown;
    }
}

static inline const char* c_md_direction_name(md_side side) {
    md_direction direction = c_md_side_direction(side);
    switch (direction) {
        case DIRECTION_SHORT:
            return direction_name_short;
        case DIRECTION_LONG:
            return direction_name_long;
        case DIRECTION_NEUTRAL:
            return direction_name_neutral;
        case DIRECTION_UNKNOWN:
        default:
            return direction_name_unknown;
    }
}

static inline const char* c_md_offset_name(md_side side) {
    md_offset offset = c_md_side_offset(side);
    switch (offset) {
        case OFFSET_CANCEL:
            return offset_name_cancel;
        case OFFSET_ORDER:
            return offset_name_order;
        case OFFSET_OPEN:
            return offset_name_open;
        case OFFSET_CLOSE:
            return offset_name_close;
        default:
            return offset_name_unknown;
    }
}

static inline const char* c_md_state_name(md_order_state state) {
    switch (state) {
        case STATE_REJECTED:
            return state_name_rejected;
        case STATE_INVALID:
            return state_name_invalid;
        case STATE_PENDING:
            return state_name_pending;
        case STATE_SENT:
            return state_name_sent;
        case STATE_PLACED:
            return state_name_placed;
        case STATE_PARTFILLED:
            return state_name_partfilled;
        case STATE_FILLED:
            return state_name_filled;
        case STATE_CANCELING:
            return state_name_canceling;
        case STATE_CANCELED:
            return state_name_canceled;
        case STATE_IDLE:
            return state_name_idle;
        case STATE_UNKNOWN:
        default:
            return state_name_unknown;
    }
}

static inline size_t c_md_serialized_size(const md_variant* market_data) {
    if (!market_data) return 0;

    const md_meta* meta         = &market_data->meta_info;
    const char*    ticker       = meta->ticker ? meta->ticker : "";
    const size_t   ticker_len   = strlen(ticker);
    size_t         payload_size = 0;
    switch (meta->dtype) {
        case DTYPE_INTERNAL:
            payload_size = sizeof(md_internal) - sizeof(md_meta);
            break;
        case DTYPE_TRANSACTION:
            payload_size = sizeof(md_transaction_data) - sizeof(md_meta);
            break;
        case DTYPE_ORDER:
            payload_size = sizeof(md_order_data) - sizeof(md_meta);
            break;
        case DTYPE_TICK_LITE:
            payload_size = sizeof(md_tick_data_lite) - sizeof(md_meta);
            break;
        case DTYPE_TICK: {
            // Special-case: md_tick_data embeds md_tick_data_lite (with meta_info)
            // and contains pointers to order books. We serialize:
            // - tick_data_lite payload (without meta_info)
            // - four doubles (totals/weighted prices)
            // - bid order book: [uint8 has][capacity][size][uint8 direction][uint8 sorted][entries]
            // - ask order book: same as bid
            const md_tick_data* tick         = &market_data->tick_data_full;
            const size_t        lite_payload = sizeof(md_tick_data_lite) - sizeof(md_meta);
            const size_t        fixed_fields = sizeof(double) * 4;  // total_bid_volume, total_ask_volume, weighted_bid_price, weighted_ask_price

            // Helper lambda-like macros for order book serialized size
            size_t              ob_payload = 0;
            // Bid
            ob_payload += sizeof(uint8_t);
            if (tick->bid) {
                ob_payload += (2 * sizeof(size_t))     // capacity + size
                              + (2 * sizeof(uint8_t))  // direction + sorted flags
                              + (tick->bid->size * sizeof(md_orderbook_entry));
            }
            // Ask
            ob_payload += sizeof(uint8_t);
            if (tick->ask) {
                ob_payload += (2 * sizeof(size_t)) + (2 * sizeof(uint8_t)) + (tick->ask->size * sizeof(md_orderbook_entry));
            }

            payload_size = lite_payload + fixed_fields + ob_payload;
            break;
        }
        case DTYPE_BAR:
            payload_size = sizeof(md_candlestick) - sizeof(md_meta);
            break;
        case DTYPE_REPORT:
            payload_size = sizeof(md_trade_report) - sizeof(md_meta);
            break;
        case DTYPE_INSTRUCTION:
            payload_size = sizeof(md_trade_instruction) - sizeof(md_meta);
            break;
        case DTYPE_UNKNOWN:
        case DTYPE_MARKET_DATA:
        default:
            payload_size = 0;
            break;
    }

    return sizeof(uint8_t)              /* dtype */
           + sizeof(session_datetime_t) /* session_datetime */
           + sizeof(uint32_t)           /* ticker length */
           + ticker_len + 1             /* ticker bytes with nul terminator*/
           + payload_size;              /* payload without meta_info */
}

static inline size_t c_md_serialize(const md_variant* market_data, char* out) {
    // [uint8 dtype][session_datetime_t dt][uint32 ticker_len][ticker bytes][payload w/o meta_info].
    if (!market_data || !out) return 0;

    const md_meta* meta       = &market_data->meta_info;
    const char*    ticker     = meta->ticker ? meta->ticker : "";
    const uint32_t ticker_len = (uint32_t) strlen(ticker);
    char*          cursor     = out;

    const uint8_t  dtype_byte = (uint8_t) meta->dtype;
    memcpy(cursor, &dtype_byte, sizeof(uint8_t));
    cursor += sizeof(uint8_t);

    memcpy(cursor, &meta->dt, sizeof(meta->dt));
    cursor += sizeof(session_datetime_t);

    memcpy(cursor, &ticker_len, sizeof(ticker_len));
    cursor += sizeof(uint32_t);

    if (ticker_len) {
        memcpy(cursor, ticker, ticker_len);
        cursor += ticker_len;
    }

    // Null-terminate ticker
    cursor[0] = '\0';
    cursor++;

#define WRITE_PAYLOAD(member_type, member_name)                                                     \
    do {                                                                                            \
        const member_type* p = &market_data->member_name;                                           \
        memcpy(cursor, ((const char*) p) + sizeof(md_meta), sizeof(member_type) - sizeof(md_meta)); \
        cursor += sizeof(member_type) - sizeof(md_meta);                                            \
    } while (0)

    switch (meta->dtype) {
        case DTYPE_INTERNAL:
            WRITE_PAYLOAD(md_internal, internal);
            break;
        case DTYPE_TRANSACTION:
            WRITE_PAYLOAD(md_transaction_data, transaction_data);
            break;
        case DTYPE_ORDER:
            WRITE_PAYLOAD(md_order_data, order_data);
            break;
        case DTYPE_TICK_LITE:
            WRITE_PAYLOAD(md_tick_data_lite, tick_data_lite);
            break;
        case DTYPE_TICK: {
            // Special-case serialization for md_tick_data
            const md_tick_data*      tick = &market_data->tick_data_full;
            const md_tick_data_lite* lite = &tick->lite;

            // 1) Serialize tick_data_lite payload (without meta_info)
            memcpy(cursor, ((const char*) lite) + sizeof(md_meta), sizeof(md_tick_data_lite) - sizeof(md_meta));
            cursor += sizeof(md_tick_data_lite) - sizeof(md_meta);

            // 2) Serialize fixed tick fields
            memcpy(cursor, &tick->total_bid_volume, sizeof(double));
            cursor += sizeof(double);
            memcpy(cursor, &tick->total_ask_volume, sizeof(double));
            cursor += sizeof(double);
            memcpy(cursor, &tick->weighted_bid_price, sizeof(double));
            cursor += sizeof(double);
            memcpy(cursor, &tick->weighted_ask_price, sizeof(double));
            cursor += sizeof(double);

            // 3) Serialize bid order book
            {
                const uint8_t has_bid = tick->bid ? 1 : 0;
                memcpy(cursor, &has_bid, sizeof(uint8_t));
                cursor += sizeof(uint8_t);
                if (has_bid) {
                    const md_orderbook* ob = tick->bid;
                    memcpy(cursor, &ob->capacity, sizeof(size_t));
                    cursor += sizeof(size_t);
                    memcpy(cursor, &ob->size, sizeof(size_t));
                    cursor += sizeof(size_t);
                    const uint8_t dir = (uint8_t) ob->direction;
                    memcpy(cursor, &dir, sizeof(uint8_t));
                    cursor += sizeof(uint8_t);
                    const uint8_t sorted = (uint8_t) (ob->sorted ? 1 : 0);
                    memcpy(cursor, &sorted, sizeof(uint8_t));
                    cursor += sizeof(uint8_t);
                    if (ob->size > 0) {
                        const size_t entries_bytes = ob->size * sizeof(md_orderbook_entry);
                        memcpy(cursor, ob->entries, entries_bytes);
                        cursor += entries_bytes;
                    }
                }
            }

            // 4) Serialize ask order book
            {
                const uint8_t has_ask = tick->ask ? 1 : 0;
                memcpy(cursor, &has_ask, sizeof(uint8_t));
                cursor += sizeof(uint8_t);
                if (has_ask) {
                    const md_orderbook* ob = tick->ask;
                    memcpy(cursor, &ob->capacity, sizeof(size_t));
                    cursor += sizeof(size_t);
                    memcpy(cursor, &ob->size, sizeof(size_t));
                    cursor += sizeof(size_t);
                    const uint8_t dir = (uint8_t) ob->direction;
                    memcpy(cursor, &dir, sizeof(uint8_t));
                    cursor += sizeof(uint8_t);
                    const uint8_t sorted = (uint8_t) (ob->sorted ? 1 : 0);
                    memcpy(cursor, &sorted, sizeof(uint8_t));
                    cursor += sizeof(uint8_t);
                    if (ob->size > 0) {
                        const size_t entries_bytes = ob->size * sizeof(md_orderbook_entry);
                        memcpy(cursor, ob->entries, entries_bytes);
                        cursor += entries_bytes;
                    }
                }
            }
            break;
        }
        case DTYPE_BAR:
            WRITE_PAYLOAD(md_candlestick, bar_data);
            break;
        case DTYPE_REPORT:
            WRITE_PAYLOAD(md_trade_report, trade_report);
            break;
        case DTYPE_INSTRUCTION:
            WRITE_PAYLOAD(md_trade_instruction, trade_instruction);
            break;
        case DTYPE_UNKNOWN:
        case DTYPE_MARKET_DATA:
        default:
            // Nothing else to copy for unknown/aggregate.
            break;
    }

#undef WRITE_PAYLOAD
    return (size_t) (cursor - out);
}

static inline const md_variant* c_md_deserialize(const char* src, istr_map* istr_pool, allocator_protocol* allocator) {
    if (!src) return NULL;

    const char*  cursor = src;

    // Step 1: Read dtype
    md_data_type dtype = (md_data_type) cursor[0];
    cursor += sizeof(uint8_t);

    // Step 2: Read the wire meta_info
    session_datetime_t dt;
    memcpy(&dt, cursor, sizeof(session_datetime_t));
    cursor += sizeof(session_datetime_t);

    uint32_t ticker_len = 0;
    memcpy(&ticker_len, cursor, sizeof(uint32_t));
    cursor += sizeof(uint32_t);

    // The wire ticker is borrowed from `src`; adopt it into the pool so the
    // returned variant owns its ticker.
    const char* ticker = cursor;
    cursor += ticker_len + 1;

    // Step 3: Allocate through the single constructor; it interns the ticker
    // and gives a full tick its books.
    md_variant* market_data = c_md_new(dtype, ticker_len > 0 ? ticker : NULL, 0., istr_pool, allocator);
    if (!market_data) return NULL;

    md_meta* meta = &market_data->meta_info;
    memcpy(&meta->dt, &dt, sizeof(session_datetime_t));

    // Step 4: Deserialize payload
#define READ_PAYLOAD(member_type, member_name)                                                \
    do {                                                                                      \
        member_type* p = &market_data->member_name;                                           \
        memcpy(((char*) p) + sizeof(md_meta), cursor, sizeof(member_type) - sizeof(md_meta)); \
        cursor += sizeof(member_type) - sizeof(md_meta);                                      \
    } while (0)
    switch (meta->dtype) {
        case DTYPE_INTERNAL:
            READ_PAYLOAD(md_internal, internal);
            break;
        case DTYPE_TRANSACTION:
            READ_PAYLOAD(md_transaction_data, transaction_data);
            break;
        case DTYPE_ORDER:
            READ_PAYLOAD(md_order_data, order_data);
            break;
        case DTYPE_TICK_LITE:
            READ_PAYLOAD(md_tick_data_lite, tick_data_lite);
            break;
        case DTYPE_TICK: {
            // Special-case deserialization for md_tick_data
            md_tick_data* tick = &market_data->tick_data_full;

            // 1) Read tick_data_lite payload (without meta_info)
            memcpy(((char*) &tick->lite) + sizeof(md_meta), cursor, sizeof(md_tick_data_lite) - sizeof(md_meta));
            cursor += sizeof(md_tick_data_lite) - sizeof(md_meta);

            // 2) Read fixed tick fields
            memcpy(&tick->total_bid_volume, cursor, sizeof(double));
            cursor += sizeof(double);
            memcpy(&tick->total_ask_volume, cursor, sizeof(double));
            cursor += sizeof(double);
            memcpy(&tick->weighted_bid_price, cursor, sizeof(double));
            cursor += sizeof(double);
            memcpy(&tick->weighted_ask_price, cursor, sizeof(double));
            cursor += sizeof(double);

            // 3) Read bid order book
            {
                uint8_t has_bid = 0;
                memcpy(&has_bid, cursor, sizeof(uint8_t));
                cursor += sizeof(uint8_t);
                if (has_bid) {
                    size_t  capacity = 0, size = 0;
                    uint8_t dir_byte = 0, sorted_byte = 0;
                    memcpy(&capacity, cursor, sizeof(size_t));
                    cursor += sizeof(size_t);
                    memcpy(&size, cursor, sizeof(size_t));
                    cursor += sizeof(size_t);
                    memcpy(&dir_byte, cursor, sizeof(uint8_t));
                    cursor += sizeof(uint8_t);
                    memcpy(&sorted_byte, cursor, sizeof(uint8_t));
                    cursor += sizeof(uint8_t);

                    // The tick was born with its books: keep the born book when
                    // the wire book fits it, otherwise swap in a child of the
                    // serialized capacity.
                    md_orderbook* ob = c_md_orderbook_resize(&tick->bid, capacity, (const md_tick_data*) market_data, allocator);
                    if (!ob) {
                        c_md_free(market_data);
                        return NULL;
                    }
                    ob->size      = size;
                    ob->direction = (md_direction) dir_byte;
                    ob->sorted    = (int) (sorted_byte ? 1 : 0);

                    if (size > 0) {
                        const size_t bytes_in_src = size * sizeof(md_orderbook_entry);
                        const size_t size_to_copy = (size > capacity) ? capacity : size;
                        if (size_to_copy > 0) {
                            memcpy(ob->entries, cursor, size_to_copy * sizeof(md_orderbook_entry));
                        }
                        cursor += bytes_in_src;
                        if (size > capacity) {
                            ob->size = capacity;  // clamp to capacity
                        }
                    }
                }
                // A wire record without a book keeps the empty born book:
                // a full tick always owns both.
            }

            // 4) Read ask order book
            {
                uint8_t has_ask = 0;
                memcpy(&has_ask, cursor, sizeof(uint8_t));
                cursor += sizeof(uint8_t);
                if (has_ask) {
                    size_t  capacity = 0, size = 0;
                    uint8_t dir_byte = 0, sorted_byte = 0;
                    memcpy(&capacity, cursor, sizeof(size_t));
                    cursor += sizeof(size_t);
                    memcpy(&size, cursor, sizeof(size_t));
                    cursor += sizeof(size_t);
                    memcpy(&dir_byte, cursor, sizeof(uint8_t));
                    cursor += sizeof(uint8_t);
                    memcpy(&sorted_byte, cursor, sizeof(uint8_t));
                    cursor += sizeof(uint8_t);

                    // The tick was born with its books: keep the born book when
                    // the wire book fits it, otherwise swap in a child of the
                    // serialized capacity.
                    md_orderbook* ob = c_md_orderbook_resize(&tick->ask, capacity, (const md_tick_data*) market_data, allocator);
                    if (!ob) {
                        c_md_free(market_data);
                        return NULL;
                    }
                    ob->size      = size;
                    ob->direction = (md_direction) dir_byte;
                    ob->sorted    = (int) (sorted_byte ? 1 : 0);

                    if (size > 0) {
                        const size_t bytes_in_src = size * sizeof(md_orderbook_entry);
                        const size_t size_to_copy = (size > capacity) ? capacity : size;
                        if (size_to_copy > 0) {
                            memcpy(ob->entries, cursor, size_to_copy * sizeof(md_orderbook_entry));
                        }
                        cursor += bytes_in_src;
                        if (size > capacity) {
                            ob->size = capacity;  // clamp to capacity
                        }
                    }
                }
                // A wire record without a book keeps the empty born book:
                // a full tick always owns both.
            }
            break;
        }
        case DTYPE_BAR:
            READ_PAYLOAD(md_candlestick, bar_data);
            break;
        case DTYPE_REPORT:
            READ_PAYLOAD(md_trade_report, trade_report);
            break;
        case DTYPE_INSTRUCTION:
            READ_PAYLOAD(md_trade_instruction, trade_instruction);
            break;
        case DTYPE_UNKNOWN:
        case DTYPE_MARKET_DATA:
        default:
            // Nothing else to copy for unknown/aggregate.
            break;
    }
#undef READ_PAYLOAD
    return market_data;
}

static inline md_orderbook* c_md_orderbook_new(size_t book_size, const md_tick_data* parent, allocator_protocol* allocator) {
    size_t size = sizeof(md_orderbook) + book_size * sizeof(md_orderbook_entry);
    if (size == 0) return NULL;

    md_orderbook* orderbook = NULL;

    if (parent) {
        // A child must be allocated by the allocator owning the parent: when
        // the caller left the allocator out, derive it from the parent block.
        if (!allocator) allocator = c_ap_protocol_from_ptr(parent);
        orderbook = (md_orderbook*) c_ap_alloc_child(size, allocator, parent);
    }
    else {
        orderbook = (md_orderbook*) c_ap_alloc(size, allocator);
    }

    if (!orderbook) return NULL;
    orderbook->capacity = book_size;
    return orderbook;
}

static inline md_orderbook* c_md_orderbook_resize(md_orderbook** slot, size_t book_size, const md_tick_data* parent, allocator_protocol* allocator) {
    if (!slot) return NULL;

    md_orderbook* orderbook = *slot;
    if (orderbook && orderbook->capacity == book_size) return orderbook;

    if (orderbook) {
        c_md_orderbook_free(orderbook);
        *slot = NULL;
    }

    orderbook = c_md_orderbook_new(book_size, parent, allocator);
    if (orderbook) *slot = orderbook;
    return orderbook;
}

static inline void c_md_orderbook_free(md_orderbook* orderbook) {
    if (!orderbook) return;
    c_ap_free(orderbook);
}

static inline int c_md_orderbook_sort(md_orderbook* orderbook) {
    if (!orderbook || orderbook->size == 0 || orderbook->sorted) return MD_OK;

    if (orderbook->direction == DIRECTION_LONG) {
        qsort(orderbook->entries, orderbook->size, sizeof(md_orderbook_entry), c_md_compare_bid);
    }
    else if (orderbook->direction == DIRECTION_SHORT) {
        qsort(orderbook->entries, orderbook->size, sizeof(md_orderbook_entry), c_md_compare_ask);
    }
    else {
        // Invalid direction
        return MD_ERR_INVALID_INPUT;
    }

    orderbook->sorted = 1;
    return MD_OK;
}

static inline bool c_md_state_working(md_order_state state) {
    switch (state) {
        case STATE_SENT:
        case STATE_PLACED:
        case STATE_PARTFILLED:
        case STATE_CANCELING:
            return true;
        default:
            return false;
    }
}

static inline bool c_md_state_placed(md_order_state state) {
    switch (state) {
        case STATE_PLACED:
        case STATE_PARTFILLED:
        case STATE_CANCELING:
            return true;
        default:
            return false;
    }
}

static inline bool c_md_state_done(md_order_state state) {
    switch (state) {
        case STATE_FILLED:
        case STATE_CANCELED:
        case STATE_REJECTED:
        case STATE_INVALID:
            return true;
        default:
            return false;
    }
}

static inline bool c_md_state_cancellable(md_order_state state) {
    switch (state) {
        case STATE_SENT:
        case STATE_PLACED:
        case STATE_PARTFILLED:
            return true;
        default:
            return false;
    }
}

static inline int c_md_compare_ptr(const void* a, const void* b) {
    const md_meta* md_a  = *(const md_meta* const*) a;
    const md_meta* md_b  = *(const md_meta* const*) b;
    double         key_a = c_md_dt_sort_key(&md_a->dt);
    double         key_b = c_md_dt_sort_key(&md_b->dt);

    if (key_a < key_b) return -1;
    if (key_a > key_b) return 1;
    return 0;
}

static inline int c_md_compare_bid(const void* a, const void* b) {
    const md_orderbook_entry* entry_a = (const md_orderbook_entry*) a;
    const md_orderbook_entry* entry_b = (const md_orderbook_entry*) b;

    if (entry_a->n_orders == 0 && entry_b->n_orders == 0) return 0;
    if (entry_b->n_orders == 0) return -1;
    if (entry_a->n_orders == 0) return 1;

    if (entry_a->price < entry_b->price) return 1;
    if (entry_a->price > entry_b->price) return -1;
    return 0;
}

static inline int c_md_compare_ask(const void* a, const void* b) {
    const md_orderbook_entry* entry_a = (const md_orderbook_entry*) a;
    const md_orderbook_entry* entry_b = (const md_orderbook_entry*) b;

    if (entry_a->n_orders == 0 && entry_b->n_orders == 0) return 0;
    if (entry_b->n_orders == 0) return -1;
    if (entry_a->n_orders == 0) return 1;

    if (entry_a->price < entry_b->price) return -1;
    if (entry_a->price > entry_b->price) return 1;
    return 0;
}

static inline int c_md_compare_id(const md_id* id1, const md_id* id2) {
    switch (id1->id_type) {
        case MID_STRING:
            return strcmp(id1->data, id2->data);
        case MID_BYTE:
        case MID_UUID:
            return memcmp(id1->data, id2->data, ID_SIZE);
        case MID_UINT64: {
            uint64_t v1, v2;
            memcpy(&v1, id1->data, sizeof(uint64_t));
            memcpy(&v2, id2->data, sizeof(uint64_t));
            if (v1 < v2) return -1;
            if (v1 > v2) return 1;
            return 0;
        }
        case MID_INT64: {
            int64_t v1, v2;
            memcpy(&v1, id1->data, sizeof(int64_t));
            memcpy(&v2, id2->data, sizeof(int64_t));
            if (v1 < v2) return -1;
            if (v1 > v2) return 1;
            return 0;
        }
        case MID_UINT128: {
            uint128_t v1, v2;
            memcpy(&v1, id1->data, sizeof(uint128_t));
            memcpy(&v2, id2->data, sizeof(uint128_t));
            return c_u128_cmp(v1, v2);
        }
        case MID_INT128: {
            int128_t v1, v2;
            memcpy(&v1, id1->data, sizeof(int128_t));
            memcpy(&v2, id2->data, sizeof(int128_t));
            return c_i128_cmp(v1, v2);
        }
        default:
            return memcmp(id1->data, id2->data, ID_SIZE);
    }
}

static inline bool c_md_id_equal(const md_id* id1, const md_id* id2) {
    return c_md_compare_id(id1, id2) == 0;
}

static inline int c_md_compare_long_id(const long_md_id* id1, const long_md_id* id2) {
    switch (id1->id_type) {
        case MID_STRING:
            return strcmp(id1->data, id2->data);
        case MID_BYTE:
        case MID_UUID:
            return memcmp(id1->data, id2->data, LONG_ID_SIZE);
        case MID_UINT64: {
            uint64_t v1, v2;
            memcpy(&v1, id1->data, sizeof(uint64_t));
            memcpy(&v2, id2->data, sizeof(uint64_t));
            if (v1 < v2) return -1;
            if (v1 > v2) return 1;
            return 0;
        }
        case MID_INT64: {
            int64_t v1, v2;
            memcpy(&v1, id1->data, sizeof(int64_t));
            memcpy(&v2, id2->data, sizeof(int64_t));
            if (v1 < v2) return -1;
            if (v1 > v2) return 1;
            return 0;
        }
        case MID_UINT128: {
            uint128_t v1, v2;
            memcpy(&v1, id1->data, sizeof(uint128_t));
            memcpy(&v2, id2->data, sizeof(uint128_t));
            return c_u128_cmp(v1, v2);
        }
        case MID_INT128: {
            int128_t v1, v2;
            memcpy(&v1, id1->data, sizeof(int128_t));
            memcpy(&v2, id2->data, sizeof(int128_t));
            return c_i128_cmp(v1, v2);
        }
        default:
            return memcmp(id1->data, id2->data, LONG_ID_SIZE);
    }
}

static inline bool c_md_long_id_equal(const long_md_id* id1, const long_md_id* id2) {
    return c_md_compare_long_id(id1, id2) == 0;
}

static inline bool c_md_filter(const md_variant* market_data, md_filter_flag flags) {
    if (!market_data) return false;
    md_data_type dtype = market_data->meta_info.dtype;

    if (flags & MD_FILTER_NO_INTERNAL && dtype == DTYPE_INTERNAL) {
        return false;
    }

    // THE gold rule for ruling out cancel data: cancels arrive in TWO ways
    // — a canceling order (DTYPE_ORDER with a cancel-offset side) and a
    // cancelled transaction report (DTYPE_TRANSACTION with a cancel-offset
    // side) — and the ONLY reliable discriminator is the side-derived
    // md_offset (c_md_side_offset(side) == OFFSET_CANCEL). NO_CANCEL must
    // cover BOTH dtypes, else a canceling order slips through the filter.
    if (flags & MD_FILTER_NO_CANCEL) {
        if (dtype == DTYPE_TRANSACTION) {
            md_side side = market_data->transaction_data.side;
            if (c_md_side_offset(side) == OFFSET_CANCEL) return false;
        }
        else if (dtype == DTYPE_ORDER) {
            md_side side = market_data->order_data.side;
            if (c_md_side_offset(side) == OFFSET_CANCEL) return false;
        }
    }

    if (flags & MD_FILTER_NO_AUCTION) {
        session_phase phase = market_data->meta_info.dt.time.phase;
        if (phase == SESSION_PHASE_OPEN_AUCTION || phase == SESSION_PHASE_CLOSE_AUCTION) return false;
    }

    if (flags & MD_FILTER_NO_BREAK) {
        session_phase phase = market_data->meta_info.dt.time.phase;
        if (phase == SESSION_PHASE_BREAK || phase == SESSION_PHASE_PREOPEN || phase == SESSION_PHASE_SUSPENDED || phase == SESSION_PHASE_CLOSED) return false;
    }

    if (flags & MD_FILTER_NO_ORDER && dtype == DTYPE_ORDER) {
        return false;
    }

    if (flags & MD_FILTER_NO_TRADE && dtype == DTYPE_TRANSACTION) {
        return false;
    }

    if (flags & MD_FILTER_NO_TICK && (dtype == DTYPE_TICK || dtype == DTYPE_TICK_LITE)) {
        return false;
    }

    return true;
}

static inline void c_md_filter_enable(md_filter_flag* flags, md_filter_flag flag_to_enable) {
    *flags |= flag_to_enable;
}

static inline void c_md_filter_disable(md_filter_flag* flags, md_filter_flag flag_to_disable) {
    *flags &= ~flag_to_disable;
}

#endif  // C_MARKET_DATA_H