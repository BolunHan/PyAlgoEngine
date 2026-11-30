#ifndef C_EX_PROFILE_BASE_H
#define C_EX_PROFILE_BASE_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
typedef SSIZE_T ssize_t;
#else
#include <sys/types.h>
#endif
#include <time.h>

#if defined(_WIN32) || defined(_WIN64)
/**
 * @brief POSIX-compatible localtime_r/gmtime_r wrappers over the MSVC *_s variants.
 * @return Pointer to result on success, NULL on failure (POSIX semantics).
 */
static inline struct tm* localtime_r(const time_t* timer, struct tm* result) {
    return localtime_s(result, timer) == 0 ? result : NULL;
}

static inline struct tm* gmtime_r(const time_t* timer, struct tm* result) {
    return gmtime_s(result, timer) == 0 ? result : NULL;
}
#endif

// ========== Constants ==========

#ifndef SECONDS_PER_DAY
#define SECONDS_PER_DAY 86400
#endif

#ifndef SECONDS_PER_HOUR
#define SECONDS_PER_HOUR 3600
#endif

#ifndef SECONDS_PER_MINUTE
#define SECONDS_PER_MINUTE 60
#endif

#ifndef NANOS_PER_SECOND
#define NANOS_PER_SECOND 1000000000
#endif

#ifndef MICROS_PER_SECOND
#define MICROS_PER_SECOND 1000000
#endif

#ifndef UNIX_EPOCH_ORDINAL
#define UNIX_EPOCH_ORDINAL ((uint32_t) 719163)
#endif

#ifndef EX_PROFILE_ID_SIZE
#define EX_PROFILE_ID_SIZE 64
#endif

#ifndef EX_PROFILE_MIN_YEAR
#define EX_PROFILE_MIN_YEAR ((uint16_t) 1)
#endif

#ifndef EX_PROFILE_MAX_YEAR
#define EX_PROFILE_MAX_YEAR ((uint16_t) 9999)
#endif

#ifndef EX_PROFILE_MAX_ORDINAL
#define EX_PROFILE_MAX_ORDINAL ((uint32_t) 3652059)
#endif

#ifndef EX_PROFILE_DEFAULT_DATE_YEAR
#define EX_PROFILE_DEFAULT_DATE_YEAR ((uint16_t) 1970)
#endif

#ifndef EX_PROFILE_DEFAULT_DATE_MONTH
#define EX_PROFILE_DEFAULT_DATE_MONTH ((uint8_t) 1)
#endif

#ifndef EX_PROFILE_DEFAULT_DATE_DAY
#define EX_PROFILE_DEFAULT_DATE_DAY ((uint8_t) 1)
#endif

static const uint8_t DAYS_IN_MONTH_TABLE[12] = {
    31u, 28u, 31u, 30u, 31u, 30u, 31u, 31u, 30u, 31u, 30u, 31u
};

static const uint16_t DAYS_BEFORE_MONTH_TABLE[12] = {
    0u, 31u, 59u, 90u, 120u, 151u, 181u, 212u, 243u, 273u, 304u, 334u
};

#define HMS_TO_TS(H, M, S) ((double) (H) * SECONDS_PER_HOUR + (double) (M) * SECONDS_PER_MINUTE + (double) (S))

// ========== Layout Control ==========

#ifndef EX_PROFILE_SESSION_DATE_NO_PADDING
#define EX_PROFILE_SESSION_DATE_NO_PADDING 1
#endif

// ========== Structs ==========

typedef enum session_type {
    SESSION_TYPE_NON_TRADING    = 0,
    SESSION_TYPE_NORMINAL       = 1 << 0,
    SESSION_TYPE_SUSPENDED      = 1 << 1,
    SESSION_TYPE_HALF_DAY       = 1 << 2,
    SESSION_TYPE_CIRCUIT_BREAK  = 1 << 4,
} session_type;

typedef enum session_phase {
    // 0b1000 << 4 : trading bitmask
    // 0b0100 << 4 : auction bitmask
    // 0b00xx << 4 : variant code
    SESSION_PHASE_UNKNOWN       = 0x00,  // 0b0000 << 4
    SESSION_PHASE_BREAK         = 0x10,  // 0b0001 << 4
    SESSION_PHASE_SUSPENDED     = 0x20,  // 0b0010 << 4
    SESSION_PHASE_CLOSED        = 0x30,  // 0b0011 << 4
    SESSION_PHASE_PREOPEN       = 0x40,  // 0b0100 << 4
    SESSION_PHASE_OPEN_AUCTION  = 0x80,  // 0b1100 << 4
    SESSION_PHASE_CLOSE_AUCTION = 0xC0,  // 0b1101 << 4
    SESSION_PHASE_CONTINUOUS    = 0xD0,  // 0b1000 << 4

    SESSION_PHASE_MASK = 0xF0
} session_phase;

typedef enum auction_phase {
    AUCTION_PHASE_NONE          = 0x00,
    AUCTION_PHASE_ACTIVE        = 0x01,
    AUCTION_PHASE_NO_CANCEL     = 0x02,
    AUCTION_PHASE_FROZEN        = 0x03,
    AUCTION_PHASE_UNCROSSING    = 0x04,
    AUCTION_PHASE_DONE          = 0x05,

    AUCTION_PHASE_MASK = 0x0F
} auction_phase;

// typedef struct session_time_t {
//     double        elapsed_seconds;
//     uint8_t       hour;
//     uint8_t       minute;
//     uint8_t       second;
//     uint32_t      nanosecond;
//     session_phase phase;
// } session_time_t;

typedef struct session_time_t {
    double   elapsed_seconds;
    uint32_t nanosecond;
    uint8_t  hour;
    uint8_t  minute;
    uint8_t  second;
    uint8_t  phase;  // for cache line friendliness, session_phase is stored as uint8_t
    // In the future, the auction_phase will also be stored in this struct, as the lower 4-bits of the phase byte.
    // For now, it is not stored but, using == to compare phase with session_phase enum is not recommended, use bitmasking with SESSION_PHASE_MASK instead.
} session_time_t;

typedef struct session_date_t {
    uint16_t year;   // 0-9999
    uint8_t  month;  // 1-12
    uint8_t  day;    // 1-31
#if EX_PROFILE_SESSION_DATE_NO_PADDING
    uint16_t stype;  // session_type, widened to uint16_t so the struct has no suffix padding byte.
#else
    uint8_t stype;  // session_type, stored as uint8_t for cache line friendliness.
#endif
} session_date_t;

#if EX_PROFILE_SESSION_DATE_NO_PADDING
/* The struct is memcpy'd raw into serialized buffers (e.g. c_md_serialize), so
 * the in-memory image must be fully determined by the fields — no padding — and
 * the widened uint16_t stype pins the byte order. All supported targets
 * (x86-64 Linux, x86-64/ARM64 Windows) are little-endian; a big-endian host
 * only affects loading pre-existing little-endian blobs, so this is an
 * informational diagnostic rather than a hard assertion. */
#if defined(_WIN32) || defined(_WIN64)
/* Windows (x86/x64/ARM64) is always little-endian — no diagnostic. */
#elif defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#pragma message("[COMPILE] [DBG] Known big-endian platform: session_date_t raw blobs are byte-order specific; pre-existing little-endian blobs may fail to load. Set EX_PROFILE_SESSION_DATE_NO_PADDING=0 to opt out.")
#endif

_Static_assert(
    sizeof(session_date_t) == 6,
    "session_date_t must be exactly 6 bytes with EX_PROFILE_SESSION_DATE_NO_PADDING"
);
#endif

typedef struct session_datetime_t {
    session_time_t time;
    session_date_t date;
    double         unix_ts;
    double         ts;
    uint32_t       ordinal;
} session_datetime_t;

typedef struct session_time_range_t {
    session_time_t start;
    session_time_t end;
    double         elapsed_seconds;
} session_time_range_t;

typedef struct session_date_range_t {
    session_date_t start;
    session_date_t end;
    size_t         n_days;
    session_date_t dates[];
} session_date_range_t;

typedef struct call_auction {
    session_time_t              auction_start;
    const session_time_range_t* active;
    const session_time_range_t* no_cancel;
    const session_time_range_t* frozen;
    session_time_t              uncross;
    session_time_t              auction_end;
} call_auction;

typedef struct session_break {
    session_time_t        break_start;
    session_time_t        break_end;
    double                break_start_ts;        // From midnight, not from session start, cached for break adjustment calculation
    double                break_end_ts;          // From midnight, not from session start, cached for break adjustment calculation
    double                break_length_seconds;  // Cached for break adjustment calculation
    struct session_break* next;
} session_break;

typedef struct exchange_profile exchange_profile;
typedef void (*ex_profile_on_activate_func)(const exchange_profile* profile);
typedef void (*ex_profile_on_deactivate_func)(const exchange_profile* profile);
typedef session_date_range_t* (*ex_profile_trade_calendar_func)(const session_date_t* start_date, const session_date_t* end_date);
typedef auction_phase (*ex_profile_resolve_auction_phase_func)(double ts);
typedef session_phase (*ex_profile_resolve_session_phase_func)(double ts);
typedef session_type (*ex_profile_resolve_session_type_func)(uint16_t year, uint8_t month, uint8_t day);

typedef struct exchange_profile {
    char                                  profile_id[EX_PROFILE_ID_SIZE];  // Unique identifier for the exchange profile (e.g., "NYSE", "NASDAQ")
    session_time_t                        session_start;                   // Continuous session start time
    session_time_t                        session_end;                     // Continuous session end time
    double                                session_start_ts;                // Continuous session start time in seconds from midnight, cached for session phase resolution and break adjustment calculation
    double                                session_end_ts;                  // Continuous session end time in seconds from midnight. For continuous session filtering.
    double                                session_length_seconds;          // Continuous session length in seconds, cached for break adjustment calculation
    const call_auction*                   open_call_auction;               // Pointer to open call auction details (if applicable)
    const call_auction*                   close_call_auction;              // Pointer to close call auction details (if applicable)
    const session_break*                  session_breaks;                  // Linked list of session breaks (if applicable)
    const char*                           time_zone;                       // IANA time zone string (e.g., "UTC", "America/New_York")
    double                                tz_offset_seconds;               // Time zone offset in seconds from UTC (e.g., -18000 for EST). Subject to machine local time zone to UTC conversion

    // Function pointers for exchange-specific logic
    ex_profile_on_activate_func           on_activate;
    ex_profile_on_deactivate_func         on_deactivate;
    ex_profile_trade_calendar_func        trade_calendar;
    ex_profile_resolve_auction_phase_func resolve_auction_phase;
    ex_profile_resolve_session_phase_func resolve_session_phase;
    ex_profile_resolve_session_type_func  resolve_session_type;
} exchange_profile;

typedef void (*ex_profile_activation_callback)(const exchange_profile* previous_profile, const exchange_profile* new_profile, void* user_data);

typedef struct ex_profile_activation_listener {
    uintptr_t                              listener_id;
    ex_profile_activation_callback         callback;
    void*                                  user_data;
    struct ex_profile_activation_listener* next;
} ex_profile_activation_listener;

// ========== Forward Declaration ==========

#if defined(_WIN32) || defined(_WIN64)
// Windows: the globals live in the dedicated pure-C c_ex_profile_base DLL
// (built by setup.py). The DLL build compiles without EX_PROFILE_DLL_IMPORT
// and exports the variables; consumer extensions define the macro and link
// the import library, so every use is a plain dllimport indirection
// resolved at load. The test linkage shim still resolves via GetProcAddress
// against the DLL image.
#if defined(EX_PROFILE_DLL_IMPORT)
__declspec(dllimport) extern const exchange_profile*         EX_PROFILE;
__declspec(dllimport) extern const session_date_range_t*     EX_TRADE_CALENDAR_CACHE;
__declspec(dllimport) extern ex_profile_activation_listener* EX_PROFILE_ACTIVATION_LISTENERS;
__declspec(dllimport) extern const exchange_profile          EX_PROFILE_DEFAULT;
#else
__declspec(dllexport) extern const exchange_profile*         EX_PROFILE;
__declspec(dllexport) extern const session_date_range_t*     EX_TRADE_CALENDAR_CACHE;
__declspec(dllexport) extern ex_profile_activation_listener* EX_PROFILE_ACTIVATION_LISTENERS;
__declspec(dllexport) extern const exchange_profile          EX_PROFILE_DEFAULT;
#endif
#else
extern const exchange_profile*         EX_PROFILE;
extern const session_date_range_t*     EX_TRADE_CALENDAR_CACHE;
extern ex_profile_activation_listener* EX_PROFILE_ACTIVATION_LISTENERS;
extern const exchange_profile          EX_PROFILE_DEFAULT;
#endif

// ========== Runtime Sharing ==========
// POSIX: the globals live in c_ex_profile_base.c (compiled into
// c_exchange_profile) and consumer extensions reference them directly —
// the ELF loader binds them at load after c_ex_profile_promote_globals()
// (dlopen RTLD_GLOBAL self-promotion). Zero indirection, zero per-use
// cost, and activation switches are visible to every extension.
// Windows: the same globals live in the dedicated c_ex_profile_base DLL;
// consumers link its import library (see the dllimport declarations
// above) — no per-extension slots, no runtime lookup, no init calls.

/* Defined in c_ex_profile_base.c: POSIX symbol promotion (dlopen
 * RTLD_GLOBAL); no-op on Windows. Called once from c_exchange_profile's
 * module init before any consumer extension loads. */
int                                 c_ex_profile_promote_globals(void);

static inline double                c_utc_offset_seconds(void);
static inline int                   c_ex_profile_time_compare(const void* t1, const void* t2);
static inline double                c_ex_profile_time_to_ts(uint8_t hour, uint8_t minute, uint8_t second, uint32_t nanosecond);
static inline double                c_ex_profile_unix_to_ts(double unix_ts);
static inline double                c_ex_profile_ts_to_elapsed(double elapsed);

static inline int                   c_ex_profile_date_compare(const void* d1, const void* d2);
static inline uint32_t              c_ex_profile_days_before_year(uint16_t year);
static inline bool                  c_ex_profile_is_leap_year(uint16_t year);
static inline uint8_t               c_ex_profile_days_in_month(uint16_t year, uint8_t month);
static inline bool                  c_ex_profile_date_is_valid(const session_date_t* date);
static inline uint32_t              c_ex_profile_date_to_ordinal(const session_date_t* date);
static inline uint32_t              c_ex_profile_unix_to_ordinal(double unix_ts, double tz_offset_seconds);
static inline int                   c_ex_profile_date_from_ordinal(uint32_t ordinal, session_date_t* out);
static inline int                   c_ex_profile_date_from_year_day(uint16_t year, uint32_t day_of_year, session_date_t* out);
static inline int                   c_ex_profile_next_day(const session_date_t* date, session_date_t* out);
static inline int                   c_ex_profile_previous_day(const session_date_t* date, session_date_t* out);
static inline int                   c_ex_profile_days_after(const session_date_t* date, size_t days_after, session_date_t* out);
static inline int                   c_ex_profile_days_before(const session_date_t* date, size_t days_before, session_date_t* out);
static inline bool                  c_ex_profile_is_weekend(const session_date_t* date);
static inline session_date_range_t* c_ex_profile_date_range(const session_date_t* start_date, const session_date_t* end_date);

static inline void                  c_ex_profile_activate(const exchange_profile* profile);
static inline uintptr_t             c_ex_profile_register_activation_listener(ex_profile_activation_callback callback, void* user_data);
static inline int                   c_ex_profile_deregister_activation_listener(uintptr_t listener_id);

static inline session_time_t*       c_ex_profile_session_time_new(uint8_t hour, uint8_t minute, uint8_t second, uint32_t nanosecond);
static inline int                   c_ex_profile_session_time_from_ts(double ts, session_time_t* out);
static inline int                   c_ex_profile_session_time_from_unix(double unix_ts, session_time_t* out);
static inline session_time_range_t* c_ex_profile_session_trange_between_time(const session_time_t* start_time, const session_time_t* end_time);
static inline session_time_range_t* c_ex_profile_session_trange_between_unix(double start_unix_ts, double end_unix_ts);

static inline session_date_t*       c_ex_profile_session_date_new(uint16_t year, uint8_t month, uint8_t day);
static inline int                   c_ex_profile_session_date_init(session_date_t* date, uint16_t year, uint8_t month, uint8_t day);
static inline int                   c_ex_profile_session_date_from_unix(double unix_ts, session_date_t* out);
static inline double                c_ex_profile_session_date_to_unix(const session_date_t* date);
static inline size_t                c_ex_profile_session_date_index(const session_date_t* date, const session_date_range_t* drange);
static inline size_t                c_ex_profile_session_ymd_index(uint16_t year, uint8_t month, uint8_t day, const session_date_t* date_array, size_t n_days);
static inline session_date_range_t* c_ex_profile_session_drange_between(const session_date_t* start_date, const session_date_t* end_date);
static inline int                   c_ex_profile_session_trading_days_before(const session_date_t* market_date, size_t days, session_date_t* out);
static inline int                   c_ex_profile_session_trading_days_after(const session_date_t* market_date, size_t days, session_date_t* out);
static inline int                   c_ex_profile_nearest_trading_date(const session_date_t* market_date, bool previous, session_date_t* out);
static inline bool                  c_ex_profile_is_trading_day(const session_date_t* market_date);
static inline int                   c_ex_profile_trading_days_between(const session_date_t* start_date, const session_date_t* end_date, ssize_t* out);

static inline int                   c_ex_profile_session_datetime_from_unix(double unix_ts, session_datetime_t* out);
static inline int                   c_ex_profile_session_datetime_update(session_datetime_t* dt, double unix_ts);

static inline int                   c_session_time_init(session_time_t* time);
static inline int                   c_session_date_init(session_date_t* date);
static inline int                   c_session_datetime_init(session_datetime_t* datetime);

// ========== Generic Session Initializers ==========

/**
 * @brief Initialize a session_time_t to its canonical zero state.
 *
 * A zeroed session_time_t is a usable value: phase 0 is SESSION_PHASE_UNKNOWN,
 * the sentinel that marks the time as not set. The whole struct is zeroed
 * first so any padding is deterministic too — the raw image is used as a hash
 * key. The future auction-phase bits (the low nibble of phase) are
 * initialized here when they are introduced.
 *
 * @param time The time to initialize (NULL-safe).
 * @return 0 on success, -1 when time is NULL.
 */
static inline int c_session_time_init(session_time_t* time) {
    if (!time) return -1;

    memset(time, 0, sizeof(session_time_t));
    return 0;
}

/**
 * @brief Initialize a session_date_t to the default calendar date.
 *
 * An all-zero session_date_t is not a date: 0000-00-00 is outside the
 * proleptic Gregorian range the calendar API accepts and cannot be wrapped as
 * a Python date. The reset zeroes the whole struct first (padding included,
 * for raw hashing) and then writes the epoch date, so every initialized buffer
 * is representable; the session type stays the NON_TRADING default.
 *
 * @param date The date to initialize (NULL-safe).
 * @return 0 on success, -1 when date is NULL.
 */
static inline int c_session_date_init(session_date_t* date) {
    if (!date) return -1;

    memset(date, 0, sizeof(session_date_t));
    date->year  = EX_PROFILE_DEFAULT_DATE_YEAR;
    date->month = EX_PROFILE_DEFAULT_DATE_MONTH;
    date->day   = EX_PROFILE_DEFAULT_DATE_DAY;
    return 0;
}

/**
 * @brief Initialize a session_datetime_t to its canonical empty state.
 *
 * The whole struct is zeroed first, so the embedded time, the scalars and any
 * padding are deterministic and the raw image is safe to hash; unix_ts, ts and
 * ordinal are zero, with ordinal 0 the engine's "no session datetime yet"
 * marker. The embedded date is then reset to the default calendar date.
 *
 * @param datetime The datetime to initialize (NULL-safe).
 * @return 0 on success, -1 when datetime is NULL.
 */
static inline int c_session_datetime_init(session_datetime_t* datetime) {
    if (!datetime) return -1;

    memset(datetime, 0, sizeof(session_datetime_t));
    c_session_date_init(&datetime->date);
    return 0;
}

/**
 * @brief Initialize any session date/time value through one type-generic call.
 *
 * Selects by the pointer's static type at compile time: session_time_t* runs
 * the time initializer, session_date_t* the date initializer and
 * session_datetime_t* the datetime initializer. This is a C11 generic
 * selection, not function-like logic: each association names an ordinary
 * static inline function with the shared (ptr) -> int contract.
 *
 * @param ptr Pointer to the session value to initialize (mutable).
 * @return 0 on success, -1 when ptr is NULL.
 */
#define c_session_dt_init(ptr) _Generic((ptr), session_time_t*: c_session_time_init, session_date_t*: c_session_date_init, session_datetime_t*: c_session_datetime_init)(ptr)

// ========== Utilities Functions (session_time_t) ==========

static inline double c_utc_offset_seconds(void) {
    time_t    now = time(NULL);
    struct tm local_tm;
    struct tm gmt_tm;
    time_t    local_seconds = 0;
    time_t    gmt_seconds   = 0;
    double    diff_seconds  = 0.0;

    localtime_r(&now, &local_tm);
    gmtime_r(&now, &gmt_tm);

    local_seconds = mktime(&local_tm);
    gmt_seconds   = mktime(&gmt_tm);
    diff_seconds  = difftime(local_seconds, gmt_seconds);

    return diff_seconds;
}

static inline int c_ex_profile_time_compare(const void* t1, const void* t2) {
    // qsort function, returns 1, -1, or 0
    if (t1 == t2) return 0;
    if (!t1) return -1;
    if (!t2) return 1;

    const session_time_t* time1 = (const session_time_t*) t1;
    const session_time_t* time2 = (const session_time_t*) t2;
    if (time1->hour < time2->hour) return -1;
    if (time1->hour > time2->hour) return 1;
    if (time1->minute < time2->minute) return -1;
    if (time1->minute > time2->minute) return 1;
    if (time1->second < time2->second) return -1;
    if (time1->second > time2->second) return 1;
    if (time1->nanosecond < time2->nanosecond) return -1;
    if (time1->nanosecond > time2->nanosecond) return 1;
    return 0;
}

static inline double c_ex_profile_time_to_ts(uint8_t hour, uint8_t minute, uint8_t second, uint32_t nanosecond) {
    double total_seconds = hour * SECONDS_PER_HOUR + minute * SECONDS_PER_MINUTE + second + (double) nanosecond / NANOS_PER_SECOND;
    return total_seconds;
}

static inline double c_ex_profile_unix_to_ts(double unix_ts) {
    // When no active profile is set, fall back to the machine-local Unix day fraction.
    const double tz_offset     = EX_PROFILE ? EX_PROFILE->tz_offset_seconds : 0.0;
    double       total_seconds = fmod(unix_ts + tz_offset, (double) SECONDS_PER_DAY);
    return total_seconds;
}

static inline double c_ex_profile_ts_to_elapsed(double ts) {
    if (!EX_PROFILE) return 0.0;

    if (ts <= EX_PROFILE->session_start_ts) return ts - EX_PROFILE->session_start_ts;
    if (ts >= EX_PROFILE->session_end_ts) return EX_PROFILE->session_length_seconds + ts - EX_PROFILE->session_end_ts;

    double               break_elapsed = 0;
    const session_break* current_break = EX_PROFILE->session_breaks;
    while (current_break) {
        if (ts > current_break->break_end_ts) break_elapsed += current_break->break_length_seconds;
        else if (ts > current_break->break_start_ts) break_elapsed += ts - current_break->break_start_ts;
        else break;
        current_break = current_break->next;
    }

    return ts - break_elapsed - EX_PROFILE->session_start_ts;
}

// ========== Utilities Functions (session_date_t) ==========

static inline int c_ex_profile_date_compare(const void* d1, const void* d2) {
    // qsort function, returns 1, -1, or 0
    if (d1 == d2) return 0;
    if (!d1) return -1;
    if (!d2) return 1;

    const session_date_t* date1 = (const session_date_t*) d1;
    const session_date_t* date2 = (const session_date_t*) d2;
    if (date1->year < date2->year) return -1;
    if (date1->year > date2->year) return 1;
    if (date1->month < date2->month) return -1;
    if (date1->month > date2->month) return 1;
    if (date1->day < date2->day) return -1;
    if (date1->day > date2->day) return 1;
    return 0;
}

static inline uint32_t c_ex_profile_days_before_year(uint16_t year) {
    uint32_t y = (uint32_t) year - 1u;
    return 365u * y + (y / 4u) - (y / 100u) + (y / 400u);
}

static inline bool c_ex_profile_is_leap_year(uint16_t year) {
    if (year < EX_PROFILE_MIN_YEAR || year > EX_PROFILE_MAX_YEAR) return false;
    return ((year % 4u) == 0u) && (((year % 100u) != 0u) || ((year % 400u) == 0u));
}

static inline uint8_t c_ex_profile_days_in_month(uint16_t year, uint8_t month) {
    if (year < EX_PROFILE_MIN_YEAR || year > EX_PROFILE_MAX_YEAR || month < 1u || month > 12u) return 0u;
    uint8_t days = DAYS_IN_MONTH_TABLE[(uint8_t) (month - 1u)];
    if (month == 2u && c_ex_profile_is_leap_year(year)) days = 29u;
    return days;
}

static inline bool c_ex_profile_date_is_valid(const session_date_t* date) {
    uint8_t dim = 0u;
    if (!date) return false;
    dim = c_ex_profile_days_in_month(date->year, date->month);
    if (dim == 0u) return false;
    return date->day >= 1u && date->day <= dim;
}

static inline uint32_t c_ex_profile_date_to_ordinal(const session_date_t* date) {
    uint32_t ordinal = 0u;

    if (!date) return 0u;
    if (!c_ex_profile_date_is_valid(date)) return 0u;

    ordinal = c_ex_profile_days_before_year(date->year);
    ordinal += (uint32_t) DAYS_BEFORE_MONTH_TABLE[(uint8_t) (date->month - 1u)];
    if (date->month > 2u && c_ex_profile_is_leap_year(date->year)) {
        ordinal += 1u;
    }
    ordinal += (uint32_t) date->day;

    return ordinal;
}

static inline uint32_t c_ex_profile_unix_to_ordinal(double unix_ts, double tz_offset_seconds) {
    double shifted = unix_ts + tz_offset_seconds;
    double days    = floor(shifted / (double) SECONDS_PER_DAY);
    double ordinal = UNIX_EPOCH_ORDINAL + days;
    if (ordinal < 1.0 || ordinal > (double) EX_PROFILE_MAX_ORDINAL) return (uint32_t) -1;
    return (uint32_t) ordinal;
}

static inline int c_ex_profile_date_from_ordinal(uint32_t ordinal, session_date_t* out) {
    // Ordinal is 1-based: 1 == 0001-01-01
    // Use 400/100/4/1-year cycle decomposition to avoid binary search.
    // This matches the proleptic Gregorian calendar used by c_ex_profile_days_before_year().
    uint32_t max_ordinal = 0u;
    uint32_t n           = 0u;  // 0-based day index
    uint32_t n400        = 0u;
    uint32_t n100        = 0u;
    uint32_t n4          = 0u;
    uint32_t n1          = 0u;
    uint32_t day_of_year = 0u;  // 0-based day-of-year
    uint16_t year        = 0u;
    uint8_t  month       = 1u;
    uint8_t  is_leap     = 0u;

    if (!out) return -1;

    // Keep bounds consistent even if EX_PROFILE_MAX_YEAR is overridden.
    max_ordinal = c_ex_profile_days_before_year((uint16_t) (EX_PROFILE_MAX_YEAR + 1u));
    if (ordinal < 1u || ordinal > max_ordinal) return -1;

    n = ordinal - 1u;

    // Decompose days since 0001-01-01 into Gregorian year and day-of-year.
    // 400-year cycle: 146097 days
    n400 = n / 146097u;
    n %= 146097u;

    // 100-year cycle: 36524 days, but clamp to 0..3 within a 400-year cycle
    n100 = n / 36524u;
    if (n100 == 4u) n100 = 3u;
    n -= n100 * 36524u;

    // 4-year cycle: 1461 days
    n4 = n / 1461u;
    n %= 1461u;

    // 1-year cycle: 365 days, clamp to 0..3 within a 4-year cycle
    n1 = n / 365u;
    if (n1 == 4u) n1 = 3u;
    n -= n1 * 365u;

    year        = (uint16_t) (400u * n400 + 100u * n100 + 4u * n4 + n1 + 1u);
    day_of_year = n;

    is_leap = (uint8_t) (((year % 4u) == 0u) && (((year % 100u) != 0u) || ((year % 400u) == 0u)));

    // Convert day-of-year to month/day.
    // DAYS_BEFORE_MONTH_TABLE is for non-leap years; adjust for leap years after Feb.
    for (month = 1u; month <= 12u; ++month) {
        uint16_t next = 0u;
        if (month == 12u) {
            next = (uint16_t) (365u + is_leap);
        }
        else {
            next = DAYS_BEFORE_MONTH_TABLE[month];
            if (is_leap && month >= 2u) next = (uint16_t) (next + 1u);
        }
        if (day_of_year < (uint32_t) next) break;
    }

    {
        uint16_t start = DAYS_BEFORE_MONTH_TABLE[(uint8_t) (month - 1u)];
        if (is_leap && month > 2u) start = (uint16_t) (start + 1u);
        out->year  = year;
        out->month = month;
        out->day   = (uint8_t) ((uint16_t) (day_of_year - (uint32_t) start + 1u));
    }
    return 0;
}

static inline int c_ex_profile_date_from_year_day(uint16_t year, uint32_t day_of_year, session_date_t* out) {
    // day_of_year is 0-based: 0 == Jan 1
    uint8_t month   = 1u;
    uint8_t is_leap = 0u;

    if (!out) return -1;
    if (year < EX_PROFILE_MIN_YEAR || year > EX_PROFILE_MAX_YEAR) return -1;

    is_leap = (uint8_t) (((year % 4u) == 0u) && (((year % 100u) != 0u) || ((year % 400u) == 0u)));
    if (day_of_year >= (uint32_t) (365u + is_leap)) return -1;

    // Convert day-of-year to month/day.
    // DAYS_BEFORE_MONTH_TABLE is for non-leap years; adjust for leap years after Feb.
    for (month = 1u; month <= 12u; ++month) {
        uint16_t next = 0u;
        if (month == 12u) {
            next = (uint16_t) (365u + is_leap);
        }
        else {
            next = DAYS_BEFORE_MONTH_TABLE[month];
            if (is_leap && month >= 2u) next = (uint16_t) (next + 1u);
        }
        if (day_of_year < (uint32_t) next) break;
    }

    {
        uint16_t start = DAYS_BEFORE_MONTH_TABLE[(uint8_t) (month - 1u)];
        if (is_leap && month > 2u) start = (uint16_t) (start + 1u);
        out->year  = year;
        out->month = month;
        out->day   = (uint8_t) ((uint16_t) (day_of_year - (uint32_t) start + 1u));
    }

    return 0;
}

static inline int c_ex_profile_next_day(const session_date_t* date, session_date_t* out) {
    // Ultra-fast path for consecutive date iteration.
    if (!date || !out) return -1;
    if (!c_ex_profile_date_is_valid(date)) return -1;

    uint16_t year  = date->year;
    uint8_t  month = date->month;
    uint8_t  day   = date->day;
    uint8_t  dim   = c_ex_profile_days_in_month(year, month);
    if (dim == 0u) return -1;

    if (day < dim) {
        *out     = *date;
        out->day = (uint8_t) (day + 1u);
        return 0;
    }

    // End of month
    if (month < 12u) {
        *out       = *date;
        out->month = (uint8_t) (month + 1u);
        out->day   = 1u;
        return 0;
    }

    // End of year
    if (year >= EX_PROFILE_MAX_YEAR) return -1;
    *out       = *date;
    out->year  = (uint16_t) (year + 1u);
    out->month = 1u;
    out->day   = 1u;
    return 0;
}

static inline int c_ex_profile_previous_day(const session_date_t* date, session_date_t* out) {
    // Ultra-fast path for consecutive date iteration.
    // Returns 0 on success; -1 on invalid input or if decrementing would exceed supported range.
    // Supports in-place operation: out may alias date.
    if (!date || !out) return -1;
    if (!c_ex_profile_date_is_valid(date)) return -1;

    const uint16_t year  = date->year;
    const uint8_t  month = date->month;
    const uint8_t  day   = date->day;

    if (day > 1u) {
        *out     = *date;
        out->day = (uint8_t) (day - 1u);
        return 0;
    }

    // Beginning of month
    if (month > 1u) {
        const uint8_t prev_month = (uint8_t) (month - 1u);
        const uint8_t dim        = c_ex_profile_days_in_month(year, prev_month);
        if (dim == 0u) return -1;
        *out       = *date;
        out->month = prev_month;
        out->day   = dim;
        return 0;
    }

    // Beginning of year
    if (year <= EX_PROFILE_MIN_YEAR) return -1;
    {
        const uint16_t prev_year = (uint16_t) (year - 1u);
        const uint8_t  dim       = c_ex_profile_days_in_month(prev_year, 12u);
        if (dim == 0u) return -1;
        *out       = *date;
        out->year  = prev_year;
        out->month = 12u;
        out->day   = dim;
        return 0;
    }
}

static inline int c_ex_profile_days_after(const session_date_t* date, size_t days_after, session_date_t* out) {
    if (!date || !out) return -1;
    if (!c_ex_profile_date_is_valid(date)) return -1;

    if (days_after == 0u) {
        *out = *date;
        return 0;
    }

    // Ultra-fast small horizon: repeated next_day.
    if (days_after == 1u) return c_ex_profile_next_day(date, out);

    uint32_t ordinal = c_ex_profile_date_to_ordinal(date);
    if (ordinal == 0u) return -1;

    // Fast path: small horizon within the same year.
    {
        const uint16_t year          = date->year;
        const uint32_t start_of_year = c_ex_profile_days_before_year(year);
        const uint32_t day_of_year   = ordinal - start_of_year - 1u;
        const uint8_t  is_leap       = (uint8_t) (((year % 4u) == 0u) && (((year % 100u) != 0u) || ((year % 400u) == 0u)));
        const uint32_t year_len      = (uint32_t) (365u + is_leap);

        if (day_of_year < year_len) {
            const uint32_t remaining = (uint32_t) (year_len - 1u - day_of_year);
            if (days_after <= (size_t) remaining) {
                return c_ex_profile_date_from_year_day(year, (uint32_t) (day_of_year + (uint32_t) days_after), out);
            }
        }
    }

    // Long horizon: ordinal math + from_ordinal.
    // Guard against uint32_t wrap.
    if (days_after > (size_t) (UINT32_MAX - ordinal)) return -1;

    ordinal += (uint32_t) days_after;
    return c_ex_profile_date_from_ordinal(ordinal, out);
}

static inline int c_ex_profile_days_before(const session_date_t* date, size_t days_before, session_date_t* out) {
    if (!out || !date) return -1;
    if (!c_ex_profile_date_is_valid(date)) return -1;

    if (days_before == 0u) {
        *out = *date;
        return 0;
    }

    // Ultra-fast small horizon: repeated previous_day.
    if (days_before == 1u) return c_ex_profile_previous_day(date, out);

    uint32_t ordinal = c_ex_profile_date_to_ordinal(date);
    if (ordinal == 0u) return -1;

    // Fast path: small horizon within the same year.
    {
        const uint16_t year          = date->year;
        const uint32_t start_of_year = c_ex_profile_days_before_year(year);
        const uint32_t day_of_year   = ordinal - start_of_year - 1u;
        const uint8_t  is_leap       = (uint8_t) (((year % 4u) == 0u) && (((year % 100u) != 0u) || ((year % 400u) == 0u)));
        const uint32_t year_len      = (uint32_t) (365u + is_leap);

        if (day_of_year < year_len) {
            if (days_before <= (size_t) day_of_year) {
                return c_ex_profile_date_from_year_day(year, (uint32_t) (day_of_year - (uint32_t) days_before), out);
            }
        }
    }

    // Long horizon: ordinal math + from_ordinal.
    // Guard against size_t -> uint32_t truncation.
    if (days_before > (size_t) (ordinal - 1u)) return -1;

    ordinal -= (uint32_t) days_before;
    return c_ex_profile_date_from_ordinal(ordinal, out);
}

static inline bool c_ex_profile_is_weekend(const session_date_t* date) {
    uint32_t ordinal = c_ex_profile_date_to_ordinal(date);
    if (ordinal == 0u) return false;
    uint8_t wd = (ordinal - 1u) % 7u;
    return wd == 5u || wd == 6u;
}

static inline session_date_range_t* c_ex_profile_date_range(const session_date_t* start_date, const session_date_t* end_date) {
    if (!start_date || !end_date) return NULL;

    uint32_t start_ordinal = c_ex_profile_date_to_ordinal(start_date);
    uint32_t end_ordinal   = c_ex_profile_date_to_ordinal(end_date);
    if (start_ordinal == 0u || end_ordinal == 0u || end_ordinal < start_ordinal) return NULL;
    size_t                n_days = (size_t) (end_ordinal - start_ordinal + 1u);
    session_date_range_t* drange = (session_date_range_t*) calloc(1, sizeof(session_date_range_t) + n_days * sizeof(session_date_t));
    if (!drange) return NULL;
    drange->start  = *start_date;
    drange->end    = *end_date;
    drange->n_days = n_days;

    // Fast fill: write dates[0], then repeated next_day into the array.
    drange->dates[0] = *start_date;
    for (size_t i = 1; i < n_days; ++i) {
        if (c_ex_profile_next_day(&drange->dates[i - 1u], &drange->dates[i]) != 0) {
            free(drange);
            return NULL;
        }
    }
    return drange;
}

// ========== Public APIs (exchange_profile) ==========

static inline void c_ex_profile_activate(const exchange_profile* profile) {
    if (EX_PROFILE == profile) return;

    if (EX_PROFILE && EX_PROFILE->on_deactivate) EX_PROFILE->on_deactivate(EX_PROFILE);

    if (EX_TRADE_CALENDAR_CACHE) {
        free((void*) EX_TRADE_CALENDAR_CACHE);
        EX_TRADE_CALENDAR_CACHE = NULL;
    }

    for (ex_profile_activation_listener* listener = EX_PROFILE_ACTIVATION_LISTENERS; listener; listener = listener->next) {
        if (listener->callback) {
            listener->callback(EX_PROFILE, profile, listener->user_data);
        }
    }

    if (profile->on_activate) profile->on_activate(profile);

    EX_PROFILE = profile;
}

static inline uintptr_t c_ex_profile_register_activation_listener(ex_profile_activation_callback callback, void* user_data) {
    if (!callback) return -1;

    ex_profile_activation_listener* listener = (ex_profile_activation_listener*) calloc(1, sizeof(ex_profile_activation_listener));
    if (!listener) return -1;

    listener->listener_id = (uintptr_t) listener;  // Use the pointer value as a unique ID for deregistration.
    listener->callback    = callback;
    listener->user_data   = user_data;

    if (!EX_PROFILE_ACTIVATION_LISTENERS) {
        EX_PROFILE_ACTIVATION_LISTENERS = listener;
    }
    else {
        ex_profile_activation_listener* current = EX_PROFILE_ACTIVATION_LISTENERS;
        while (current->next) {
            current = current->next;
        }
        current->next = listener;
    }
    EX_PROFILE_ACTIVATION_LISTENERS = listener;

    return listener->listener_id;
}

static inline int c_ex_profile_deregister_activation_listener(uintptr_t listener_id) {
    if (!EX_PROFILE_ACTIVATION_LISTENERS) return -1;

    ex_profile_activation_listener* current = EX_PROFILE_ACTIVATION_LISTENERS;
    ex_profile_activation_listener* prev    = NULL;

    while (current) {
        if (current->listener_id == listener_id) {
            if (prev) {
                prev->next = current->next;
            }
            else {
                EX_PROFILE_ACTIVATION_LISTENERS = current->next;
            }
            free(current);
            return 0;
        }
        prev    = current;
        current = current->next;
    }
    return -1;  // Listener ID not found
}

// ========== Public APIs (session_time_t) ==========

static inline session_time_t* c_ex_profile_session_time_new(uint8_t hour, uint8_t minute, uint8_t second, uint32_t nanosecond) {
    session_time_t* out = (session_time_t*) calloc(1, sizeof(session_time_t));
    if (!out) return NULL;

    out->hour       = hour;
    out->minute     = minute;
    out->second     = second;
    out->nanosecond = nanosecond;

    double ts = c_ex_profile_time_to_ts(hour, minute, second, nanosecond);

    // No active exchange profile, return a default session time representation
    if (!EX_PROFILE) {
        out->elapsed_seconds = ts;
        out->phase           = SESSION_PHASE_UNKNOWN;
        return out;
    }

    // Calculate elapsed seconds since continuous session start
    out->elapsed_seconds = c_ex_profile_ts_to_elapsed(ts);
    out->phase           = (uint8_t) (EX_PROFILE->resolve_session_phase(ts));
    return out;
}

static inline int c_ex_profile_session_time_from_ts(double ts, session_time_t* out) {
    if (!out) return -1;

    uint8_t  hour       = (uint8_t) (ts / SECONDS_PER_HOUR);
    uint8_t  minute     = (uint8_t) ((ts - hour * SECONDS_PER_HOUR) / SECONDS_PER_MINUTE);
    uint8_t  second     = (uint8_t) (ts - hour * SECONDS_PER_HOUR - minute * SECONDS_PER_MINUTE);
    uint32_t nanosecond = (uint32_t) ((ts - (uint64_t) ts) * NANOS_PER_SECOND);

    out->hour            = hour;
    out->minute          = minute;
    out->second          = second;
    out->nanosecond      = nanosecond;
    out->elapsed_seconds = c_ex_profile_ts_to_elapsed(ts);
    out->phase           = (uint8_t) (EX_PROFILE ? EX_PROFILE->resolve_session_phase(ts) : SESSION_PHASE_UNKNOWN);
    return 0;
}

static inline int c_ex_profile_session_time_from_unix(double unix_ts, session_time_t* out) {
    if (!out) return -1;
    double ts = c_ex_profile_unix_to_ts(unix_ts);
    return c_ex_profile_session_time_from_ts(ts, out);
}

static inline session_time_range_t* c_ex_profile_session_trange_between_time(const session_time_t* start_time, const session_time_t* end_time) {
    session_time_range_t* trange = (session_time_range_t*) calloc(1, sizeof(session_time_range_t));
    if (!trange) return NULL;
    trange->start           = *start_time;
    trange->end             = *end_time;
    trange->elapsed_seconds = end_time->elapsed_seconds - start_time->elapsed_seconds;
    return trange;
}

static inline session_time_range_t* c_ex_profile_session_trange_between_unix(double start_unix_ts, double end_unix_ts) {
    session_time_range_t* trange = (session_time_range_t*) calloc(1, sizeof(session_time_range_t));
    if (!trange) return NULL;

    c_ex_profile_session_time_from_unix(start_unix_ts, &trange->start);
    c_ex_profile_session_time_from_unix(end_unix_ts, &trange->end);
    trange->elapsed_seconds = trange->end.elapsed_seconds - trange->start.elapsed_seconds;
    return trange;
}

// ========== Public APIs (session_date_t) ==========

/**
 * @brief Populate an existing session_date_t buffer with the given year/month/day.
 *
 * Mimics c_ex_profile_session_date_new() field-setting behavior, including session type
 * resolution, without allocating a new buffer. The caller owns the memory (stack or embedded).
 *
 * @param date  Existing buffer to populate.
 * @param year  Calendar year (0-9999).
 * @param month Calendar month (1-12).
 * @param day   Calendar day (1-31).
 * @return 0 on success, -1 if date is NULL.
 */
static inline int c_ex_profile_session_date_init(session_date_t* date, uint16_t year, uint8_t month, uint8_t day) {
    if (!date) return -1;
    date->year  = year;
    date->month = month;
    date->day   = day;
    date->stype = EX_PROFILE ? EX_PROFILE->resolve_session_type(year, month, day) : SESSION_TYPE_NORMINAL;
    return 0;
}

static inline session_date_t* c_ex_profile_session_date_new(uint16_t year, uint8_t month, uint8_t day) {
    session_date_t* d = (session_date_t*) calloc(1, sizeof(session_date_t));
    if (!d) return NULL;
    c_ex_profile_session_date_init(d, year, month, day);
    return d;
}

static inline int c_ex_profile_session_date_from_unix_sys(double unix_ts, session_date_t* out) {
    if (!out) return -1;
    if (!isfinite(unix_ts)) return -1;

    // If an exchange profile is active, interpret the date in that profile's local time
    // using its precomputed UTC offset. Otherwise, fall back to machine-local time.
    struct tm tm_local;
    if (EX_PROFILE) {
        const double adjusted = unix_ts + EX_PROFILE->tz_offset_seconds;
        const time_t sec      = (time_t) adjusted;
        if (!gmtime_r(&sec, &tm_local)) return -1;
    }
    else {
        const time_t sec = (time_t) unix_ts;
        if (!localtime_r(&sec, &tm_local)) return -1;
    }

    out->year  = (uint16_t) (tm_local.tm_year + 1900);
    out->month = (uint8_t) (tm_local.tm_mon + 1);
    out->day   = (uint8_t) tm_local.tm_mday;
    out->stype = EX_PROFILE ? EX_PROFILE->resolve_session_type(out->year, out->month, out->day) : SESSION_TYPE_NORMINAL;
    return 0;
}

static inline int c_ex_profile_session_date_from_unix(double unix_ts, session_date_t* out) {
    if (!out) return -1;
    if (!isfinite(unix_ts)) return -1;

    uint32_t ordinal = c_ex_profile_unix_to_ordinal(unix_ts, EX_PROFILE ? EX_PROFILE->tz_offset_seconds : 0.0);
    if (ordinal < 1 || ordinal > EX_PROFILE_MAX_ORDINAL) return -1;
    if (c_ex_profile_date_from_ordinal((uint32_t) ordinal, out) != 0) return -1;
    out->stype = EX_PROFILE ? EX_PROFILE->resolve_session_type(out->year, out->month, out->day) : SESSION_TYPE_NORMINAL;
    return 0;
}

static inline double c_ex_profile_session_date_to_unix(const session_date_t* date) {
    if (!date) return NAN;
    if (!c_ex_profile_date_is_valid(date)) return NAN;

    uint32_t ordinal = c_ex_profile_date_to_ordinal(date);
    if (ordinal == 0u) return NAN;

    // Convert ordinal to Unix timestamp at UTC midnight, then apply profile's UTC offset.
    double unix_ts = ((double) (ordinal - UNIX_EPOCH_ORDINAL)) * (double) SECONDS_PER_DAY;
    if (EX_PROFILE) unix_ts -= EX_PROFILE->tz_offset_seconds;
    return unix_ts;
}

static inline size_t c_ex_profile_session_date_index(const session_date_t* date, const session_date_range_t* drange) {
    if (!date) return (size_t) -1;
    if (!drange) return (size_t) -1;
    if (drange->n_days == 0u) return (size_t) -1;
    if (c_ex_profile_date_compare(date, &drange->start) == -1) return 0;                // Start date
    if (c_ex_profile_date_compare(date, &drange->end) == 1) return drange->n_days - 1;  // End date

    // Return the largest index i such that drange->dates[i] <= date.
    // Use a half-open binary search to avoid size_t underflow.
    size_t lo = 0;
    size_t hi = drange->n_days;  // exclusive
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        int    cmp = c_ex_profile_date_compare(&drange->dates[mid], date);
        if (cmp <= 0) lo = mid + 1u;
        else hi = mid;
    }
    // lo is the first index where drange->dates[lo] > date, so answer is lo-1.
    return lo - 1u;
}

static inline size_t c_ex_profile_session_ymd_index(uint16_t year, uint8_t month, uint8_t day, const session_date_t* date_array, size_t n_days) {
    if (!date_array || n_days == 0u) return (size_t) -1;

    session_date_t target = {.year = year, .month = month, .day = day, .stype = SESSION_TYPE_NORMINAL};
    if (!c_ex_profile_date_is_valid(&target)) return (size_t) -1;

    // Clamp to endpoints, matching c_ex_profile_session_date_index() behavior.
    if (c_ex_profile_date_compare(&target, date_array) == -1) return 0u;
    if (c_ex_profile_date_compare(&target, date_array + (n_days - 1u)) == 1) return n_days - 1u;

    // Return the largest index i such that date_array[i] <= target.
    // Use a half-open binary search to avoid size_t underflow.
    size_t lo = 0u;
    size_t hi = n_days;  // exclusive
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        int    cmp = c_ex_profile_date_compare(date_array + mid, &target);
        if (cmp <= 0) lo = mid + 1u;
        else hi = mid;
    }
    return lo - 1u;
}

static inline session_date_range_t* c_ex_profile_session_drange_between(const session_date_t* start_date, const session_date_t* end_date) {
    if (!start_date || !end_date) return NULL;
    // Cache contains trading days only. If no cache, fall back to natural calendar day range.
    if (!EX_TRADE_CALENDAR_CACHE) return c_ex_profile_date_range(start_date, end_date);
    if (EX_TRADE_CALENDAR_CACHE->n_days == 0u) return NULL;

    // Normalize order.
    if (c_ex_profile_date_compare(start_date, end_date) == 1) {
        const session_date_t* tmp = start_date;
        start_date                = end_date;
        end_date                  = tmp;
    }

    size_t start_idx = c_ex_profile_session_date_index(start_date, EX_TRADE_CALENDAR_CACHE);
    size_t end_idx   = c_ex_profile_session_date_index(end_date, EX_TRADE_CALENDAR_CACHE);
    if (start_idx == (size_t) -1 || end_idx == (size_t) -1) return NULL;

    // Convert floor-index into a [first >= start_date] index.
    if (c_ex_profile_date_compare(EX_TRADE_CALENDAR_CACHE->dates + start_idx, start_date) == -1) {
        if (start_idx + 1u >= EX_TRADE_CALENDAR_CACHE->n_days) return NULL;
        start_idx += 1u;
    }

    // c_ex_profile_session_date_index() is a floor/left indexer, but it clamps "date < start" to 0.
    // Reject the clamp-at-0 case where even dates[0] is after end_date (no cached date <= end_date).
    if (end_idx == 0u && c_ex_profile_date_compare(EX_TRADE_CALENDAR_CACHE->dates, end_date) == 1) return NULL;

    if (start_idx > end_idx) return NULL;

    size_t                n_days = (size_t) (end_idx - start_idx + 1u);
    session_date_range_t* drange = (session_date_range_t*) calloc(1, sizeof(session_date_range_t) + n_days * sizeof(session_date_t));
    if (!drange) return NULL;

    drange->start  = EX_TRADE_CALENDAR_CACHE->dates[start_idx];
    drange->end    = EX_TRADE_CALENDAR_CACHE->dates[end_idx];
    drange->n_days = n_days;

    for (size_t i = 0u; i < n_days; ++i) {
        drange->dates[i] = EX_TRADE_CALENDAR_CACHE->dates[start_idx + i];
    }

    return drange;
}

static inline int c_ex_profile_session_trading_days_before(const session_date_t* market_date, size_t days, session_date_t* out) {
    if (!market_date || !out || days == 0) return -1;

    if (!EX_TRADE_CALENDAR_CACHE) return c_ex_profile_days_before(market_date, days, out);
    if (EX_TRADE_CALENDAR_CACHE->n_days == 0u) return -1;

    size_t idx = c_ex_profile_session_date_index(market_date, EX_TRADE_CALENDAR_CACHE);
    if (idx == (size_t) -1) return -1;

    // If market_date is not a trading day, idx is the floor trading date (dates[idx] < market_date).
    // In that case, treat dates[idx] as "1 trading day before market_date".
    int cmp = c_ex_profile_date_compare(EX_TRADE_CALENDAR_CACHE->dates + idx, market_date);
    if (cmp == -1) days--;
    if (cmp == 1) return -1;  // market_date is before the first trading day in the cache

    size_t target = (idx > days) ? (idx - days) : 0u;
    *out          = EX_TRADE_CALENDAR_CACHE->dates[target];
    return 0;
}

static inline int c_ex_profile_session_trading_days_after(const session_date_t* market_date, size_t days, session_date_t* out) {
    if (!market_date || !out || days == 0) return -1;

    if (!EX_TRADE_CALENDAR_CACHE) return c_ex_profile_days_after(market_date, days, out);
    if (EX_TRADE_CALENDAR_CACHE->n_days == 0u) return -1;

    size_t idx = c_ex_profile_session_date_index(market_date, EX_TRADE_CALENDAR_CACHE);
    if (idx == (size_t) -1) return -1;
    int cmp = c_ex_profile_date_compare(EX_TRADE_CALENDAR_CACHE->dates + idx, market_date);
    if (cmp == 1) {
        size_t max_idx = EX_TRADE_CALENDAR_CACHE->n_days - 1u;
        size_t offset  = days - 1u;
        size_t target  = (offset > max_idx) ? max_idx : offset;
        *out           = EX_TRADE_CALENDAR_CACHE->dates[target];
        return 0;
    }
    else {
        size_t max_idx = EX_TRADE_CALENDAR_CACHE->n_days - 1u;
        size_t target  = (days > (max_idx - idx)) ? max_idx : (idx + days);
        *out           = EX_TRADE_CALENDAR_CACHE->dates[target];
        return 0;
    }
}

static inline int c_ex_profile_nearest_trading_date(const session_date_t* market_date, bool previous, session_date_t* out) {
    if (!market_date || !out) return -1;

    if (!EX_TRADE_CALENDAR_CACHE) {
        *out       = *market_date;
        out->stype = EX_PROFILE ? EX_PROFILE->resolve_session_type(out->year, out->month, out->day) : SESSION_TYPE_NORMINAL;
        return c_ex_profile_date_is_valid(out) ? 0 : -1;
    }
    if (EX_TRADE_CALENDAR_CACHE->n_days == 0u) return -1;

    size_t idx = c_ex_profile_session_date_index(market_date, EX_TRADE_CALENDAR_CACHE);
    if (idx == (size_t) -1) return -1;
    int cmp = c_ex_profile_date_compare(EX_TRADE_CALENDAR_CACHE->dates + idx, market_date);

    if (cmp == 0) {
        *out = EX_TRADE_CALENDAR_CACHE->dates[idx];
        return 0;
    }
    else if (cmp == -1) {
        // market_date is after dates[idx], so nearest is either idx or idx + 1
        if (previous) {
            *out = EX_TRADE_CALENDAR_CACHE->dates[idx];
            return 0;
        }
        else if (idx + 1u >= EX_TRADE_CALENDAR_CACHE->n_days) return -1;
        else {
            *out = EX_TRADE_CALENDAR_CACHE->dates[idx + 1u];
            return 0;
        }
    }
    else {
        // market_date is before dates[idx], the only possible case is that idx == 0
        if (previous) return -1;
        else {
            *out = *EX_TRADE_CALENDAR_CACHE->dates;
            return 0;
        }
    }
}

static inline bool c_ex_profile_is_trading_day(const session_date_t* market_date) {
    if (!market_date) return false;

    if (!EX_TRADE_CALENDAR_CACHE) {
        return c_ex_profile_date_is_valid(market_date);
    }
    if (EX_TRADE_CALENDAR_CACHE->n_days == 0u) return false;

    size_t idx = c_ex_profile_session_date_index(market_date, EX_TRADE_CALENDAR_CACHE);
    if (idx == (size_t) -1) return false;
    return c_ex_profile_date_compare(EX_TRADE_CALENDAR_CACHE->dates + idx, market_date) == 0;
}

static inline int c_ex_profile_trading_days_between(const session_date_t* start_date, const session_date_t* end_date, ssize_t* out) {
    if (!start_date || !end_date || !out) return -1;

    if (!EX_TRADE_CALENDAR_CACHE) {
        ssize_t start_ordinal = c_ex_profile_date_to_ordinal(start_date);
        ssize_t end_ordinal   = c_ex_profile_date_to_ordinal(end_date);
        if (start_ordinal == -1 || end_ordinal == -1) return -1;
        *out = end_ordinal - start_ordinal;
        return 0;
    }

    ssize_t start_idx = c_ex_profile_session_date_index(start_date, EX_TRADE_CALENDAR_CACHE);
    ssize_t end_idx   = c_ex_profile_session_date_index(end_date, EX_TRADE_CALENDAR_CACHE);
    if (start_idx == -1 || end_idx == -1) return -1;
    *out = end_idx - start_idx;
    return 0;
}

// ========== Public APIs (session_datetime_t) ==========

static inline int c_ex_profile_session_datetime_from_unix(double unix_ts, session_datetime_t* out) {
    if (!out) return -1;
    if (!isfinite(unix_ts)) return -1;

    double   tz_offset = EX_PROFILE ? EX_PROFILE->tz_offset_seconds : 0.0;
    uint32_t ordinal   = c_ex_profile_unix_to_ordinal(unix_ts, tz_offset);
    double   ts        = fmod(unix_ts + tz_offset, (double) SECONDS_PER_DAY);

    if (ordinal < 1 || ordinal > EX_PROFILE_MAX_ORDINAL) return -1;
    if (c_ex_profile_date_from_ordinal(ordinal, &out->date) != 0) return -1;
    out->date.stype = EX_PROFILE ? EX_PROFILE->resolve_session_type(out->date.year, out->date.month, out->date.day) : SESSION_TYPE_NORMINAL;
    if (c_ex_profile_session_time_from_ts(ts, &out->time) != 0) return -1;

    out->unix_ts = unix_ts;
    out->ts      = ts;
    out->ordinal = ordinal;
    return 0;
}

static inline int c_ex_profile_session_datetime_update(session_datetime_t* dt, double unix_ts) {
    double   tz_offset = EX_PROFILE ? EX_PROFILE->tz_offset_seconds : 0.0;
    uint32_t ordinal   = c_ex_profile_unix_to_ordinal(unix_ts, tz_offset);
    double   ts        = fmod(unix_ts + tz_offset, (double) SECONDS_PER_DAY);

    if (ordinal != dt->ordinal) {
        if (ordinal < 1 || ordinal > EX_PROFILE_MAX_ORDINAL) return -1;
        dt->date.stype = EX_PROFILE ? EX_PROFILE->resolve_session_type(dt->date.year, dt->date.month, dt->date.day) : SESSION_TYPE_NORMINAL;
        if (c_ex_profile_date_from_ordinal(ordinal, &dt->date) != 0) return -1;
        dt->ordinal = ordinal;
    }

    if (c_ex_profile_session_time_from_ts(ts, &dt->time) != 0) return -1;
    dt->unix_ts = unix_ts;
    dt->ts      = ts;
    return 0;
}

#endif /* C_EX_PROFILE_BASE_H */