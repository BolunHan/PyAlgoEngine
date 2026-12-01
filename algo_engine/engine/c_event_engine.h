#ifndef C_EVENT_ENGINE_H
#define C_EVENT_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <algo_engine/base/c_market_data/c_market_data.h>
#include <cbase/allocator_protocol/c_allocator_protocol.h>
#include <cbase/bytemap/c_bytemap.h>
#include <event_engine/capi/c_topic.h>

// ========== Constants ==========

/* 0: character switch over the names this set generates (O(1)).
   1: full comparison against every known dtype name. */
#ifndef TOPIC_SET_MODE_VIGILANT
#define TOPIC_SET_MODE_VIGILANT 0
#endif

/* Topic literals: the single source of every key the set composes. */
#ifndef TOPIC_SET_ON_ORDER
#define TOPIC_SET_ON_ORDER "on_order"
#endif

#ifndef TOPIC_SET_ON_REPORT
#define TOPIC_SET_ON_REPORT "on_report"
#endif

#ifndef TOPIC_SET_EOD
#define TOPIC_SET_EOD "eod"
#endif

#ifndef TOPIC_SET_EOD_DONE
#define TOPIC_SET_EOD_DONE "eod_done"
#endif

#ifndef TOPIC_SET_BOD
#define TOPIC_SET_BOD "bod"
#endif

#ifndef TOPIC_SET_BOD_DONE
#define TOPIC_SET_BOD_DONE "bod_done"
#endif

#ifndef TOPIC_SET_LAUNCH_ORDER_PATTERN
#define TOPIC_SET_LAUNCH_ORDER_PATTERN "launch_order.{ticker}"
#endif

#ifndef TOPIC_SET_CANCEL_ORDER_PATTERN
#define TOPIC_SET_CANCEL_ORDER_PATTERN "cancel_order.{ticker}"
#endif

#ifndef TOPIC_SET_REALTIME
#define TOPIC_SET_REALTIME "realtime"
#endif

#ifndef TOPIC_SET_REALTIME_PATTERN
#define TOPIC_SET_REALTIME_PATTERN TOPIC_SET_REALTIME ".{ticker}.{dtype}"
#endif

#ifndef TOPIC_SET_REALTIME_PREFIX
#define TOPIC_SET_REALTIME_PREFIX TOPIC_SET_REALTIME "."
#endif

// ========== Enums ==========

// clang-format off

/** @enum evt_topic_variant
 *  @brief Retained for the C-only topic set; no key carries a variant yet. */
typedef enum evt_topic_variant {
    EVT_TOPIC_VARIANT_C     = 0,        // .c  - pure C handler (no GIL).
    EVT_TOPIC_VARIANT_PY    = 1,        // .py - Python callback (requires the GIL).
    EVT_TOPIC_VARIANT_COUNT = 2,        // Number of variants and array size.
    EVT_TOPIC_VARIANT_MASK  = 0b1111,   // 4-bit field reserved for future variants.
} evt_topic_variant;

/** @enum topic_set_ret_code
 *  @brief 0 is success, negatives are errors. */
typedef enum topic_set_ret_code {
    TOPIC_SET_OK                =  0,
    TOPIC_SET_ERR_INVALID_INPUT = -1,
    TOPIC_SET_ERR_INVALID_TOPIC = -2,
    TOPIC_SET_ERR_UNKNOWN_DTYPE = -3,
    TOPIC_SET_ERR_OOM           = -4,
} topic_set_ret_code;

// clang-format on

// ========== Structs ==========

/**
 * @struct evt_topic_set
 * @brief The nine legacy-composed built-ins plus the dynamic registries.
 *
 * Keys carry no dispatch suffix. Every topic is allocator-backed; when
 * owns_topics is true the set owns them and dealloc frees them, and the named
 * fields alias the registry pointers. A merged set (owns_topics = false) shares the
 * topics of its sources, never frees them, and its sources must outlive it.
 *
 * rt_tick, rt_trade (DTYPE_TRANSACTION), rt_order, evt_launch and evt_cancel
 * map a bare ticker to a topic for the hot dtypes and the DMA topics; other
 * dtypes resolve through the registry.
 */
typedef struct evt_topic_set {
    evt_topic* on_order;   // TOPIC_SET_ON_ORDER
    evt_topic* on_report;  // TOPIC_SET_ON_REPORT
    evt_topic* eod;        // TOPIC_SET_EOD
    evt_topic* eod_done;   // TOPIC_SET_EOD_DONE
    evt_topic* bod;        // TOPIC_SET_BOD
    evt_topic* bod_done;   // TOPIC_SET_BOD_DONE

    evt_topic* launch_order;  // TOPIC_SET_LAUNCH_ORDER_PATTERN
    evt_topic* cancel_order;  // TOPIC_SET_CANCEL_ORDER_PATTERN

    evt_topic* realtime;  // TOPIC_SET_REALTIME_PATTERN

    bytemap*   rt_tick;     // OWNED - DTYPE_TICK: ticker -> topic.
    bytemap*   rt_trade;    // OWNED - DTYPE_TRANSACTION: ticker -> topic.
    bytemap*   rt_order;    // OWNED - DTYPE_ORDER: ticker -> topic.
    bytemap*   evt_launch;  // OWNED - launch_order.<ticker> exact topic.
    bytemap*   evt_cancel;  // OWNED - cancel_order.<ticker> exact topic.

    bytemap*   registry;     // OWNED - full topic key -> evt_topic*.
    bool       owns_topics;  // true: dealloc frees the registered topics.
} evt_topic_set;

// ========== Forward Declarations ==========

static inline const char*    c_topic_set_variant_suffix(evt_topic_variant variant);
static inline md_data_type   c_topic_set_dtype_from_name(const char* name, size_t name_len);

static inline int            c_topic_set_init(evt_topic_set* topic_set, allocator_protocol* allocator);
static inline void           c_topic_set_dealloc(evt_topic_set* topic_set);
static inline evt_topic_set* c_topic_set_new(allocator_protocol* allocator);
static inline void           c_topic_set_free(evt_topic_set* topic_set);
static inline evt_topic_set* c_topic_set_union(const evt_topic_set* left, const evt_topic_set* right, allocator_protocol* allocator);

static inline bool           c_topic_set_contains(const evt_topic_set* topic_set, const char* topic_literal, size_t topic_len);
static inline bool           c_topic_set_contains_topic(const evt_topic_set* topic_set, const evt_topic* topic);
static inline evt_topic*     c_topic_set_get(evt_topic_set* topic_set, const char* topic_literal, size_t topic_len);
static inline evt_topic*     c_topic_set_register(evt_topic_set* topic_set, evt_topic* topic);

static inline evt_topic*     c_md_topic_push(evt_topic_set* topic_set, const md_variant* market_data);
static inline int            c_md_topic_parse(const evt_topic_set* topic_set, const evt_topic* topic, const char** out_ticker, md_data_type* out_dtype);
static inline evt_topic*     c_md_topic_dma_launch(evt_topic_set* topic_set, const md_trade_instruction* order);
static inline evt_topic*     c_md_topic_dma_cancel(evt_topic_set* topic_set, const md_trade_instruction* order);
static inline int            c_md_topic_dma_parse(const evt_topic_set* topic_set, const evt_topic* topic, const char** out_ticker, md_side* out_side);

// ========== Utility Functions ==========

/**
 * @brief Suffix of a topic variant ("c" / "py"), or NULL when invalid.
 */
static inline const char*    c_topic_set_variant_suffix(evt_topic_variant variant) {
    switch (variant) {
        case EVT_TOPIC_VARIANT_C:
            return "c";
        case EVT_TOPIC_VARIANT_PY:
            return "py";
        default:
            return NULL;
    }
}

/**
 * @brief Resolve a dtype name to its md_data_type; DTYPE_UNKNOWN when unknown.
 *
 * The body is chosen at compile time by TOPIC_SET_MODE_VIGILANT, so the hot
 * path pays no branch. Mode 0 reads the distinguishing characters of the nine
 * generated names (B, G, I, O, T+i|r); the two index reads are length-guarded.
 * Mode 1 compares every known name in full.
 */
static inline md_data_type c_topic_set_dtype_from_name(const char* name, size_t name_len) {
    if (!name || name_len == 0) return DTYPE_UNKNOWN;

#if TOPIC_SET_MODE_VIGILANT
    static const md_data_type dtypes[] = {
        DTYPE_MARKET_DATA,
        DTYPE_INTERNAL,
        DTYPE_TRANSACTION,
        DTYPE_ORDER,
        DTYPE_TICK_LITE,
        DTYPE_TICK,
        DTYPE_BAR,
        DTYPE_REPORT,
        DTYPE_INSTRUCTION,
    };

    for (size_t i = 0; i < sizeof(dtypes) / sizeof(dtypes[0]); i++) {
        const char* candidate = c_md_dtype_name(dtypes[i]);
        if (!candidate) continue;

        if (strlen(candidate) == name_len && memcmp(candidate, name, name_len) == 0) return dtypes[i];
    }

    return DTYPE_UNKNOWN;
#else
    switch (name[0]) {
        case 'B':
            return DTYPE_BAR;

        case 'G':
            return DTYPE_MARKET_DATA;

        case 'I':
            return DTYPE_INTERNAL;

        case 'O':
            return DTYPE_ORDER;

        case 'T':
            if (name_len < 2) return DTYPE_UNKNOWN;

            switch (name[1]) {
                case 'i':
                    // "TickData" (8) vs "TickDataLite" (12); index 8 is the
                    // terminator of the shorter name, never 'L'.
                    if (name_len < 8) return DTYPE_UNKNOWN;
                    return name[8] == 'L' ? DTYPE_TICK_LITE : DTYPE_TICK;

                case 'r':
                    // Index 5: 'R' TradeReport, 'I' TradeInstruction, else
                    // TransactionData.
                    if (name_len < 6) return DTYPE_UNKNOWN;
                    return name[5] == 'R'   ? DTYPE_REPORT
                           : name[5] == 'I' ? DTYPE_INSTRUCTION
                                            : DTYPE_TRANSACTION;
            }
            return DTYPE_UNKNOWN;
    }

    return DTYPE_UNKNOWN;
#endif
}

// ========== Lifecycle ==========

/**
 * @brief Initialize a caller-allocated set: registries plus the nine built-ins.
 */
static inline int c_topic_set_init(evt_topic_set* topic_set, allocator_protocol* allocator) {
    if (!topic_set) return TOPIC_SET_ERR_INVALID_INPUT;

    memset(topic_set, 0, sizeof(evt_topic_set));

    topic_set->owns_topics = true;
    topic_set->registry    = c_bytemap_new(0, sizeof(void*), allocator);
    if (!topic_set->registry) return TOPIC_SET_ERR_OOM;

    topic_set->rt_tick    = c_bytemap_new(0, sizeof(void*), allocator);
    topic_set->rt_trade   = c_bytemap_new(0, sizeof(void*), allocator);
    topic_set->rt_order   = c_bytemap_new(0, sizeof(void*), allocator);
    topic_set->evt_launch = c_bytemap_new(0, sizeof(void*), allocator);
    topic_set->evt_cancel = c_bytemap_new(0, sizeof(void*), allocator);

    if (!topic_set->rt_tick || !topic_set->rt_trade || !topic_set->rt_order || !topic_set->evt_launch || !topic_set->evt_cancel) {
        c_topic_set_dealloc(topic_set);
        return TOPIC_SET_ERR_OOM;
    }

    struct builtin_binding {
        const char* key;
        evt_topic** slot;
    };

    struct builtin_binding bindings[] = {
        {TOPIC_SET_ON_ORDER, &topic_set->on_order},
        {TOPIC_SET_ON_REPORT, &topic_set->on_report},
        {TOPIC_SET_EOD, &topic_set->eod},
        {TOPIC_SET_EOD_DONE, &topic_set->eod_done},
        {TOPIC_SET_BOD, &topic_set->bod},
        {TOPIC_SET_BOD_DONE, &topic_set->bod_done},
        {TOPIC_SET_LAUNCH_ORDER_PATTERN, &topic_set->launch_order},
        {TOPIC_SET_CANCEL_ORDER_PATTERN, &topic_set->cancel_order},
        {TOPIC_SET_REALTIME_PATTERN, &topic_set->realtime},
    };

    for (size_t i = 0; i < sizeof(bindings) / sizeof(bindings[0]); i++) {
        evt_topic* canonical = c_topic_new(bindings[i].key, 0, allocator);
        if (!canonical) {
            c_topic_set_dealloc(topic_set);
            return TOPIC_SET_ERR_OOM;
        }

        if (c_bytemap_set_ptr(topic_set->registry, bindings[i].key, 0, (void*) canonical, 0, NULL) != BYTEMAP_OK) {
            c_topic_free(canonical);
            c_topic_set_dealloc(topic_set);
            return TOPIC_SET_ERR_OOM;
        }

        *bindings[i].slot = canonical;
    }

    return TOPIC_SET_OK;
}

/**
 * @brief Free every topic in the registry and every map; does not free the set.
 */
static inline void c_topic_set_dealloc(evt_topic_set* topic_set) {
    if (!topic_set) return;

    if (topic_set->registry) {
        if (topic_set->owns_topics) {
            bytemap_entry* entry = c_bytemap_first(topic_set->registry);
            while (entry) {
                evt_topic* topic = (evt_topic*) c_bytemap_entry_value(entry);
                if (topic) c_topic_free(topic);
                entry = c_bytemap_next(entry);
            }
        }

        c_bytemap_free(topic_set->registry);
        topic_set->registry = NULL;
    }

    if (topic_set->rt_tick) c_bytemap_free(topic_set->rt_tick);
    if (topic_set->rt_trade) c_bytemap_free(topic_set->rt_trade);
    if (topic_set->rt_order) c_bytemap_free(topic_set->rt_order);
    if (topic_set->evt_launch) c_bytemap_free(topic_set->evt_launch);
    if (topic_set->evt_cancel) c_bytemap_free(topic_set->evt_cancel);

    memset(topic_set, 0, sizeof(evt_topic_set));
}

/**
 * @brief Allocate and initialize a topic set; NULL on failure.
 */
static inline evt_topic_set* c_topic_set_new(allocator_protocol* allocator) {
    evt_topic_set* topic_set = (evt_topic_set*) c_ap_alloc(sizeof(evt_topic_set), allocator);
    if (!topic_set) return NULL;

    if (c_topic_set_init(topic_set, allocator) != TOPIC_SET_OK) {
        c_ap_free(topic_set);
        return NULL;
    }
    return topic_set;
}

/**
 * @brief Destroy a set created by c_topic_set_new or c_topic_set_union.
 */
static inline void c_topic_set_free(evt_topic_set* topic_set) {
    if (!topic_set) return;
    c_topic_set_dealloc(topic_set);
    c_ap_free(topic_set);
}

/**
 * @brief Merge two sets into a new set that owns none of the topics.
 *
 * The result holds the topics of both inputs; its dealloc frees only its own
 * maps, so the inputs must outlive it. Duplicate literals resolve to the left
 * set's topic. This is the '|' operator's C side.
 */
static inline evt_topic_set* c_topic_set_union(const evt_topic_set* left, const evt_topic_set* right, allocator_protocol* allocator) {
    if (!left || !right) return NULL;

    evt_topic_set* merged = (evt_topic_set*) c_ap_alloc(sizeof(evt_topic_set), allocator);
    if (!merged) return NULL;

    memset(merged, 0, sizeof(evt_topic_set));

    merged->registry   = c_bytemap_new(0, sizeof(void*), allocator);
    merged->rt_tick    = c_bytemap_new(0, sizeof(void*), allocator);
    merged->rt_trade   = c_bytemap_new(0, sizeof(void*), allocator);
    merged->rt_order   = c_bytemap_new(0, sizeof(void*), allocator);
    merged->evt_launch = c_bytemap_new(0, sizeof(void*), allocator);
    merged->evt_cancel = c_bytemap_new(0, sizeof(void*), allocator);

    if (!merged->registry || !merged->rt_tick || !merged->rt_trade || !merged->rt_order || !merged->evt_launch || !merged->evt_cancel) {
        c_topic_set_free(merged);
        return NULL;
    }

    merged->on_order     = left->on_order ? left->on_order : right->on_order;
    merged->on_report    = left->on_report ? left->on_report : right->on_report;
    merged->eod          = left->eod ? left->eod : right->eod;
    merged->eod_done     = left->eod_done ? left->eod_done : right->eod_done;
    merged->bod          = left->bod ? left->bod : right->bod;
    merged->bod_done     = left->bod_done ? left->bod_done : right->bod_done;
    merged->launch_order = left->launch_order ? left->launch_order : right->launch_order;
    merged->cancel_order = left->cancel_order ? left->cancel_order : right->cancel_order;
    merged->realtime     = left->realtime ? left->realtime : right->realtime;

    const evt_topic_set* sources[] = {left, right};
    for (size_t i = 0; i < sizeof(sources) / sizeof(sources[0]); i++) {
        if (!sources[i]->registry) continue;

        bytemap_entry* entry = c_bytemap_first(sources[i]->registry);
        while (entry) {
            evt_topic* topic = (evt_topic*) c_bytemap_entry_value(entry);
            if (topic && !c_topic_set_register(merged, topic)) {
                c_topic_set_free(merged);
                return NULL;
            }
            entry = c_bytemap_next(entry);
        }
    }
    return merged;
}

// ========== Public APIs ==========

/**
 * @brief Test whether a topic literal is registered; pure lookup.
 */
static inline bool c_topic_set_contains(const evt_topic_set* topic_set, const char* topic_literal, size_t topic_len) {
    if (!topic_set || !topic_set->registry) return false;
    return c_bytemap_contains(topic_set->registry, topic_literal, topic_len) == BYTEMAP_OK;
}

/**
 * @brief Test whether this exact topic (key and pointer) is registered.
 */
static inline bool c_topic_set_contains_topic(const evt_topic_set* topic_set, const evt_topic* topic) {
    if (!topic_set || !topic_set->registry || !topic || !topic->key || topic->key_len == 0) return false;

    evt_topic* existing = NULL;
    return c_bytemap_get(topic_set->registry, topic->key, topic->key_len, (char*) (&existing), NULL) == BYTEMAP_OK && existing == topic;
}

/**
 * @brief Get the topic registered under this literal, creating and registering
 *        it on first use (get-or-set).
 *
 * In the registry: return it. Not in the registry: create the topic from the
 * literal, register it, return it. A set that owns no topics never creates: it returns
 * NULL for a missing literal. The literal is parsed by c_topic_new, so a dotted
 * ticker is split into several parts; c_md_topic_push builds such topics from
 * parts instead.
 */
static inline evt_topic* c_topic_set_get(evt_topic_set* topic_set, const char* topic_literal, size_t topic_len) {
    if (!topic_set || !topic_set->registry || !topic_literal) return NULL;
    if (topic_len == 0) topic_len = strlen(topic_literal);
    if (topic_len == 0) return NULL;

    evt_topic* topic = NULL;
    if (c_bytemap_get(topic_set->registry, topic_literal, topic_len, (char*) (&topic), NULL) == BYTEMAP_OK) return topic;

    if (!topic_set->owns_topics) return NULL;

    topic = c_topic_new(topic_literal, topic_len, c_ap_protocol_from_ptr(topic_set->registry));
    if (!topic) return NULL;

    return c_topic_set_register(topic_set, topic);
}

/**
 * @brief Get the topic registered under this topic's key, or register it.
 *
 * Single probe (c_bytemap_set_default): the stored topic wins on a hit, the
 * given topic is inserted as the default on a miss. Ownership passes to the
 * set only when the key is new; on a hit the caller keeps `topic`.
 *
 * A realtime topic with three exact parts is also inserted into its dtype's
 * ticker cache, so c_md_topic_push finds it without touching the registry.
 */
static inline evt_topic* c_topic_set_register(evt_topic_set* topic_set, evt_topic* topic) {
    if (!topic_set || !topic_set->registry || !topic || !topic->key || topic->key_len == 0) return NULL;

    char* stored = NULL;
    if (c_bytemap_set_default(topic_set->registry, topic->key, topic->key_len, (const char*) &topic, sizeof(topic), 0, &stored, NULL) != BYTEMAP_OK) {
        return NULL;
    }

    evt_topic* registered = NULL;
    if (stored) memcpy(&registered, stored, sizeof(registered));
    if (!registered) return NULL;

    if (!registered->is_exact) return registered;

    const evt_topic_part_variant* part_0 = registered->parts;
    const evt_topic_part_variant* part_1 = part_0 ? part_0->header.next : NULL;
    const evt_topic_part_variant* part_2 = part_1 ? part_1->header.next : NULL;

    switch (registered->n) {
        case 2: {
            if (part_0->header.ttype != TOPIC_PART_EXACT || part_1->header.ttype != TOPIC_PART_EXACT) return registered;
            if (part_1->exact.part_len == 0) return registered;

            const evt_topic_part_variant* launch_stem = topic_set->launch_order->parts;
            if (part_0->exact.part_len == launch_stem->exact.part_len && memcmp(part_0->exact.part, launch_stem->exact.part, part_0->exact.part_len) == 0) {
                c_bytemap_set_ptr(topic_set->evt_launch, part_1->exact.part, part_1->exact.part_len, (void*) registered, 0, NULL);
                return registered;
            }

            const evt_topic_part_variant* cancel_stem = topic_set->cancel_order->parts;
            if (part_0->exact.part_len == cancel_stem->exact.part_len && memcmp(part_0->exact.part, cancel_stem->exact.part, part_0->exact.part_len) == 0) {
                c_bytemap_set_ptr(topic_set->evt_cancel, part_1->exact.part, part_1->exact.part_len, (void*) registered, 0, NULL);
            }
            return registered;
        }
        case 3: {
            if (part_0->header.ttype != TOPIC_PART_EXACT || part_1->header.ttype != TOPIC_PART_EXACT || part_2->header.ttype != TOPIC_PART_EXACT) return registered;
            if (part_0->exact.part_len != sizeof(TOPIC_SET_REALTIME) - 1 || memcmp(part_0->exact.part, TOPIC_SET_REALTIME, sizeof(TOPIC_SET_REALTIME) - 1) != 0) return registered;
            if (part_1->exact.part_len == 0) return registered;

            bytemap* map = NULL;
            switch (c_topic_set_dtype_from_name(part_2->exact.part, part_2->exact.part_len)) {
                case DTYPE_TICK:
                    map = topic_set->rt_tick;
                    break;
                case DTYPE_TRANSACTION:
                    map = topic_set->rt_trade;
                    break;
                case DTYPE_ORDER:
                    map = topic_set->rt_order;
                    break;
                default:
                    break;
            }

            if (map) c_bytemap_set_ptr(map, part_1->exact.part, part_1->exact.part_len, (void*) registered, 0, NULL);
            return registered;
        }
        default:
            return registered;
    }
}

/**
 * @brief Resolve the publish topic for a market data buffer.
 *
 * Tick, transaction and order resolve through their dedicated ticker cache
 * (one lookup); other dtypes have no cache and are looked up in the registry
 * by the composed literal. The literal is composed on a stack buffer; a key
 * that does not fit gets a malloc'd buffer instead. A miss builds
 * realtime.<ticker>.<dtype> from parts and registers it, which also fills the
 * ticker cache.
 */
static inline evt_topic* c_md_topic_push(evt_topic_set* topic_set, const md_variant* market_data) {
    if (!topic_set || !topic_set->registry || !market_data) return NULL;

    const char* ticker = market_data->meta_info.ticker;
    if (!ticker) return NULL;

    size_t ticker_len = strlen(ticker);
    if (ticker_len == 0) return NULL;

    md_data_type dtype = market_data->meta_info.dtype;
    if (dtype == DTYPE_UNKNOWN) return NULL;

    bytemap* map = NULL;
    switch (dtype) {
        case DTYPE_TICK:
            map = topic_set->rt_tick;
            break;
        case DTYPE_TRANSACTION:
            map = topic_set->rt_trade;
            break;
        case DTYPE_ORDER:
            map = topic_set->rt_order;
            break;
        default:
            // No dedicated map; the registry path handles it.
            break;
    }

    // Hot dtypes: the ticker cache is authoritative (c_topic_set_register
    // keeps it in step), so a miss means the set does not have it.
    if (map) {
        evt_topic* cached = NULL;
        if (c_bytemap_get(map, ticker, ticker_len, (char*) (&cached), NULL) == BYTEMAP_OK) return cached;
    }

    const char* dtype_name = c_md_dtype_name(dtype);
    if (!dtype_name) return NULL;

    // Other dtypes have no cache, so the registry serves as one and the key
    // has to be composed.
    if (!map) {
        const size_t prefix_len = sizeof(TOPIC_SET_REALTIME_PREFIX) - 1;
        size_t       dtype_len  = strlen(dtype_name);
        size_t       key_len    = prefix_len + ticker_len + 1 + dtype_len;

        char         stack_key[256];  // key scratch: stack up to 256 bytes, malloc beyond.
        char*        key      = stack_key;
        char*        heap_key = NULL;

        if (key_len + 1 > sizeof(stack_key)) {
            heap_key = (char*) malloc(key_len + 1);
            if (!heap_key) return NULL;
            key = heap_key;
        }

        size_t pos = 0;
        memcpy(key + pos, TOPIC_SET_REALTIME_PREFIX, prefix_len);
        pos += prefix_len;
        memcpy(key + pos, ticker, ticker_len);
        pos += ticker_len;
        key[pos++] = DEFAULT_TOPIC_SEP;
        memcpy(key + pos, dtype_name, dtype_len);
        pos += dtype_len;
        key[pos] = '\0';

        evt_topic* cached = NULL;
        int        hit    = c_bytemap_get(topic_set->registry, key, key_len, (char*) (&cached), NULL);

        if (heap_key) free(heap_key);
        if (hit == BYTEMAP_OK) return cached;
    }

    allocator_protocol* allocator = c_ap_protocol_from_ptr(topic_set->registry);

    evt_topic*          topic = c_topic_new(NULL, 0, allocator);
    if (!topic) return NULL;

    int ret_code = c_topic_append(topic, TOPIC_SET_REALTIME, 0, TOPIC_PART_EXACT);
    if (ret_code == EVT_RET_OK) ret_code = c_topic_append(topic, ticker, 0, TOPIC_PART_EXACT);
    if (ret_code == EVT_RET_OK) ret_code = c_topic_append(topic, dtype_name, 0, TOPIC_PART_EXACT);
    if (ret_code == EVT_RET_OK) ret_code = c_topic_update_literal(topic);

    if (ret_code != EVT_RET_OK) {
        c_topic_free(topic);
        return NULL;
    }

    return c_topic_set_register(topic_set, topic);
}

/**
 * @brief Parse realtime.<ticker>.<dtype> into (ticker, dtype).
 *
 * out_ticker is a borrowed pointer into the topic's ticker part; it lives as
 * long as the owning set.
 */
static inline int c_md_topic_parse(const evt_topic_set* topic_set, const evt_topic* topic, const char** out_ticker, md_data_type* out_dtype) {
    if (!topic_set || !topic) return TOPIC_SET_ERR_INVALID_INPUT;
    if (!topic->is_exact || topic->n != 3) return TOPIC_SET_ERR_INVALID_TOPIC;

    const evt_topic_part_variant* part_0 = topic->parts;
    const evt_topic_part_variant* part_1 = part_0 ? part_0->header.next : NULL;
    const evt_topic_part_variant* part_2 = part_1 ? part_1->header.next : NULL;

    if (!part_2 || part_2->header.next) return TOPIC_SET_ERR_INVALID_TOPIC;
    if (part_0->header.ttype != TOPIC_PART_EXACT || part_1->header.ttype != TOPIC_PART_EXACT || part_2->header.ttype != TOPIC_PART_EXACT) {
        return TOPIC_SET_ERR_INVALID_TOPIC;
    }

    if (part_0->exact.part_len != sizeof(TOPIC_SET_REALTIME) - 1 || memcmp(part_0->exact.part, TOPIC_SET_REALTIME, sizeof(TOPIC_SET_REALTIME) - 1) != 0) {
        return TOPIC_SET_ERR_INVALID_TOPIC;
    }

    if (part_1->exact.part_len == 0) return TOPIC_SET_ERR_INVALID_TOPIC;

    md_data_type dtype = c_topic_set_dtype_from_name(part_2->exact.part, part_2->exact.part_len);
    if (dtype == DTYPE_UNKNOWN) return TOPIC_SET_ERR_UNKNOWN_DTYPE;

    if (out_ticker) *out_ticker = part_1->exact.part;
    if (out_dtype) *out_dtype = dtype;
    return TOPIC_SET_OK;
}

/**
 * @brief Resolve the outgoing launch topic for an order.
 *
 * Builds launch_order.<ticker> from the set's launch_order pattern and caches
 * it in evt_launch. The pattern is the two-part launch_order.{ticker}; its
 * exact stem is copied and the wildcard is replaced by the order's ticker.
 *
 * @param topic_set The topic set (NULL-safe).
 * @param order The order (NULL-safe; its ticker is read).
 * @return The registered exact topic, or NULL.
 */
static inline evt_topic* c_md_topic_dma_launch(evt_topic_set* topic_set, const md_trade_instruction* order) {
    if (!topic_set || !topic_set->registry || !topic_set->evt_launch || !topic_set->launch_order || !order) return NULL;

    const char* ticker = order->meta_info.ticker;
    if (!ticker) return NULL;

    size_t ticker_len = strlen(ticker);
    if (ticker_len == 0) return NULL;

    evt_topic* cached = NULL;
    if (c_bytemap_get(topic_set->evt_launch, ticker, ticker_len, (char*) (&cached), NULL) == BYTEMAP_OK) return cached;

    const evt_topic_part_variant* stem     = topic_set->launch_order->parts;
    const evt_topic_part_variant* wildcard = stem ? stem->header.next : NULL;
    if (!stem || stem->header.ttype != TOPIC_PART_EXACT || !wildcard || wildcard->header.ttype != TOPIC_PART_ANY || wildcard->header.next) return NULL;

    allocator_protocol* allocator = c_ap_protocol_from_ptr(topic_set->registry);

    evt_topic*          topic = c_topic_new(NULL, 0, allocator);
    if (!topic) return NULL;

    if (c_topic_append(topic, stem->exact.part, stem->exact.part_len, TOPIC_PART_EXACT) != EVT_RET_OK || c_topic_append(topic, ticker, ticker_len, TOPIC_PART_EXACT) != EVT_RET_OK || c_topic_update_literal(topic) != EVT_RET_OK) {
        c_topic_free(topic);
        return NULL;
    }

    evt_topic* registered = c_topic_set_register(topic_set, topic);
    if (!registered) {
        c_topic_free(topic);
        return NULL;
    }
    if (registered != topic) c_topic_free(topic);
    return registered;
}

/**
 * @brief Resolve the outgoing cancel topic for an order.
 *
 * Builds cancel_order.<ticker> from the set's cancel_order pattern and caches
 * it in evt_cancel. The pattern is the two-part cancel_order.{ticker}; its
 * exact stem is copied and the wildcard is replaced by the order's ticker.
 *
 * @param topic_set The topic set (NULL-safe).
 * @param order The order (NULL-safe; its ticker is read).
 * @return The registered exact topic, or NULL.
 */
static inline evt_topic* c_md_topic_dma_cancel(evt_topic_set* topic_set, const md_trade_instruction* order) {
    if (!topic_set || !topic_set->registry || !topic_set->evt_cancel || !topic_set->cancel_order || !order) return NULL;

    const char* ticker = order->meta_info.ticker;
    if (!ticker) return NULL;

    size_t ticker_len = strlen(ticker);
    if (ticker_len == 0) return NULL;

    evt_topic* cached = NULL;
    if (c_bytemap_get(topic_set->evt_cancel, ticker, ticker_len, (char*) (&cached), NULL) == BYTEMAP_OK) return cached;

    const evt_topic_part_variant* stem     = topic_set->cancel_order->parts;
    const evt_topic_part_variant* wildcard = stem ? stem->header.next : NULL;
    if (!stem || stem->header.ttype != TOPIC_PART_EXACT || !wildcard || wildcard->header.ttype != TOPIC_PART_ANY || wildcard->header.next) return NULL;

    allocator_protocol* allocator = c_ap_protocol_from_ptr(topic_set->registry);

    evt_topic*          topic = c_topic_new(NULL, 0, allocator);
    if (!topic) return NULL;

    if (c_topic_append(topic, stem->exact.part, stem->exact.part_len, TOPIC_PART_EXACT) != EVT_RET_OK || c_topic_append(topic, ticker, ticker_len, TOPIC_PART_EXACT) != EVT_RET_OK || c_topic_update_literal(topic) != EVT_RET_OK) {
        c_topic_free(topic);
        return NULL;
    }

    evt_topic* registered = c_topic_set_register(topic_set, topic);
    if (!registered) {
        c_topic_free(topic);
        return NULL;
    }
    if (registered != topic) c_topic_free(topic);
    return registered;
}

/**
 * @brief Parse a launch/cancel topic into (ticker, offset).
 *
 * The offset marks the topic kind: OFFSET_ORDER for launch_order and
 * OFFSET_CANCEL for cancel_order; the order's direction is carried by the
 * payload. out_ticker is a borrowed pointer into the topic; it lives as long
 * as the owning set.
 *
 * @param topic_set The topic set (NULL-safe).
 * @param topic The exact topic (NULL-safe).
 * @param out_ticker Optional: receives the ticker (borrowed).
 * @param out_side Optional: receives OFFSET_ORDER or OFFSET_CANCEL.
 * @return TOPIC_SET_OK, TOPIC_SET_ERR_INVALID_INPUT, or
 *         TOPIC_SET_ERR_INVALID_TOPIC.
 */
static inline int c_md_topic_dma_parse(const evt_topic_set* topic_set, const evt_topic* topic, const char** out_ticker, md_side* out_side) {
    if (!topic_set || !topic) return TOPIC_SET_ERR_INVALID_INPUT;
    if (!topic->is_exact || topic->n != 2) return TOPIC_SET_ERR_INVALID_TOPIC;

    const evt_topic_part_variant* part_0 = topic->parts;
    const evt_topic_part_variant* part_1 = part_0 ? part_0->header.next : NULL;

    if (!part_1 || part_1->header.next) return TOPIC_SET_ERR_INVALID_TOPIC;
    if (part_0->header.ttype != TOPIC_PART_EXACT || part_1->header.ttype != TOPIC_PART_EXACT) return TOPIC_SET_ERR_INVALID_TOPIC;
    if (part_1->exact.part_len == 0) return TOPIC_SET_ERR_INVALID_TOPIC;

    const evt_topic_part_variant* launch_stem = topic_set->launch_order ? topic_set->launch_order->parts : NULL;
    if (launch_stem && launch_stem->header.ttype == TOPIC_PART_EXACT && part_0->exact.part_len == launch_stem->exact.part_len && memcmp(part_0->exact.part, launch_stem->exact.part, part_0->exact.part_len) == 0) {
        if (out_ticker) *out_ticker = part_1->exact.part;
        if (out_side) *out_side = (md_side) OFFSET_ORDER;
        return TOPIC_SET_OK;
    }

    const evt_topic_part_variant* cancel_stem = topic_set->cancel_order ? topic_set->cancel_order->parts : NULL;
    if (cancel_stem && cancel_stem->header.ttype == TOPIC_PART_EXACT && part_0->exact.part_len == cancel_stem->exact.part_len && memcmp(part_0->exact.part, cancel_stem->exact.part, part_0->exact.part_len) == 0) {
        if (out_ticker) *out_ticker = part_1->exact.part;
        if (out_side) *out_side = (md_side) OFFSET_CANCEL;
        return TOPIC_SET_OK;
    }

    return TOPIC_SET_ERR_INVALID_TOPIC;
}

#endif  // C_EVENT_ENGINE_H
