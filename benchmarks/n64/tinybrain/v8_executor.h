#ifndef T64_V8_EXECUTOR_H
#define T64_V8_EXECUTOR_H

#include "v8_async_transport.h"

/* One published tile, one routed layer. Immutable while running. Numeric
 * event IDs are one-based, slots and tile indices are zero-based. */
enum { V8X_TILE = 32, V8X_RANKS = 4, V8X_EXPERTS = 24, V8X_BANDS = 16 };

struct v8x_consumer {
    uint32_t position_id;
    uint8_t tile, rank;
};

struct v8x_op {
    uint32_t op_id, request_id, packet_id, lease_id, first_consumer_id;
    uint32_t predecessor; /* previous release, drain, native down or route */
    uint32_t image_offset, valid_bytes, backing_bytes;
    uint16_t row_start;
    uint8_t role;        /* V8A_GATE or V8A_UP */
    uint8_t cart, ram;   /* selected slots within live grants */
};

/* One drain per batch. Only the final batch of an expert publishes down.
 * Band-major uses a single batch. Position-first uses one per position. */
struct v8x_batch {
    const struct v8x_consumer *consumers;
    const struct v8x_op *ops; /* exactly V8X_BANDS, in chosen issue order */
    uint32_t drain_after, drain_id, down_after, down_id;
    uint8_t expert, count;
};

struct v8x_plan {
    const struct v8x_batch *batches;
    uint32_t route_id, combine_after;
    unsigned layer, positions, count;
};

struct v8x_live {
    const struct v8a_route *routes;
    const uint32_t *position_ids;
    unsigned positions;
    uint32_t prepared_id; /* publish only after routing AND preparation */
};

/* Pass exclusively granted slots. Serial reads require padded RAM and no
 * cart. Staged reads require padded cart and valid RAM. */
struct v8x_grant {
    const struct v8a_ram *ram;
    const struct v8a_cart *cart;
    unsigned rams, carts;
    uint32_t image_bytes;
    bool staged;
};

struct v8x_callbacks {
    bool (*lookup)(void *, unsigned layer, enum v8a_role, unsigned expert,
                   unsigned row, struct v8a_band *);
    /* Acquire and join synchronously. Return only a ready, aligned payload.
     * On any failure the caller retains custody until idle is confirmed. */
    bool (*read)(void *, const struct v8x_batch *, const struct v8x_op *,
                 const void **payload);
    /* consumer_id = op->first_consumer_id + index. Success means final use. */
    bool (*project)(void *, const struct v8x_batch *, const struct v8x_op *,
                    unsigned index, const void *payload);
    bool (*release)(void *, const struct v8x_op *);
    bool (*drain)(void *, const struct v8x_batch *);
    bool (*down)(void *, const struct v8x_batch *);
};

enum v8x_result {
    V8X_OK, V8X_INVALID, V8X_ROUTE, V8X_EDGE, V8X_GRANT, V8X_EXTENT,
    V8X_READ, V8X_PROJECT, V8X_RELEASE, V8X_DRAIN, V8X_DOWN
};

/* No issue until the whole plan passes. Run once per live binding. On
 * error discard partial output, drain retained custody, never auto-retry. */
enum v8x_result v8x_validate(const struct v8x_plan *, const struct v8x_live *,
    const struct v8x_grant *, const struct v8x_callbacks *, void *);
enum v8x_result v8x_execute(const struct v8x_plan *, const struct v8x_live *,
    const struct v8x_grant *, const struct v8x_callbacks *, void *);

#endif
/* packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
