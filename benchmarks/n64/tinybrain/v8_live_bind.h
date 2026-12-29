#ifndef T64_V8_LIVE_BIND_H
#define T64_V8_LIVE_BIND_H
#include "v8_executor.h"

/* Gate rows 0..7, up rows 8..15 in selected issue order. No saved IDs,
 * addresses, grants or route data. One order for every live expert. */
struct v8x_template { uint8_t band[V8X_BANDS]; };

struct v8x_storage {
    struct v8x_batch batches[V8X_EXPERTS];
    struct v8x_op ops[V8X_EXPERTS][V8X_BANDS];
    struct v8x_consumer consumers[V8X_TILE * V8X_RANKS];
};

/* First available IDs by namespace. Start each at 1 in a fresh dictionary.
 * Op IDs start immediately after live->prepared_id. */
struct v8x_first_ids { uint32_t request, packet, lease, consumer; };

enum v8x_result v8x_extract_template(const struct v8x_plan *source,
                                    struct v8x_template *out);

/* Single serial RAM slot only. layer comes from live->routes[0].layer.
 * Caller provides a complete, exclusively owned storage object. Use the
 * same live routes, lookup, context and grant through v8x_execute. The
 * binder calls only lookup. On failure out is empty and storage is scratch.
 * No overlap between input and output objects. */
enum v8x_result v8x_bind_live(struct v8x_plan *out, struct v8x_storage *storage,
    const struct v8x_template *order, const struct v8x_live *live,
    const struct v8x_grant *grant, unsigned ram, struct v8x_first_ids first,
    const struct v8x_callbacks *callbacks, void *context);
#endif
/* packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
