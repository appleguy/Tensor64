#ifndef T64_V8X_TRACE_H
#define T64_V8X_TRACE_H
#include "packed_trace.h"
#include "v8_executor.h"

/* One synchronous execution at a time. Caller owns the Count source and
 * tpe_begin/finish/export lifetime. No allocation, publication or I/O here. */
typedef uint64_t (*v8xt_count_fn)(void *);
struct v8xt {
    struct tpe_trace *trace;
    v8xt_count_fn count;
    void *clock_ctx;

    /* Borrowed only during v8xt_execute. */
    const struct v8x_callbacks *inner;
    void *inner_ctx;
    const struct v8x_grant *grant;
    struct tpe_key key;
    uint32_t route;
    bool active;
};

void v8xt_init(struct v8xt *, struct tpe_trace *, v8xt_count_fn, void *clock_ctx);

/* Drop-in execution after v8x_bind_live. NULL wrapper/trace/clock or sealed
 * capture passes straight through. The executor alone decides rc and order. */
enum v8x_result v8xt_execute(struct v8xt *, const struct v8x_plan *,
    const struct v8x_live *, const struct v8x_grant *,
    const struct v8x_callbacks *, void *original_context);

/* Optional interior hooks for already observed boundaries during callbacks.
 * Bracket only exclusive blocking, never the entire read/project by default.
 * Use the same cause and detail on both edges. No additional device reads. */
void v8xt_wait(struct v8xt *, bool begin, enum tpe_cause, uint32_t detail);
void v8xt_observe(struct v8xt *, enum tpe_event, enum tpe_rail,
                  enum tpe_cause, uint32_t detail);
enum tpe_cause v8xt_cause(enum v8x_result);
#endif
/* packed-emitter · Codex GPT-6 · 01a2bfff-2bdd-7d91-a448-e3a175253fd0 · trial-r79 */
