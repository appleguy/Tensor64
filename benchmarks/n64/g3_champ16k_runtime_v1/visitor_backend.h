#ifndef T64_VISITOR_BACKEND_H
#define T64_VISITOR_BACKEND_H
#include "visitor_template.h"
#include "t75_sampler.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { VISITOR_PIECE_MAX = 128 };
/* Driver step must consume history[pos], use history[0..pos] for Engram,
 * advance KV exactly once, and return the rank-128 Q6 logits when requested.
 * reset/step/cancel own PI/SD scheduling and must quiesce before returning,
 * so the caller can safely draw or use USB between UI ticks.
 * This adapter does not itself bind a physical decoder or display. */
typedef struct {
    bool (*reset)(void *);
    bool (*step)(void *, const unsigned *history, unsigned pos,
                 bool logits, const int32_t **q6);
    void (*cancel)(void *);
    size_t (*token_bytes)(unsigned, const uint8_t **);
    void *opaque;
} visitor_driver;
typedef struct {
    visitor_driver driver;
    visitor_controls controls;
    t64_t75 sampler;
    unsigned history[VISITOR_CONTEXT], prompt_count, prefilled, count, limit, emitted;
    bool active, eos;
} visitor_backend;
bool visitor_backend_begin(visitor_backend *, const visitor_driver *,
                           const visitor_controls *, visitor_encode_text,
                           const uint8_t *system, size_t system_n,
                           const uint8_t *user, size_t user_n, unsigned cap);
/* Returns -1 error, 0 prefill pending, 1 committed token, 2 EOS, 3 context/cap.
 * EOS is sticky until cancel; repeated calls do not advance the driver. */
int visitor_backend_next(visitor_backend *, unsigned *id, char piece[VISITOR_PIECE_MAX]);
void visitor_backend_cancel(visitor_backend *);
#endif
