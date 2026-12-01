#ifndef SAMPLER_V0_H
#define SAMPLER_V0_H

#include <stddef.h>
#include <stdint.h>

#define SAMPLER_V0_WINDOW 64u
#define SAMPLER_V0_K 40u
#define SAMPLER_V0_HASH 128u
#define SAMPLER_V0_MAX_VOCAB 16384u
#define SAMPLER_V0_REPETITION 1u
#define SAMPLER_V0_NGRAM 2u
#define SAMPLER_V0_TOPK 4u
#define SAMPLER_V0_ERROR UINT32_MAX

typedef struct {
    uint32_t flags;
    uint32_t seed;                 /* zero maps to 0x6d2b79f5 */
    int32_t penalty_q6;             /* nonnegative additive score penalty */
    uint16_t temperature_q6;        /* 1..65535 score units; 0 means greedy */
    uint8_t window;                 /* 0..64, recent-history scope */
    uint8_t ngram;                  /* 0 disables; otherwise 3 or 4 */
    uint8_t k;                      /* 0 disables; otherwise 1..40 */
    uint8_t reserved[3];
} sampler_v0_config;

typedef struct { int32_t score; uint32_t token; } sampler_v0_candidate;
typedef struct { uint16_t token, flags; } sampler_v0_adjustment;
typedef struct {
    sampler_v0_config config;
    uint32_t rng;
    uint16_t history[SAMPLER_V0_WINDOW]; /* oldest first */
    uint16_t slots[SAMPLER_V0_HASH];     /* history start + 1; zero empty */
    sampler_v0_adjustment adjusted[SAMPLER_V0_WINDOW];
    sampler_v0_candidate heap[SAMPLER_V0_K];
    uint32_t weights[SAMPLER_V0_K];
    uint16_t count;
} sampler_v0;

/* All APIs are integer-only, no allocation and no mutable globals.
 * Input scores remain unmodified. Vocab must be 1..16384.
 * select() does NOT append: observe() prompt and generated tokens explicitly.
 * Use set_score_units() for per-step head-scale conversion. Other config
 * fields are immutable after init; reinit to change n, W, k, flags or seed.
 * No eligible token => ERROR (caller decides EOS/stop; never silently unban).
 * flags=0 exactly matches t64_argmax_q6, including its null/empty sentinel.
 */
int sampler_v0_init(sampler_v0 *s, const sampler_v0_config *config);
int sampler_v0_set_score_units(sampler_v0 *s, int32_t penalty_q6, uint16_t temperature_q6);
int sampler_v0_observe(sampler_v0 *s, uint32_t token);
uint32_t sampler_v0_select(sampler_v0 *s, const int32_t *scores, unsigned vocab);

#endif
