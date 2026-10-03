#ifndef TENSOR64_FALCON_EVAL_H
#define TENSOR64_FALCON_EVAL_H

#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>

#define EVAL_MAX_GEN 64
#define EVAL_HID_DIM 512
#define EVAL_FFN_GROUPS 12
#define EVAL_FFN_GROUP_CHANS 64

typedef struct {
    /* Prompt configuration */
    uint32_t prompt_id;       /* 0..7 */
    uint32_t max_new;         /* e.g. 24 */

    /* FFN Sparsity */
    int ffn_mode;             /* 0: dense, 1: oracle energy, 2: deployable GATE score */
    int ffn_zero_groups;      /* 0, 3 (25%), 5 (41.7%), 6 (50%), 7 (58.3%) */
    uint32_t ffn_group_hist[EVAL_FFN_GROUPS]; /* histogram of active groups */
    uint32_t ffn_total_group_evals;

    /* Vocab Shortlist Sweep */
    int shortlist_eval;       /* 1: evaluate shortlist and compare to full head */
    int shortlist_k;          /* K unpinned slabs: 4, 6, 8, 13, 21, 25 */
    uint32_t shortlist_eval_steps;
    uint32_t shortlist_correct_steps;
    float shortlist_missed_margin_sum;
    float shortlist_max_missed_margin;

    /* Nonlinear Approximations */
    int silu_approx_mode;     /* 0: exact, 1: LUT 256, 2: polynomial cubic */
    int exp_approx_mode;      /* 0: exact, 1: LUT 128, 2: fast poly exp */
    int softplus_approx_mode; /* 0: exact, 1: piecewise linear/quadratic */

    /* Static Layer Removal */
    uint32_t layer_skip_mask; /* bit L=1 means skip layer L entirely */

    /* Step Telemetry */
    uint32_t num_generated;
    uint32_t generated_tokens[EVAL_MAX_GEN];
    float winner_logits[EVAL_MAX_GEN];
    float runnerup_logits[EVAL_MAX_GEN];
    uint32_t runnerup_tokens[EVAL_MAX_GEN];
    float margins[EVAL_MAX_GEN];
    float h_hidden[EVAL_MAX_GEN][EVAL_HID_DIM];
    char output_text[1024];
} sd_eval_ctx_t;

extern sd_eval_ctx_t *s_eval_ctx;

/* Fast approximations for non-linear sweep */
static inline float sd_eval_silu_lut(float x)
{
    if (x <= -8.0f) return 0.0f;
    if (x >= 8.0f) return x;
    /* 256-entry uniform LUT between -8.0 and +8.0 */
    static float lut[256];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 256; ++i) {
            float val = -8.0f + (float)i * (16.0f / 255.0f);
            lut[i] = val / (1.0f + expf(-val));
        }
        init = true;
    }
    float u = (x + 8.0f) * (255.0f / 16.0f);
    int idx = (int)u;
    if (idx >= 255) return lut[255];
    float frac = u - (float)idx;
    return lut[idx] + frac * (lut[idx + 1] - lut[idx]);
}

static inline float sd_eval_silu_poly(float x)
{
    if (x <= -6.0f) return 0.0f;
    if (x >= 6.0f) return x;
    /* Smooth piecewise polynomial approximation to x * sigmoid(x) */
    /* sigma(x) approx: 0.5 + 0.197 x - 0.004 x^3 */
    float sig = 0.5f + x * (0.197f - 0.004f * x * x);
    if (sig < 0.0f) sig = 0.0f;
    if (sig > 1.0f) sig = 1.0f;
    return x * sig;
}

static inline float sd_eval_exp_lut(float x)
{
    /* Attention softmax input is (score - max) <= 0 */
    if (x <= -16.0f) return 0.0f;
    if (x >= 0.0f) return 1.0f;
    /* 128-entry uniform LUT between -16.0 and 0.0 */
    static float lut[128];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 128; ++i) {
            float val = -16.0f + (float)i * (16.0f / 127.0f);
            lut[i] = expf(val);
        }
        init = true;
    }
    float u = (x + 16.0f) * (127.0f / 16.0f);
    int idx = (int)u;
    if (idx >= 127) return lut[127];
    float frac = u - (float)idx;
    return lut[idx] + frac * (lut[idx + 1] - lut[idx]);
}

static inline float sd_eval_exp_poly(float x)
{
    if (x <= -16.0f) return 0.0f;
    if (x >= 0.0f) return 1.0f;
    /* Degree-4 Taylor polynomial for exp(x) on [-4, 0], clamped */
    if (x < -6.0f) return 0.0f;
    float x2 = x * x;
    float p = 1.0f + x + x2 * (0.5f + x * (0.16666667f + x * 0.04166667f));
    return p > 0.0f ? p : 0.0f;
}

static inline float sd_eval_softplus_poly(float d)
{
    /* log(1 + exp(d)) */
    if (d <= -4.0f) return 0.0f;
    if (d >= 4.0f) return d;
    /* Quadratic approximation near 0: ln(2) + 0.5 d + 0.125 d^2 */
    return 0.69314718f + d * (0.5f + 0.125f * d);
}

#endif /* TENSOR64_FALCON_EVAL_H */
