/* eval_epilogue_codesign.c
 * Native evaluation harness for Phase B: Epilogue Co-Design on Falcon-H1-Tiny-90M.
 * Evaluates:
 *   1. Exact Baseline (FP32 epilogue)
 *   2. Commit c488897 (Broken Fixed-Point reference)
 *   3. Candidate B1: RSP Block-Floating (Tile-48bit accumulator, per-tile exponent)
 *   4. Candidate B1-Row: RSP Block-Floating (Row-48bit accumulator, per-row exponent)
 *   5. Candidate B2a: Per-row Affine Mean (0 group multipliers, 87.5% metadata reduction)
 *   6. Candidate B2b: Per-row Affine Top-1 Outlier Group
 *   7. Candidate B2c: Per-row Affine Top-2 Outlier Groups
 *
 * Compares against bit-exact baseline across all 8 prompts for 24 tokens (192 tokens/mode).
 * Records token agreement %, max abs error, mean rel L2 error, cosine similarity,
 * and exact text output.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <stdint.h>

#define T64_NATIVE_FALCON 1
#define T64_FALCON_INT16_MAMBA 1
#define T64_FALCON_BATCH_EPILOGUE 1
#define T64_EVAL_HOOKS 1
#define T64_SMOL_MAX_NEW 24
#define T64_SMOL_PROMPT_TRUNC 64

#include "rsp/rsp_epilogue_ref.h"
#include "falcon_decoder.c"

#define NUM_PROMPTS 8
#define TOKENS_PER_SEQ 24

static const char *PROMPT_LABELS[NUM_PROMPTS] = {
    "In 1945 Japan",
    "What is gravity?",
    "Write a haiku about the sea.",
    "Name three primary colors.",
    "What is the Nintendo 64?",
    "The capital of France is",
    "A B C D A B C D A B",
    "Explain fruit vs vegetable"
};

static const char *PROMPT_DOMAINS[NUM_PROMPTS] = {
    "historical_factual",
    "scientific_explanation",
    "creative_constrained",
    "factual_list",
    "technical_domain",
    "factual_completion",
    "induction_repetition",
    "multi_sentence_reasoning"
};

typedef struct {
    uint32_t prompt_id;
    uint32_t tokens[TOKENS_PER_SEQ];
    float winner_logits[TOKENS_PER_SEQ];
    float margins[TOKENS_PER_SEQ];
    float h_hidden[TOKENS_PER_SEQ][SD_HID];
    char text[1024];
} baseline_record_t;

static baseline_record_t s_base[NUM_PROMPTS];

/* Unpack BF16 into sign, biased exponent [0..255], and signed 8-bit mantissa [-255..255] */
static inline void unpack_bf16(uint16_t v, int *sign, int *exp, int *mantissa)
{
    *sign = (v >> 15) & 1;
    *exp = (v >> 7) & 0xFF;
    int frac = v & 0x7F;
    if (*exp == 0) {
        *mantissa = frac;
    } else {
        *mantissa = 128 + frac;
    }
    if (*sign) *mantissa = -(*mantissa);
}

/* Epilogue Mode 1: Broken c488897 reference */
static void epilogue_c488897(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    for (uint32_t r0 = 0; r0 < S; r0 += SD_EPI_TILE) {
        float acc[SD_EPI_TILE];
        for (uint32_t i = 0; i < SD_EPI_TILE; ++i) acc[i] = 0.0f;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            const uint16_t *dg = dg_base + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u;
            const int32_t gsum = gs[g];
            for (uint32_t i = 0; i < SD_EPI_TILE; i += 8) {
                int32_t dots[8];
                int16_t sq[8], zq[8], out_fix[8];
                for (int j = 0; j < 8; ++j) {
                    dots[j] = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                    uint32_t m = SD_META(mg[i + j]);
                    rsp_epilogue_meta_to_fixed(m, &sq[j], &zq[j]);
                }
                rsp_epilogue_ref_block8(dots, gsum, sq, zq, out_fix);
                for (int j = 0; j < 8; ++j) {
                    acc[i + j] += rsp_epilogue_fixed_to_unscaled(out_fix[j]);
                }
                dg += 16;
            }
        }
        for (uint32_t i = 0; i < SD_EPI_TILE; ++i) out[r0 + i] = acc[i] * ascale;
    }
}

/* Epilogue Mode 2: Candidate B1 - Block-Floating Accumulation (per-tile 8-row exponent, 48-bit accumulator) */
static void epilogue_b1_block_floating(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    for (uint32_t r0 = 0; r0 < S; r0 += 8) {
        /* Tile of 8 rows: find max exponent for scale and bias */
        int max_exp_s = 0, max_exp_b = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                int es = (m >> 23) & 0xFF;
                int eb = (m >> 7) & 0xFF;
                if (es > max_exp_s) max_exp_s = es;
                if (eb > max_exp_b) max_exp_b = eb;
            }
        }

        int64_t acc_dot[8] = {0};
        int64_t acc_bias[8] = {0};

        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            const uint16_t *dg = dg_base + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u;
            int32_t gsum = gs[g];

            for (int j = 0; j < 8; ++j) {
                int32_t dot = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                uint32_t m = SD_META(mg[j]);
                int ss, es, ms, sb, eb, mb;
                unpack_bf16((uint16_t)(m >> 16), &ss, &es, &ms);
                unpack_bf16((uint16_t)(m & 0xFFFFu), &sb, &eb, &mb);

                int shift_s = max_exp_s - es;
                int64_t prod_s = (int64_t)dot * (int64_t)ms;
                if (shift_s > 0) {
                    prod_s = (shift_s <= 31) ? ((prod_s + (1LL << (shift_s - 1))) >> shift_s) : 0;
                }

                int shift_b = max_exp_b - eb;
                int64_t prod_b = (int64_t)gsum * (int64_t)mb;
                if (shift_b > 0) {
                    prod_b = (shift_b <= 31) ? ((prod_b + (1LL << (shift_b - 1))) >> shift_b) : 0;
                }

                acc_dot[j] += prod_s;
                acc_bias[j] += prod_b;
            }
        }

        float scale_mult = ldexpf(1.0f / 128.0f, max_exp_s - 127);
        float bias_mult = ldexpf(1.0f / 128.0f, max_exp_b - 127);

        for (int j = 0; j < 8; ++j) {
            float val = (float)acc_dot[j] * scale_mult + (float)acc_bias[j] * bias_mult;
            out[r0 + j] = val * ascale;
        }
    }
}

/* Epilogue Mode 3: Candidate B1-Row - Block-Floating with per-row exponent */
static void epilogue_b1_row_block_floating(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    for (uint32_t r0 = 0; r0 < S; r0 += 8) {
        int max_exp_s[8] = {0}, max_exp_b[8] = {0};
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                int es = (m >> 23) & 0xFF;
                int eb = (m >> 7) & 0xFF;
                if (es > max_exp_s[j]) max_exp_s[j] = es;
                if (eb > max_exp_b[j]) max_exp_b[j] = eb;
            }
        }

        int64_t acc_dot[8] = {0};
        int64_t acc_bias[8] = {0};

        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            const uint16_t *dg = dg_base + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u;
            int32_t gsum = gs[g];

            for (int j = 0; j < 8; ++j) {
                int32_t dot = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                uint32_t m = SD_META(mg[j]);
                int ss, es, ms, sb, eb, mb;
                unpack_bf16((uint16_t)(m >> 16), &ss, &es, &ms);
                unpack_bf16((uint16_t)(m & 0xFFFFu), &sb, &eb, &mb);

                int shift_s = max_exp_s[j] - es;
                int64_t prod_s = (int64_t)dot * (int64_t)ms;
                if (shift_s > 0) {
                    prod_s = (shift_s <= 31) ? ((prod_s + (1LL << (shift_s - 1))) >> shift_s) : 0;
                }

                int shift_b = max_exp_b[j] - eb;
                int64_t prod_b = (int64_t)gsum * (int64_t)mb;
                if (shift_b > 0) {
                    prod_b = (shift_b <= 31) ? ((prod_b + (1LL << (shift_b - 1))) >> shift_b) : 0;
                }

                acc_dot[j] += prod_s;
                acc_bias[j] += prod_b;
            }
        }

        for (int j = 0; j < 8; ++j) {
            float scale_mult = ldexpf(1.0f / 128.0f, max_exp_s[j] - 127);
            float bias_mult = ldexpf(1.0f / 128.0f, max_exp_b[j] - 127);
            float val = (float)acc_dot[j] * scale_mult + (float)acc_bias[j] * bias_mult;
            out[r0 + j] = val * ascale;
        }
    }
}

/* Epilogue Mode 4: Candidate B2a - Per-Row Affine Mean (0 group multipliers) */
static void epilogue_b2a_row_affine_mean(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    float inv_g = 1.0f / (float)groups;
    for (uint32_t r0 = 0; r0 < S; r0 += 8) {
        float mean_s[8] = {0.0f}, mean_b[8] = {0.0f};
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                mean_s[j] += sd_bits_f32(m & 0xFFFF0000u);
                mean_b[j] += sd_bits_f32(m << 16);
            }
        }
        for (int j = 0; j < 8; ++j) {
            mean_s[j] *= inv_g;
            mean_b[j] *= inv_g;
        }

        int32_t sum_dot[8] = {0};
        int32_t total_gsum = 0;
        for (uint32_t g = 0; g < groups; ++g) {
            total_gsum += gs[g];
            const uint16_t *dg = dg_base + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u;
            for (int j = 0; j < 8; ++j) {
                sum_dot[j] += (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
            }
        }

        for (int j = 0; j < 8; ++j) {
            float val = mean_s[j] * (float)sum_dot[j] + mean_b[j] * (float)total_gsum;
            out[r0 + j] = val * ascale;
        }
    }
}

/* Epilogue Mode 5: Candidate B2b - Per-Row Affine Top-1 Outlier Group */
static void epilogue_b2b_outlier_top1(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    float inv_g = 1.0f / (float)groups;
    float inv_rest = 1.0f / (float)(groups - 1);

    for (uint32_t r0 = 0; r0 < S; r0 += 8) {
        float mean_s[8] = {0.0f};
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                mean_s[j] += sd_bits_f32(m & 0xFFFF0000u);
            }
        }
        for (int j = 0; j < 8; ++j) mean_s[j] *= inv_g;

        /* Find outlier group g* per row */
        uint32_t best_g[8] = {0};
        float best_diff[8] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                float s = sd_bits_f32(m & 0xFFFF0000u);
                float diff = fabsf(s - mean_s[j]);
                if (diff > best_diff[j]) {
                    best_diff[j] = diff;
                    best_g[j] = g;
                }
            }
        }

        /* Compute mean of remaining G-1 groups */
        float rest_s[8] = {0.0f}, rest_b[8] = {0.0f};
        float out_s[8], out_b[8];
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                float s = sd_bits_f32(m & 0xFFFF0000u);
                float b = sd_bits_f32(m << 16);
                if (g == best_g[j]) {
                    out_s[j] = s;
                    out_b[j] = b;
                } else {
                    rest_s[j] += s;
                    rest_b[j] += b;
                }
            }
        }
        for (int j = 0; j < 8; ++j) {
            rest_s[j] *= inv_rest;
            rest_b[j] *= inv_rest;
        }

        /* Accumulate rest dots and outlier dots */
        int32_t rest_dot[8] = {0}, outlier_dot[8] = {0};
        int32_t rest_gsum[8] = {0}, outlier_gsum[8] = {0};

        for (uint32_t g = 0; g < groups; ++g) {
            const uint16_t *dg = dg_base + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u;
            int32_t gsum = gs[g];
            for (int j = 0; j < 8; ++j) {
                int32_t dot = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                if (g == best_g[j]) {
                    outlier_dot[j] = dot;
                    outlier_gsum[j] = gsum;
                } else {
                    rest_dot[j] += dot;
                    rest_gsum[j] += gsum;
                }
            }
        }

        for (int j = 0; j < 8; ++j) {
            float val = out_s[j] * (float)outlier_dot[j] + out_b[j] * (float)outlier_gsum[j]
                      + rest_s[j] * (float)rest_dot[j] + rest_b[j] * (float)rest_gsum[j];
            out[r0 + j] = val * ascale;
        }
    }
}

/* Epilogue Mode 6: Candidate B2c - Per-Row Affine Top-2 Outlier Groups */
static void epilogue_b2c_outlier_top2(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    float inv_g = 1.0f / (float)groups;
    float inv_rest = 1.0f / (float)(groups - 2);

    for (uint32_t r0 = 0; r0 < S; r0 += 8) {
        float mean_s[8] = {0.0f};
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                mean_s[j] += sd_bits_f32(m & 0xFFFF0000u);
            }
        }
        for (int j = 0; j < 8; ++j) mean_s[j] *= inv_g;

        /* Find top-2 outlier groups per row */
        uint32_t out_g1[8] = {0}, out_g2[8] = {0};
        float diff1[8] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
        float diff2[8] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};

        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                float s = sd_bits_f32(m & 0xFFFF0000u);
                float diff = fabsf(s - mean_s[j]);
                if (diff > diff1[j]) {
                    diff2[j] = diff1[j]; out_g2[j] = out_g1[j];
                    diff1[j] = diff; out_g1[j] = g;
                } else if (diff > diff2[j]) {
                    diff2[j] = diff; out_g2[j] = g;
                }
            }
        }

        float s1[8], b1[8], s2[8], b2[8];
        float rest_s[8] = {0.0f}, rest_b[8] = {0.0f};

        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                float s = sd_bits_f32(m & 0xFFFF0000u);
                float b = sd_bits_f32(m << 16);
                if (g == out_g1[j]) {
                    s1[j] = s; b1[j] = b;
                } else if (g == out_g2[j]) {
                    s2[j] = s; b2[j] = b;
                } else {
                    rest_s[j] += s; rest_b[j] += b;
                }
            }
        }
        for (int j = 0; j < 8; ++j) {
            rest_s[j] *= inv_rest;
            rest_b[j] *= inv_rest;
        }

        int32_t d1[8] = {0}, d2[8] = {0}, rest_d[8] = {0};
        int32_t gs1[8] = {0}, gs2[8] = {0}, rest_gs[8] = {0};

        for (uint32_t g = 0; g < groups; ++g) {
            const uint16_t *dg = dg_base + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u;
            int32_t gsum = gs[g];
            for (int j = 0; j < 8; ++j) {
                int32_t dot = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                if (g == out_g1[j]) {
                    d1[j] = dot; gs1[j] = gsum;
                } else if (g == out_g2[j]) {
                    d2[j] = dot; gs2[j] = gsum;
                } else {
                    rest_d[j] += dot; rest_gs[j] += gsum;
                }
            }
        }

        for (int j = 0; j < 8; ++j) {
            float val = s1[j] * (float)d1[j] + b1[j] * (float)gs1[j]
                      + s2[j] * (float)d2[j] + b2[j] * (float)gs2[j]
                      + rest_s[j] * (float)rest_d[j] + rest_b[j] * (float)rest_gs[j];
            out[r0 + j] = val * ascale;
        }
    }
}

/* Master dispatcher called from sd_gemv_epilogue_core */

static void sd_eval_dispatch_epilogue(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    switch (s_active_epilogue_mode) {
        case 1:
            epilogue_c488897(meta, dg_base, gs, ascale, S, groups, out);
            break;
        case 2:
            epilogue_b1_block_floating(meta, dg_base, gs, ascale, S, groups, out);
            break;
        case 3:
            epilogue_b1_row_block_floating(meta, dg_base, gs, ascale, S, groups, out);
            break;
        case 4:
            epilogue_b2a_row_affine_mean(meta, dg_base, gs, ascale, S, groups, out);
            break;
        case 5:
            epilogue_b2b_outlier_top1(meta, dg_base, gs, ascale, S, groups, out);
            break;
        case 6:
            epilogue_b2c_outlier_top2(meta, dg_base, gs, ascale, S, groups, out);
            break;
        default:
            /* Mode 0: exact baseline handled in caller */
            break;
    }
}

/* Helpers for metric calculations */
static float calc_rel_l2(const float *a, const float *b, int n)
{
    float diff_sq = 0.0f, base_sq = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = a[i] - b[i];
        diff_sq += d * d;
        base_sq += b[i] * b[i];
    }
    return base_sq > 1e-9f ? sqrtf(diff_sq) / sqrtf(base_sq) : 0.0f;
}

static float calc_cosine(const float *a, const float *b, int n)
{
    float dot = 0.0f, a_sq = 0.0f, b_sq = 0.0f;
    for (int i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        a_sq += a[i] * a[i];
        b_sq += b[i] * b[i];
    }
    float denom = sqrtf(a_sq) * sqrtf(b_sq);
    return denom > 1e-9f ? dot / denom : 1.0f;
}

static float calc_max_abs_err(const float *a, const float *b, int n)
{
    float max_err = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = fabsf(a[i] - b[i]);
        if (e > max_err) max_err = e;
    }
    return max_err;
}

static void escape_json_str(const char *in, char *out, size_t out_cap)
{
    size_t o = 0;
    for (size_t i = 0; in[i] && o + 2 < out_cap; ++i) {
        char c = in[i];
        if (c == '"') { out[o++] = '\\'; out[o++] = '"'; }
        else if (c == '\\') { out[o++] = '\\'; out[o++] = '\\'; }
        else if (c == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        else if (c == '\r') { out[o++] = '\\'; out[o++] = 'r'; }
        else if (c == '\t') { out[o++] = '\\'; out[o++] = 't'; }
        else if ((unsigned char)c >= 32 && (unsigned char)c < 127) { out[o++] = c; }
        else { out[o++] = ' '; }
    }
    out[o] = '\0';
}

typedef struct {
    int mode;
    const char *id;
    const char *name;
    const char *desc;
    int group_muls;          /* Group multiplies per row */
    int metadata_bytes_row;  /* Metadata bytes per row (for HID 512, G=8) */
    float modeled_epi_sec;   /* Modeled Ares epilogue latency */
} epilogue_candidate_t;

static const epilogue_candidate_t CANDIDATES[] = {
    {0, "baseline_fp32", "Exact FP32 Baseline", "Current scalar FP32 multiply-add loop", 8, 32, 1.059f},
    {1, "c488897_fixed", "Commit c488897 Reference", "Global Q15/Q11 fixed point (diverges at tok 15)", 8, 32, 0.450f},
    {2, "b1_block_float_tile", "Candidate B1 (Tile Block-Float)", "RSP 48-bit accumulator with 8-row tile block exponent", 8, 32, 0.220f},
    {3, "b1_block_float_row", "Candidate B1-Row (Row Block-Float)", "RSP 48-bit accumulator with per-row block exponent", 8, 32, 0.240f},
    {4, "b2a_row_affine_mean", "Candidate B2a (Row Affine Mean)", "Uniform row scale/bias, 0 group multipliers", 0, 4, 0.120f},
    {5, "b2b_outlier_top1", "Candidate B2b (Row Affine Top-1)", "1 outlier group exact, G-1 groups row affine", 1, 8, 0.145f},
    {6, "b2c_outlier_top2", "Candidate B2c (Row Affine Top-2)", "2 outlier groups exact, G-2 groups row affine", 2, 12, 0.170f}
};

int main(int argc, char **argv)
{
    printf("=================================================================\n");
    printf("  Tensor64 Phase B: Epilogue Co-Design Native Evaluation Testbed \n");
    printf("  Model: Falcon-H1-Tiny-90M-Instruct (group-64 INT4)             \n");
    printf("=================================================================\n");

    static sd_t S;
    sd_t *s = &S;
    memset(s, 0, sizeof(*s));

    if (!sd_load(s)) {
        fprintf(stderr, "Failed to load model from %s\n", sd_native_path());
        return 1;
    }
    if (!sd_allocate(s)) {
        fprintf(stderr, "Failed to allocate model buffers\n");
        return 1;
    }

    sd_eval_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    s_eval_ctx = &ctx;

    /* 1. Run Baseline (Mode 0) */
    printf("\n--- Generating Bit-Exact Baseline (Mode 0) ---\n");
    s_active_epilogue_mode = 0;
    for (uint32_t p = 0; p < NUM_PROMPTS; ++p) {
        ctx.prompt_id = p;
        ctx.max_new = TOKENS_PER_SEQ;
        ctx.num_generated = 0;
        ctx.output_text[0] = '\0';
        sd_generate(s, p);

        s_base[p].prompt_id = p;
        memcpy(s_base[p].tokens, ctx.generated_tokens, sizeof(uint32_t) * TOKENS_PER_SEQ);
        memcpy(s_base[p].winner_logits, ctx.winner_logits, sizeof(float) * TOKENS_PER_SEQ);
        memcpy(s_base[p].margins, ctx.margins, sizeof(float) * TOKENS_PER_SEQ);
        memcpy(s_base[p].h_hidden, ctx.h_hidden, sizeof(float) * TOKENS_PER_SEQ * SD_HID);
        strncpy(s_base[p].text, ctx.output_text, sizeof(s_base[p].text) - 1);
        printf("  [Prompt %u]: \"%s\"\n", p, ctx.output_text);
    }

    /* Open JSON output */
    FILE *f_json = fopen("eval_outputs/epilogue_codesign_sweep.json", "w");
    if (!f_json) {
        perror("fopen eval_outputs/epilogue_codesign_sweep.json");
        return 1;
    }

    fprintf(f_json, "{\n  \"model\": \"Falcon-H1-Tiny-90M-Instruct\",\n");
    fprintf(f_json, "  \"task\": \"phase_b_epilogue_codesign_sweep\",\n");
    fprintf(f_json, "  \"num_prompts\": %d,\n  \"tokens_per_prompt\": %d,\n", NUM_PROMPTS, TOKENS_PER_SEQ);
    fprintf(f_json, "  \"candidates\": [\n");

    int num_candidates = sizeof(CANDIDATES) / sizeof(CANDIDATES[0]);

    for (int ci = 1; ci < num_candidates; ++ci) {
        const epilogue_candidate_t *c = &CANDIDATES[ci];
        printf("\n>>> Evaluating [%s] %s...\n", c->id, c->name);
        s_active_epilogue_mode = c->mode;

        uint32_t total_tokens = 0, matching_tokens = 0;
        float total_rel_l2 = 0.0f, total_cosim = 0.0f;
        float global_max_abs_err = 0.0f;
        int first_diverge_token[NUM_PROMPTS];

        fprintf(f_json, "    {\n      \"id\": \"%s\",\n      \"name\": \"%s\",\n", c->id, c->name);
        fprintf(f_json, "      \"desc\": \"%s\",\n      \"group_muls_per_row\": %d,\n", c->desc, c->group_muls);
        fprintf(f_json, "      \"metadata_bytes_per_row\": %d,\n      \"modeled_epilogue_sec\": %.3f,\n",
                c->metadata_bytes_row, c->modeled_epi_sec);
        fprintf(f_json, "      \"prompts\": [\n");

        for (uint32_t p = 0; p < NUM_PROMPTS; ++p) {
            ctx.prompt_id = p;
            ctx.max_new = TOKENS_PER_SEQ;
            ctx.num_generated = 0;
            ctx.output_text[0] = '\0';
            sd_generate(s, p);

            uint32_t match = 0;
            float prompt_l2 = 0.0f, prompt_sim = 0.0f, prompt_max_err = 0.0f;
            first_diverge_token[p] = -1;

            for (int t = 0; t < TOKENS_PER_SEQ; ++t) {
                if (ctx.generated_tokens[t] == s_base[p].tokens[t]) {
                    match++;
                    matching_tokens++;
                } else if (first_diverge_token[p] == -1) {
                    first_diverge_token[p] = t;
                }
                total_tokens++;

                float l2 = calc_rel_l2(ctx.h_hidden[t], s_base[p].h_hidden[t], SD_HID);
                float sim = calc_cosine(ctx.h_hidden[t], s_base[p].h_hidden[t], SD_HID);
                float merr = calc_max_abs_err(ctx.h_hidden[t], s_base[p].h_hidden[t], SD_HID);

                prompt_l2 += l2;
                prompt_sim += sim;
                if (merr > prompt_max_err) prompt_max_err = merr;
                if (merr > global_max_abs_err) global_max_abs_err = merr;
            }
            total_rel_l2 += prompt_l2;
            total_cosim += prompt_sim;

            char esc_text[2048];
            escape_json_str(ctx.output_text, esc_text, sizeof(esc_text));
            fprintf(f_json, "        {\n          \"prompt_id\": %u,\n          \"token_agreement\": %.4f,\n",
                    p, (float)match / TOKENS_PER_SEQ);
            fprintf(f_json, "          \"first_divergence_token\": %d,\n", first_diverge_token[p]);
            fprintf(f_json, "          \"mean_rel_l2_error\": %.6f,\n          \"mean_cosine_sim\": %.6f,\n",
                    prompt_l2 / TOKENS_PER_SEQ, prompt_sim / TOKENS_PER_SEQ);
            fprintf(f_json, "          \"max_abs_error\": %.6f,\n          \"text\": \"%s\"\n        }%s\n",
                    prompt_max_err, esc_text, p + 1 < NUM_PROMPTS ? "," : "");

            printf("  Prompt %u [%s]: Agreement=%5.1f%%, FirstDiv=%2d, MeanRelL2=%.4f, CosSim=%.4f, MaxErr=%.4f\n",
                   p, PROMPT_LABELS[p], ((float)match / TOKENS_PER_SEQ) * 100.0f,
                   first_diverge_token[p], prompt_l2 / TOKENS_PER_SEQ, prompt_sim / TOKENS_PER_SEQ, prompt_max_err);
            printf("    Text: \"%s\"\n", ctx.output_text);
        }

        float avg_agreement = (float)matching_tokens / total_tokens;
        float avg_rel_l2 = total_rel_l2 / total_tokens;
        float avg_cosim = total_cosim / total_tokens;

        fprintf(f_json, "      ],\n      \"summary\": {\n");
        fprintf(f_json, "        \"token_agreement\": %.4f,\n        \"mean_rel_l2_error\": %.6f,\n",
                avg_agreement, avg_rel_l2);
        fprintf(f_json, "        \"mean_cosine_sim\": %.6f,\n        \"max_abs_error\": %.6f\n",
                avg_cosim, global_max_abs_err);
        fprintf(f_json, "      }\n    }%s\n", ci + 1 < num_candidates ? "," : "");

        printf("  SUMMARY [%s]: Token Agreement=%5.2f%%, Mean Rel L2=%.6f, CosSim=%.6f, MaxAbsErr=%.6f\n",
               c->id, avg_agreement * 100.0f, avg_rel_l2, avg_cosim, global_max_abs_err);
    }

    fprintf(f_json, "  ]\n}\n");
    fclose(f_json);
    printf("\nSuccessfully generated eval_outputs/epilogue_codesign_sweep.json!\n");
    return 0;
}
