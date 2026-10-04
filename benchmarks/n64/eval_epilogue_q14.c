/* eval_epilogue_q14.c
 * Standalone evaluation harness for NEW native lossy B1 variant (Pre-Multiply Q14 Quantization)
 * for Falcon-H1-Tiny-90M on Tensor64.
 *
 * Implements:
 *   - Exact Baseline (FP32)
 *   - Existing B1-Row (b1_block_float_row reference)
 *   - B1-Q14-Row (Per-row Q14 quantized scale and bias)
 *   - B1-Q14-Tile (Per-8-row tile Q14 quantized scale and bias)
 *
 * Evaluates across all 8 prompts for 24 tokens (192 tokens/mode).
 * Writes full structured JSON results to eval_outputs/epilogue_q14_sweep.json.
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

typedef struct {
    uint32_t prompt_id;
    uint32_t tokens[TOKENS_PER_SEQ];
    float winner_logits[TOKENS_PER_SEQ];
    float margins[TOKENS_PER_SEQ];
    float h_hidden[TOKENS_PER_SEQ][SD_HID];
    char text[1024];
} baseline_record_t;

static baseline_record_t s_base[NUM_PROMPTS];

/* Helper: compute max absolute error */
static float calc_max_abs_err(const float *a, const float *b, int n)
{
    float max_err = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = fabsf(a[i] - b[i]);
        if (e > max_err) max_err = e;
    }
    return max_err;
}

/* Helper: compute mean relative L2 error */
static float calc_rel_l2(const float *a, const float *b, int n)
{
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < n; ++i) {
        float diff = a[i] - b[i];
        num += diff * diff;
        den += b[i] * b[i];
    }
    if (den < 1e-12f) return 0.0f;
    return sqrtf(num / den);
}

/* Helper: compute cosine similarity */
static float calc_cosine(const float *a, const float *b, int n)
{
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (int i = 0; i < n; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na < 1e-12f || nb < 1e-12f) return 0.0f;
    return dot / (sqrtf(na) * sqrtf(nb));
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

/* BF16 exponent extraction helper */
static inline int bf16_exponent(uint16_t bf)
{
    int exp = (bf >> 7) & 0xFF;
    return exp; /* biased exponent 0..255 */
}

/* Candidate B1-Q14-Row: Per-row exponent and Q14 pre-multiply quantization */
static void epilogue_b1_q14_row(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    for (uint32_t r0 = 0; r0 < S; r0 += 8) {
        int e_sc[8] = {0};
        int e_bi[8] = {0};

        /* 1. Compute per-row maximum scale and bias BF16 exponent */
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                uint16_t s_bf = (uint16_t)(m >> 16);
                uint16_t b_bf = (uint16_t)(m & 0xFFFFu);
                int es = bf16_exponent(s_bf);
                int eb = bf16_exponent(b_bf);
                if (es > e_sc[j]) e_sc[j] = es;
                if (eb > e_bi[j]) e_bi[j] = eb;
            }
        }

        int64_t acc_dot[8] = {0};
        int64_t acc_bias[8] = {0};

        /* 2. Quantize group coefficients and accumulate */
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            const uint16_t *dg = dg_base + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u;
            int32_t gsum = gs[g];

            for (int j = 0; j < 8; ++j) {
                int32_t dot = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                uint32_t m = SD_META(mg[j]);
                uint16_t s_bf = (uint16_t)(m >> 16);
                uint16_t b_bf = (uint16_t)(m & 0xFFFFu);
                float s = rsp_epilogue_bf16_to_f32(s_bf);
                float b = rsp_epilogue_bf16_to_f32(b_bf);

                /* q_sc = round(scale * 2^(14 - e_sc)) clamped to [-32768, 32767] */
                float scale_factor_s = ldexpf(1.0f, 14 - (e_sc[j] - 127));
                long qsc = lrintf(s * scale_factor_s);
                if (qsc > 32767) qsc = 32767;
                if (qsc < -32768) qsc = -32768;
                int16_t q_sc = (int16_t)qsc;

                /* q_bi = round(bias * 2^(14 - e_bi)) clamped to [-32768, 32767] */
                float scale_factor_b = ldexpf(1.0f, 14 - (e_bi[j] - 127));
                long qbi = lrintf(b * scale_factor_b);
                if (qbi > 32767) qbi = 32767;
                if (qbi < -32768) qbi = -32768;
                int16_t q_bi = (int16_t)qbi;

                acc_dot[j] += (int64_t)dot * (int64_t)q_sc;
                acc_bias[j] += (int64_t)gsum * (int64_t)q_bi;
            }
        }

        /* 3. Reconstruct output */
        for (int j = 0; j < 8; ++j) {
            float mult_s = ldexpf(1.0f, (e_sc[j] - 127) - 14);
            float mult_b = ldexpf(1.0f, (e_bi[j] - 127) - 14);
            float val = (float)acc_dot[j] * mult_s + (float)acc_bias[j] * mult_b;
            out[r0 + j] = val * ascale;
        }
    }
}

/* Candidate B1-Q14-Tile: Per-8-row tile exponent and Q14 pre-multiply quantization */
static void epilogue_b1_q14_tile(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    for (uint32_t r0 = 0; r0 < S; r0 += 8) {
        int e_sc_tile = 0;
        int e_bi_tile = 0;

        /* 1. Compute tile maximum scale and bias BF16 exponent */
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            for (int j = 0; j < 8; ++j) {
                uint32_t m = SD_META(mg[j]);
                uint16_t s_bf = (uint16_t)(m >> 16);
                uint16_t b_bf = (uint16_t)(m & 0xFFFFu);
                int es = bf16_exponent(s_bf);
                int eb = bf16_exponent(b_bf);
                if (es > e_sc_tile) e_sc_tile = es;
                if (eb > e_bi_tile) e_bi_tile = eb;
            }
        }

        int64_t acc_dot[8] = {0};
        int64_t acc_bias[8] = {0};
        float mult_s = ldexpf(1.0f, (e_sc_tile - 127) - 14);
        float mult_b = ldexpf(1.0f, (e_bi_tile - 127) - 14);
        float scale_factor_s = ldexpf(1.0f, 14 - (e_sc_tile - 127));
        float scale_factor_b = ldexpf(1.0f, 14 - (e_bi_tile - 127));

        /* 2. Quantize group coefficients and accumulate */
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t *mg = meta + (size_t)g * S + r0;
            const uint16_t *dg = dg_base + (size_t)g * S * 2u + (size_t)(r0 >> 3) * 16u;
            int32_t gsum = gs[g];

            for (int j = 0; j < 8; ++j) {
                int32_t dot = (int32_t)(((uint32_t)dg[8 + j] << 16) | dg[j]);
                uint32_t m = SD_META(mg[j]);
                uint16_t s_bf = (uint16_t)(m >> 16);
                uint16_t b_bf = (uint16_t)(m & 0xFFFFu);
                float s = rsp_epilogue_bf16_to_f32(s_bf);
                float b = rsp_epilogue_bf16_to_f32(b_bf);

                long qsc = lrintf(s * scale_factor_s);
                if (qsc > 32767) qsc = 32767;
                if (qsc < -32768) qsc = -32768;
                int16_t q_sc = (int16_t)qsc;

                long qbi = lrintf(b * scale_factor_b);
                if (qbi > 32767) qbi = 32767;
                if (qbi < -32768) qbi = -32768;
                int16_t q_bi = (int16_t)qbi;

                acc_dot[j] += (int64_t)dot * (int64_t)q_sc;
                acc_bias[j] += (int64_t)gsum * (int64_t)q_bi;
            }
        }

        /* 3. Reconstruct output */
        for (int j = 0; j < 8; ++j) {
            float val = (float)acc_dot[j] * mult_s + (float)acc_bias[j] * mult_b;
            out[r0 + j] = val * ascale;
        }
    }
}

/* Existing B1-Row reference from eval_epilogue_codesign.c */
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

/* Hook dispatcher override */


#if T64_EVAL_HOOKS
static void sd_eval_dispatch_epilogue(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    if (s_active_epilogue_mode == 0) {
        // Fallback standard fp32 loop
        const size_t dg_stride = (size_t)S * 2u;
        for (uint32_t r0 = 0; r0 < S; r0 += 8) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
            const size_t r_blk = (size_t)(r0 >> 3) * 16u;
            const uint32_t * mg = meta + r0;
            const uint16_t * dg = dg_base + r_blk;
            for (uint32_t g = 0; g < groups; ++g) {
                float gsum = (float)gs[g];
                int32_t dot0 = (int32_t)(((uint32_t)dg[8 + 0] << 16) | dg[0]);
                int32_t dot1 = (int32_t)(((uint32_t)dg[8 + 1] << 16) | dg[1]);
                int32_t dot2 = (int32_t)(((uint32_t)dg[8 + 2] << 16) | dg[2]);
                int32_t dot3 = (int32_t)(((uint32_t)dg[8 + 3] << 16) | dg[3]);
                int32_t dot4 = (int32_t)(((uint32_t)dg[8 + 4] << 16) | dg[4]);
                int32_t dot5 = (int32_t)(((uint32_t)dg[8 + 5] << 16) | dg[5]);
                int32_t dot6 = (int32_t)(((uint32_t)dg[8 + 6] << 16) | dg[6]);
                int32_t dot7 = (int32_t)(((uint32_t)dg[8 + 7] << 16) | dg[7]);
                uint32_t m0 = SD_META(mg[0]), m1 = SD_META(mg[1]), m2 = SD_META(mg[2]), m3 = SD_META(mg[3]);
                uint32_t m4 = SD_META(mg[4]), m5 = SD_META(mg[5]), m6 = SD_META(mg[6]), m7 = SD_META(mg[7]);
                float s0 = sd_bits_f32(m0 & 0xFFFF0000u), b0 = sd_bits_f32(m0 << 16);
                float s1 = sd_bits_f32(m1 & 0xFFFF0000u), b1 = sd_bits_f32(m1 << 16);
                float s2 = sd_bits_f32(m2 & 0xFFFF0000u), b2 = sd_bits_f32(m2 << 16);
                float s3 = sd_bits_f32(m3 & 0xFFFF0000u), b3 = sd_bits_f32(m3 << 16);
                float s4 = sd_bits_f32(m4 & 0xFFFF0000u), b4 = sd_bits_f32(m4 << 16);
                float s5 = sd_bits_f32(m5 & 0xFFFF0000u), b5 = sd_bits_f32(m5 << 16);
                float s6 = sd_bits_f32(m6 & 0xFFFF0000u), b6 = sd_bits_f32(m6 << 16);
                float s7 = sd_bits_f32(m7 & 0xFFFF0000u), b7 = sd_bits_f32(m7 << 16);
                acc0 += s0 * (float)dot0 + b0 * gsum;
                acc1 += s1 * (float)dot1 + b1 * gsum;
                acc2 += s2 * (float)dot2 + b2 * gsum;
                acc3 += s3 * (float)dot3 + b3 * gsum;
                acc4 += s4 * (float)dot4 + b4 * gsum;
                acc5 += s5 * (float)dot5 + b5 * gsum;
                acc6 += s6 * (float)dot6 + b6 * gsum;
                acc7 += s7 * (float)dot7 + b7 * gsum;
                mg += S;
                dg += dg_stride;
            }
            out[r0 + 0] = acc0 * ascale;
            out[r0 + 1] = acc1 * ascale;
            out[r0 + 2] = acc2 * ascale;
            out[r0 + 3] = acc3 * ascale;
            out[r0 + 4] = acc4 * ascale;
            out[r0 + 5] = acc5 * ascale;
            out[r0 + 6] = acc6 * ascale;
            out[r0 + 7] = acc7 * ascale;
        }
    } else if (s_active_epilogue_mode == 3) {
        epilogue_b1_row_block_floating(meta, dg_base, gs, ascale, S, groups, out);
    } else if (s_active_epilogue_mode == 10) {
        epilogue_b1_q14_row(meta, dg_base, gs, ascale, S, groups, out);
    } else if (s_active_epilogue_mode == 11) {
        epilogue_b1_q14_tile(meta, dg_base, gs, ascale, S, groups, out);
    } else {
        epilogue_b1_row_block_floating(meta, dg_base, gs, ascale, S, groups, out);
    }
}
#endif
typedef struct {
    int mode;
    const char *id;
    const char *name;
    const char *desc;
} epilogue_candidate_t;

static const epilogue_candidate_t CANDIDATES[] = {
    {0, "baseline_fp32", "Exact FP32 Baseline", "Current scalar FP32 multiply-add loop"},
    {3, "b1_row_ref", "Existing B1-Row (Reference)", "RSP 48-bit accumulator with per-row block exponent"},
    {10, "b1_q14_row", "B1-Q14-Row", "Per-row Q14 quantized scale and bias coefficients"},
    {11, "b1_q14_tile", "B1-Q14-Tile", "Per-8-row tile Q14 quantized scale and bias coefficients"}
};

int main(int argc, char **argv)
{
    printf("=================================================================\n");
    printf("  Tensor64 Phase B: Epilogue Q14 Quantization Evaluation Harness  \n");
    printf("  Model: Falcon-H1-Tiny-90M-Instruct (group-64 INT4)             \n");
    printf("=================================================================\n");

    static sd_t S_model;
    sd_t *s = &S_model;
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
    printf("\n--- Generating Bit-Exact Baseline (FP32) ---\n");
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
        printf("  [Prompt %u (%s)]: \"%s\"\n", p, PROMPT_LABELS[p], ctx.output_text);
    }

    /* Open JSON output */
    FILE *f_json = fopen("eval_outputs/epilogue_q14_sweep.json", "w");
    if (!f_json) {
        perror("fopen eval_outputs/epilogue_q14_sweep.json");
        return 1;
    }

    fprintf(f_json, "{\n  \"model\": \"Falcon-H1-Tiny-90M-Instruct\",\n");
    fprintf(f_json, "  \"task\": \"epilogue_q14_quant_sweep\",\n");
    fprintf(f_json, "  \"num_prompts\": %d,\n  \"tokens_per_prompt\": %d,\n", NUM_PROMPTS, TOKENS_PER_SEQ);
    fprintf(f_json, "  \"candidates\": [\n");

    int num_candidates = sizeof(CANDIDATES) / sizeof(CANDIDATES[0]);

    for (int ci = 1; ci < num_candidates; ++ci) {
        const epilogue_candidate_t *c = &CANDIDATES[ci];
        printf("\n>>> Evaluating [%s] %s...\n", c->id, c->name);
        s_active_epilogue_mode = c->mode;

        uint32_t total_tokens = 0, matching_tokens = 0;
        uint32_t golden_matching = 0;
        float total_rel_l2 = 0.0f, total_cosim = 0.0f;
        float global_max_abs_err = 0.0f;
        int first_diverge_token[NUM_PROMPTS];

        fprintf(f_json, "    {\n      \"id\": \"%s\",\n      \"name\": \"%s\",\n", c->id, c->name);
        fprintf(f_json, "      \"desc\": \"%s\",\n      \"prompts\": [\n", c->desc);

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
                    if (p == 1) golden_matching++;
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
            fprintf(f_json, "        {\n          \"prompt_id\": %u,\n          \"prompt_label\": \"%s\",\n", p, PROMPT_LABELS[p]);
            fprintf(f_json, "          \"token_agreement\": %.4f,\n          \"first_divergence_token\": %d,\n",
                    (float)match / TOKENS_PER_SEQ, first_diverge_token[p]);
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
        float golden_agreement = (float)golden_matching / TOKENS_PER_SEQ;
        float avg_rel_l2 = total_rel_l2 / total_tokens;
        float avg_cosim = total_cosim / total_tokens;

        fprintf(f_json, "      ],\n      \"summary\": {\n");
        fprintf(f_json, "        \"token_agreement\": %.4f,\n        \"golden_prompt_agreement\": %.4f,\n",
                avg_agreement, golden_agreement);
        fprintf(f_json, "        \"mean_rel_l2_error\": %.6f,\n        \"mean_cosine_sim\": %.6f,\n",
                avg_rel_l2, avg_cosim);
        fprintf(f_json, "        \"max_abs_error\": %.6f\n", global_max_abs_err);
        fprintf(f_json, "      }\n    }%s\n", ci + 1 < num_candidates ? "," : "");

        printf("  SUMMARY [%s]: Token Agreement=%5.2f%% (Golden Prompt: %5.1f%%), Mean Rel L2=%.6f, CosSim=%.6f, MaxAbsErr=%.6f\n",
               c->id, avg_agreement * 100.0f, golden_agreement * 100.0f, avg_rel_l2, avg_cosim, global_max_abs_err);
    }

    fprintf(f_json, "  ]\n}\n");
    fclose(f_json);
    printf("\nSuccessfully generated eval_outputs/epilogue_q14_sweep.json!\n");
    return 0;
}
