/* eval_epilogue_q14_long.c
 * Long-continuation evaluation harness for Tensor64 Epilogue Q14 Quantization (B1-Q14-Tile vs FP32 and B1-Row).
 * Runs for 64 generated tokens per prompt across the 8 benchmark prompts (512 tokens total per mode).
 * Tracks per-token position metrics (0 to 63):
 *   - Argmax token agreement with baseline
 *   - Hidden state relative L2 error and cosine similarity
 *   - Winner logit margin (best - second_best)
 *   - Error compounding / drift stability analysis
 * Saves structured results to eval_outputs/epilogue_q14_long_eval.json.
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
#define T64_SMOL_MAX_NEW 64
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
#define TOKENS_PER_SEQ 64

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
    char text[2048];
} baseline_record_t;

static baseline_record_t s_base[NUM_PROMPTS];

static float calc_max_abs_err(const float *a, const float *b, int n)
{
    float max_err = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = fabsf(a[i] - b[i]);
        if (e > max_err) max_err = e;
    }
    return max_err;
}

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

static inline int bf16_exponent(uint16_t bf)
{
    return (bf >> 7) & 0xFF;
}

/* Candidate B1-Q14-Tile: Per-8-row tile exponent and Q14 pre-multiply quantization */
static void epilogue_b1_q14_tile(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    for (uint32_t r0 = 0; r0 < S; r0 += 8) {
        int e_sc_tile = 0;
        int e_bi_tile = 0;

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

        for (int j = 0; j < 8; ++j) {
            float val = (float)acc_dot[j] * mult_s + (float)acc_bias[j] * mult_b;
            out[r0 + j] = val * ascale;
        }
    }
}

/* Existing B1-Row reference */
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

#if T64_EVAL_HOOKS
static void sd_eval_dispatch_epilogue(const uint32_t *meta, const uint16_t *dg_base,
    const int32_t *gs, float ascale, uint32_t S, uint32_t groups, float *out)
{
    if (s_active_epilogue_mode == 0) {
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
    {11, "b1_q14_tile", "B1-Q14-Tile", "Per-8-row tile Q14 quantized scale and bias coefficients"}
};

int main(int argc, char **argv)
{
    printf("=================================================================\n");
    printf("  Tensor64 Phase B: Epilogue Q14 Long-Continuation Evaluation    \n");
    printf("  Model: Falcon-H1-Tiny-90M-Instruct (64 tokens / prompt)        \n");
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
    printf("\n--- Generating 64-Token Bit-Exact Baseline (FP32) ---\n");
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
        printf("  [Prompt %u (%s)]: len=%u tokens\n", p, PROMPT_LABELS[p], TOKENS_PER_SEQ);
    }

    /* Open JSON output */
    FILE *f_json = fopen("eval_outputs/epilogue_q14_long_eval.json", "w");
    if (!f_json) {
        perror("fopen eval_outputs/epilogue_q14_long_eval.json");
        return 1;
    }

    fprintf(f_json, "{\n  \"model\": \"Falcon-H1-Tiny-90M-Instruct\",\n");
    fprintf(f_json, "  \"task\": \"epilogue_q14_long_continuation_eval\",\n");
    fprintf(f_json, "  \"num_prompts\": %d,\n  \"tokens_per_prompt\": %d,\n", NUM_PROMPTS, TOKENS_PER_SEQ);
    fprintf(f_json, "  \"candidates\": [\n");

    int num_candidates = sizeof(CANDIDATES) / sizeof(CANDIDATES[0]);

    for (int ci = 1; ci < num_candidates; ++ci) {
        const epilogue_candidate_t *c = &CANDIDATES[ci];
        printf("\n>>> Evaluating [%s] %s for 64 tokens...\n", c->id, c->name);
        s_active_epilogue_mode = c->mode;

        uint32_t total_tokens = 0, matching_tokens_24 = 0, matching_tokens_64 = 0;
        float total_rel_l2_24 = 0.0f, total_cosim_24 = 0.0f;
        float total_rel_l2_64 = 0.0f, total_cosim_64 = 0.0f;
        float global_max_abs_err = 0.0f;

        /* Per-token position tracking across 8 prompts */
        int pos_agreement[TOKENS_PER_SEQ] = {0};
        float pos_rel_l2_sum[TOKENS_PER_SEQ] = {0.0f};
        float pos_cosim_sum[TOKENS_PER_SEQ] = {0.0f};
        float pos_margin_diff_sum[TOKENS_PER_SEQ] = {0.0f};

        fprintf(f_json, "    {\n      \"id\": \"%s\",\n      \"name\": \"%s\",\n", c->id, c->name);
        fprintf(f_json, "      \"desc\": \"%s\",\n      \"prompts\": [\n", c->desc);

        for (uint32_t p = 0; p < NUM_PROMPTS; ++p) {
            ctx.prompt_id = p;
            ctx.max_new = TOKENS_PER_SEQ;
            ctx.num_generated = 0;
            ctx.output_text[0] = '\0';
            sd_generate(s, p);

            uint32_t match_24 = 0, match_64 = 0;
            float prompt_l2_24 = 0.0f, prompt_sim_24 = 0.0f;
            float prompt_l2_64 = 0.0f, prompt_sim_64 = 0.0f;
            float prompt_max_err = 0.0f;
            int first_diverge = -1;

            for (int t = 0; t < TOKENS_PER_SEQ; ++t) {
                bool matched = (ctx.generated_tokens[t] == s_base[p].tokens[t]);
                if (matched) {
                    if (t < 24) match_24++;
                    match_64++;
                    pos_agreement[t]++;
                } else if (first_diverge == -1) {
                    first_diverge = t;
                }

                float l2 = calc_rel_l2(ctx.h_hidden[t], s_base[p].h_hidden[t], SD_HID);
                float sim = calc_cosine(ctx.h_hidden[t], s_base[p].h_hidden[t], SD_HID);
                float merr = calc_max_abs_err(ctx.h_hidden[t], s_base[p].h_hidden[t], SD_HID);
                float mdiff = fabsf(ctx.margins[t] - s_base[p].margins[t]);

                pos_rel_l2_sum[t] += l2;
                pos_cosim_sum[t] += sim;
                pos_margin_diff_sum[t] += mdiff;

                if (t < 24) {
                    prompt_l2_24 += l2;
                    prompt_sim_24 += sim;
                }
                prompt_l2_64 += l2;
                prompt_sim_64 += sim;
                if (merr > prompt_max_err) prompt_max_err = merr;
                if (merr > global_max_abs_err) global_max_abs_err = merr;
            }

            total_rel_l2_24 += prompt_l2_24;
            total_cosim_24 += prompt_sim_24;
            total_rel_l2_64 += prompt_l2_64;
            total_cosim_64 += prompt_sim_64;
            matching_tokens_24 += match_24;
            matching_tokens_64 += match_64;

            char esc_text[2048];
            escape_json_str(ctx.output_text, esc_text, sizeof(esc_text));

            fprintf(f_json, "        {\n          \"prompt_id\": %u,\n          \"prompt_label\": \"%s\",\n", p, PROMPT_LABELS[p]);
            fprintf(f_json, "          \"token_agreement_24\": %.4f,\n          \"token_agreement_64\": %.4f,\n",
                    (float)match_24 / 24.0f, (float)match_64 / 64.0f);
            fprintf(f_json, "          \"first_divergence_token\": %d,\n", first_diverge);
            fprintf(f_json, "          \"mean_rel_l2_24\": %.6f,\n          \"mean_rel_l2_64\": %.6f,\n",
                    prompt_l2_24 / 24.0f, prompt_l2_64 / 64.0f);
            fprintf(f_json, "          \"mean_cosine_sim_64\": %.6f,\n", prompt_sim_64 / 64.0f);
            fprintf(f_json, "          \"max_abs_error\": %.6f,\n          \"text\": \"%s\"\n        }%s\n",
                    prompt_max_err, esc_text, p + 1 < NUM_PROMPTS ? "," : "");

            printf("  Prompt %u [%s]: Agr24=%5.1f%%, Agr64=%5.1f%%, FirstDiv=%2d, RelL2(64)=%.4f, CosSim(64)=%.4f\n",
                   p, PROMPT_LABELS[p], ((float)match_24 / 24.0f) * 100.0f, ((float)match_64 / 64.0f) * 100.0f,
                   first_diverge, prompt_l2_64 / 64.0f, prompt_sim_64 / 64.0f);
        }

        fprintf(f_json, "      ],\n      \"per_position_metrics\": [\n");
        for (int t = 0; t < TOKENS_PER_SEQ; ++t) {
            float agr_pct = (float)pos_agreement[t] / (float)NUM_PROMPTS;
            float mean_l2 = pos_rel_l2_sum[t] / (float)NUM_PROMPTS;
            float mean_sim = pos_cosim_sum[t] / (float)NUM_PROMPTS;
            float mean_mdiff = pos_margin_diff_sum[t] / (float)NUM_PROMPTS;
            fprintf(f_json, "        {\n          \"position\": %d,\n          \"token_agreement\": %.4f,\n          \"mean_rel_l2\": %.6f,\n          \"mean_cosine_sim\": %.6f,\n          \"mean_margin_diff\": %.6f\n        }%s\n",
                    t, agr_pct, mean_l2, mean_sim, mean_mdiff, t + 1 < TOKENS_PER_SEQ ? "," : "");
        }
        fprintf(f_json, "      ],\n      \"summary\": {\n");
        fprintf(f_json, "        \"token_agreement_24\": %.4f,\n        \"token_agreement_64\": %.4f,\n",
                (float)matching_tokens_24 / (NUM_PROMPTS * 24.0f), (float)matching_tokens_64 / (NUM_PROMPTS * 64.0f));
        fprintf(f_json, "        \"mean_rel_l2_24\": %.6f,\n        \"mean_rel_l2_64\": %.6f,\n",
                total_rel_l2_24 / (NUM_PROMPTS * 24.0f), total_rel_l2_64 / (NUM_PROMPTS * 64.0f));
        fprintf(f_json, "        \"mean_cosine_sim_64\": %.6f,\n", total_cosim_64 / (NUM_PROMPTS * 64.0f));
        fprintf(f_json, "        \"max_abs_error\": %.6f\n", global_max_abs_err);
        fprintf(f_json, "      }\n    }%s\n", ci + 1 < num_candidates ? "," : "");

        printf("  SUMMARY [%s]: Agr24=%5.2f%%, Agr64=%5.2f%%, RelL2(24)=%.6f, RelL2(64)=%.6f, CosSim(64)=%.6f, MaxAbsErr=%.6f\n",
               c->id, ((float)matching_tokens_24 / (NUM_PROMPTS * 24.0f)) * 100.0f,
               ((float)matching_tokens_64 / (NUM_PROMPTS * 64.0f)) * 100.0f,
               total_rel_l2_24 / (NUM_PROMPTS * 24.0f), total_rel_l2_64 / (NUM_PROMPTS * 64.0f),
               total_cosim_64 / (NUM_PROMPTS * 64.0f), global_max_abs_err);
    }

    fprintf(f_json, "  ]\n}\n");
    fclose(f_json);
    printf("\nSuccessfully generated eval_outputs/epilogue_q14_long_eval.json!\n");
    return 0;
}
