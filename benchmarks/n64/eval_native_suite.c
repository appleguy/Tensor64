/* eval_native_suite.c
 * Standalone native simulation harness for Phase 1 lossy co-design sweeps on Falcon-H1-Tiny-90M.
 * Evaluates:
 * 1. Reusable native evaluation set (8 prompts across multiple task domains).
 * 2. FFN Oracle and Deployable group sparsity sweeps (0%, 25%, 41.7%, 50%, 58.3%).
 * 3. Clustered vocab head shortlist sweeps (7 pinned + K in {4, 6, 8, 13, 21, 25} unpinned).
 * 4. Nonlinear approximation sweeps (SiLU, softmax exp, Mamba softplus/decay).
 * 5. Static middle layer removal sweeps (individual layers and pairs).
 * Dumps structured JSON telemetry to eval_outputs/.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>

#define T64_NATIVE_FALCON 1
#define T64_FALCON_INT16_MAMBA 1
#define T64_FALCON_BATCH_EPILOGUE 1
#define T64_EVAL_HOOKS 1
#define T64_SMOL_MAX_NEW 24
#define T64_SMOL_PROMPT_TRUNC 64

/* Include falcon_decoder.c as single compilation unit */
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

/* Baseline telemetry storage */
typedef struct {
    uint32_t prompt_id;
    const char *label;
    const char *domain;
    uint32_t tokens[TOKENS_PER_SEQ];
    float winner_logits[TOKENS_PER_SEQ];
    float runnerup_logits[TOKENS_PER_SEQ];
    uint32_t runnerup_tokens[TOKENS_PER_SEQ];
    float margins[TOKENS_PER_SEQ];
    float h_hidden[TOKENS_PER_SEQ][SD_HID];
    char text[1024];
} prompt_baseline_t;

static prompt_baseline_t s_baseline[NUM_PROMPTS];

/* Math helpers */
static float calc_l2_norm(const float *v, int n)
{
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += v[i] * v[i];
    return sqrtf(sum);
}

static float calc_rel_l2_diff(const float *a, const float *b, int n)
{
    float diff_sq = 0.0f, base_sq = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = a[i] - b[i];
        diff_sq += d * d;
        base_sq += b[i] * b[i];
    }
    float norm_base = sqrtf(base_sq);
    return norm_base > 1e-9f ? sqrtf(diff_sq) / norm_base : 0.0f;
}

static float calc_cosine_sim(const float *a, const float *b, int n)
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

/* Run one prompt evaluation with given ctx */
static void run_prompt_eval(sd_t *s, uint32_t prompt_id, sd_eval_ctx_t *ctx)
{
    ctx->prompt_id = prompt_id;
    ctx->max_new = TOKENS_PER_SEQ;
    ctx->num_generated = 0;
    ctx->output_text[0] = '\0';
    s_eval_ctx = ctx;

    bool ok = sd_generate(s, prompt_id);
    if (!ok) {
        fprintf(stderr, "Error: sd_generate failed for prompt %u\n", prompt_id);
    }
}

/* Phase 1 Step 1: Run and dump baseline */
static void run_step1_baseline(sd_t *s)
{
    printf("\n=== Running Phase 1 Step 1: Reusable Native Evaluation Baseline ===\n");
    sd_eval_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.ffn_mode = 0;
    ctx.ffn_zero_groups = 0;

    FILE *f_json = fopen("eval_outputs/baseline_native.json", "w");
    if (!f_json) {
        perror("fopen eval_outputs/baseline_native.json");
        return;
    }

    fprintf(f_json, "{\n  \"model\": \"Falcon-H1-Tiny-90M-Instruct\",\n");
    fprintf(f_json, "  \"mode\": \"dense_baseline\",\n  \"num_prompts\": %d,\n  \"prompts\": [\n", NUM_PROMPTS);

    for (uint32_t p = 0; p < NUM_PROMPTS; ++p) {
        run_prompt_eval(s, p, &ctx);

        s_baseline[p].prompt_id = p;
        s_baseline[p].label = PROMPT_LABELS[p];
        s_baseline[p].domain = PROMPT_DOMAINS[p];
        memcpy(s_baseline[p].tokens, ctx.generated_tokens, sizeof(uint32_t) * TOKENS_PER_SEQ);
        memcpy(s_baseline[p].winner_logits, ctx.winner_logits, sizeof(float) * TOKENS_PER_SEQ);
        memcpy(s_baseline[p].runnerup_logits, ctx.runnerup_logits, sizeof(float) * TOKENS_PER_SEQ);
        memcpy(s_baseline[p].runnerup_tokens, ctx.runnerup_tokens, sizeof(uint32_t) * TOKENS_PER_SEQ);
        memcpy(s_baseline[p].margins, ctx.margins, sizeof(float) * TOKENS_PER_SEQ);
        memcpy(s_baseline[p].h_hidden, ctx.h_hidden, sizeof(float) * TOKENS_PER_SEQ * SD_HID);
        strncpy(s_baseline[p].text, ctx.output_text, sizeof(s_baseline[p].text) - 1);

        printf("  Prompt %u [%s]: \"%s\"\n", p, PROMPT_LABELS[p], ctx.output_text);

        char esc_label[256], esc_text[2048];
        escape_json_str(PROMPT_LABELS[p], esc_label, sizeof(esc_label));
        escape_json_str(ctx.output_text, esc_text, sizeof(esc_text));

        fprintf(f_json, "    {\n      \"prompt_id\": %u,\n      \"label\": \"%s\",\n      \"domain\": \"%s\",\n",
                p, esc_label, PROMPT_DOMAINS[p]);
        fprintf(f_json, "      \"text\": \"%s\",\n      \"tokens\": [", esc_text);
        for (int i = 0; i < TOKENS_PER_SEQ; ++i) fprintf(f_json, "%u%s", ctx.generated_tokens[i], i + 1 < TOKENS_PER_SEQ ? ", " : "");
        fprintf(f_json, "],\n      \"winner_logits\": [");
        for (int i = 0; i < TOKENS_PER_SEQ; ++i) fprintf(f_json, "%.4f%s", ctx.winner_logits[i], i + 1 < TOKENS_PER_SEQ ? ", " : "");
        fprintf(f_json, "],\n      \"runnerup_logits\": [");
        for (int i = 0; i < TOKENS_PER_SEQ; ++i) fprintf(f_json, "%.4f%s", ctx.runnerup_logits[i], i + 1 < TOKENS_PER_SEQ ? ", " : "");
        fprintf(f_json, "],\n      \"margins\": [");
        for (int i = 0; i < TOKENS_PER_SEQ; ++i) fprintf(f_json, "%.4f%s", ctx.margins[i], i + 1 < TOKENS_PER_SEQ ? ", " : "");
        fprintf(f_json, "]\n    }%s\n", p + 1 < NUM_PROMPTS ? "," : "");
    }

    fprintf(f_json, "  ]\n}\n");
    fclose(f_json);
    printf("Saved baseline telemetry to eval_outputs/baseline_native.json\n");
}

/* Phase 1 Step 2: FFN Sweeps */
static void run_step2_ffn_sweep(sd_t *s, bool is_deployable)
{
    const char *name = is_deployable ? "Deployable GATE Score" : "Oracle Energy";
    const char *out_file = is_deployable ? "eval_outputs/ffn_deployable_sweep.json" : "eval_outputs/ffn_oracle_sweep.json";
    printf("\n=== Running Phase 1 Step 2: FFN %s Sweep ===\n", name);

    int zero_counts[] = {0, 3, 5, 6, 7};
    float fractions[] = {0.0f, 0.25f, 0.4167f, 0.50f, 0.5833f};
    int num_settings = sizeof(zero_counts) / sizeof(zero_counts[0]);
    int start_idx = is_deployable ? 1 : 0; /* deployable sweep tests 3, 5, 6, 7 */

    FILE *f_json = fopen(out_file, "w");
    if (!f_json) { perror("fopen ffn sweep"); return; }
    fprintf(f_json, "{\n  \"sweep\": \"%s\",\n  \"results\": [\n", name);

    for (int si = start_idx; si < num_settings; ++si) {
        int M = zero_counts[si];
        float frac = fractions[si];
        sd_eval_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.ffn_mode = is_deployable ? 2 : 1;
        ctx.ffn_zero_groups = M;

        uint32_t total_tokens = 0, matching_tokens = 0;
        float total_rel_l2 = 0.0f, total_cosim = 0.0f;

        fprintf(f_json, "    {\n      \"zero_groups\": %d,\n      \"fraction_zeroed\": %.4f,\n", M, frac);
        fprintf(f_json, "      \"skipped_macs_per_token\": %u,\n      \"skipped_bytes_per_token\": %u,\n",
                (uint32_t)(M * 24 * 65536), (uint32_t)(M * 24 * 36864));
        fprintf(f_json, "      \"prompts\": [\n");

        for (uint32_t p = 0; p < NUM_PROMPTS; ++p) {
            run_prompt_eval(s, p, &ctx);

            uint32_t prompt_match = 0;
            float prompt_l2 = 0.0f, prompt_sim = 0.0f;
            for (int t = 0; t < TOKENS_PER_SEQ; ++t) {
                if (ctx.generated_tokens[t] == s_baseline[p].tokens[t]) {
                    prompt_match++;
                    matching_tokens++;
                }
                total_tokens++;
                prompt_l2 += calc_rel_l2_diff(ctx.h_hidden[t], s_baseline[p].h_hidden[t], SD_HID);
                prompt_sim += calc_cosine_sim(ctx.h_hidden[t], s_baseline[p].h_hidden[t], SD_HID);
            }
            total_rel_l2 += prompt_l2;
            total_cosim += prompt_sim;

            char esc_text[2048];
            escape_json_str(ctx.output_text, esc_text, sizeof(esc_text));
            fprintf(f_json, "        {\n          \"prompt_id\": %u,\n          \"token_agreement\": %.4f,\n",
                    p, (float)prompt_match / TOKENS_PER_SEQ);
            fprintf(f_json, "          \"rel_l2_error\": %.4f,\n          \"cosine_sim\": %.4f,\n",
                    prompt_l2 / TOKENS_PER_SEQ, prompt_sim / TOKENS_PER_SEQ);
            fprintf(f_json, "          \"text\": \"%s\"\n        }%s\n",
                    esc_text, p + 1 < NUM_PROMPTS ? "," : "");
        }

        float avg_agreement = (float)matching_tokens / total_tokens;
        float avg_rel_l2 = total_rel_l2 / total_tokens;
        float avg_cosim = total_cosim / total_tokens;

        fprintf(f_json, "      ],\n      \"summary\": {\n");
        fprintf(f_json, "        \"token_agreement\": %.4f,\n        \"mean_rel_l2_error\": %.4f,\n        \"mean_cosine_sim\": %.4f,\n",
                avg_agreement, avg_rel_l2, avg_cosim);
        fprintf(f_json, "        \"active_group_histogram\": [");
        for (int g = 0; g < 12; ++g) fprintf(f_json, "%u%s", ctx.ffn_group_hist[g], g + 1 < 12 ? ", " : "");
        fprintf(f_json, "]\n      }\n    }%s\n", si + 1 < num_settings ? "," : "");

        printf("  Zero %d groups (%.1f%%): Token Agreement=%.2f%%, Rel L2 Err=%.4f, CosSim=%.4f | Skipped=%.2f MB/token\n",
               M, frac * 100.0f, avg_agreement * 100.0f, avg_rel_l2, avg_cosim, (M * 24 * 36864.0f) / (1024.0f * 1024.0f));
    }

    fprintf(f_json, "  ]\n}\n");
    fclose(f_json);
    printf("Saved %s results to %s\n", name, out_file);
}

/* Phase 1 Step 4: Nonlinear Approximations Sweep */
static void run_step4_nonlinear_sweep(sd_t *s)
{
    printf("\n=== Running Phase 1 Step 4: Nonlinear Approximations Sweep ===\n");

    /* 1. Measure raw mathematical function errors over 10,000 grid points */
    float silu_lut_max_err = 0.0f, silu_lut_sum_err = 0.0f;
    float silu_poly_max_err = 0.0f, silu_poly_sum_err = 0.0f;
    for (int i = 0; i < 10000; ++i) {
        float x = -10.0f + (float)i * (20.0f / 9999.0f);
        float exact = x >= 0.0f ? x / (1.0f + expf(-x)) : x * expf(x) / (1.0f + expf(x));
        float lut_val = sd_eval_silu_lut(x);
        float poly_val = sd_eval_silu_poly(x);
        float e_lut = fabsf(lut_val - exact);
        float e_poly = fabsf(poly_val - exact);
        if (e_lut > silu_lut_max_err) silu_lut_max_err = e_lut;
        silu_lut_sum_err += e_lut * e_lut;
        if (e_poly > silu_poly_max_err) silu_poly_max_err = e_poly;
        silu_poly_sum_err += e_poly * e_poly;
    }
    float silu_lut_rms = sqrtf(silu_lut_sum_err / 10000.0f);
    float silu_poly_rms = sqrtf(silu_poly_sum_err / 10000.0f);

    float exp_lut_max_err = 0.0f, exp_lut_sum_err = 0.0f;
    float exp_poly_max_err = 0.0f, exp_poly_sum_err = 0.0f;
    for (int i = 0; i < 10000; ++i) {
        float x = -16.0f + (float)i * (16.0f / 9999.0f);
        float exact = expf(x);
        float lut_val = sd_eval_exp_lut(x);
        float poly_val = sd_eval_exp_poly(x);
        float e_lut = fabsf(lut_val - exact);
        float e_poly = fabsf(poly_val - exact);
        if (e_lut > exp_lut_max_err) exp_lut_max_err = e_lut;
        exp_lut_sum_err += e_lut * e_lut;
        if (e_poly > exp_poly_max_err) exp_poly_max_err = e_poly;
        exp_poly_sum_err += e_poly * e_poly;
    }
    float exp_lut_rms = sqrtf(exp_lut_sum_err / 10000.0f);
    float exp_poly_rms = sqrtf(exp_poly_sum_err / 10000.0f);

    float sp_poly_max_err = 0.0f, sp_poly_sum_err = 0.0f;
    for (int i = 0; i < 10000; ++i) {
        float x = -8.0f + (float)i * (16.0f / 9999.0f);
        float exact = x > 20.0f ? x : log1pf(expf(x));
        float poly_val = sd_eval_softplus_poly(x);
        float e = fabsf(poly_val - exact);
        if (e > sp_poly_max_err) sp_poly_max_err = e;
        sp_poly_sum_err += e * e;
    }
    float sp_poly_rms = sqrtf(sp_poly_sum_err / 10000.0f);

    printf("  Function Errors:\n");
    printf("    SiLU LUT (256):       max=%.6f, rms=%.6f\n", silu_lut_max_err, silu_lut_rms);
    printf("    SiLU Poly (cubic):    max=%.6f, rms=%.6f\n", silu_poly_max_err, silu_poly_rms);
    printf("    Exp LUT (128):        max=%.6f, rms=%.6f\n", exp_lut_max_err, exp_lut_rms);
    printf("    Exp Poly (deg-4):     max=%.6f, rms=%.6f\n", exp_poly_max_err, exp_poly_rms);
    printf("    Softplus Poly:        max=%.6f, rms=%.6f\n", sp_poly_max_err, sp_poly_rms);

    /* 2. End-to-end model evaluation */
    typedef struct {
        const char *name;
        int silu_mode;
        int exp_mode;
        int softplus_mode;
        float max_func_err;
        float rms_func_err;
    } nonlin_test_t;

    nonlin_test_t tests[] = {
        {"silu_lut_256", 1, 0, 0, silu_lut_max_err, silu_lut_rms},
        {"silu_poly_cubic", 2, 0, 0, silu_poly_max_err, silu_poly_rms},
        {"softmax_exp_lut_128", 0, 1, 0, exp_lut_max_err, exp_lut_rms},
        {"softmax_exp_poly", 0, 2, 0, exp_poly_max_err, exp_poly_rms},
        {"mamba_softplus_poly", 0, 0, 1, sp_poly_max_err, sp_poly_rms}
    };
    int num_tests = sizeof(tests) / sizeof(tests[0]);

    FILE *f_json = fopen("eval_outputs/nonlinear_sweep.json", "w");
    if (!f_json) { perror("fopen eval_outputs/nonlinear_sweep.json"); return; }
    fprintf(f_json, "{\n  \"sweep\": \"nonlinear_approximations\",\n  \"results\": [\n");

    for (int ti = 0; ti < num_tests; ++ti) {
        nonlin_test_t *tst = &tests[ti];
        sd_eval_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.silu_approx_mode = tst->silu_mode;
        ctx.exp_approx_mode = tst->exp_mode;
        ctx.softplus_approx_mode = tst->softplus_mode;

        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);

        uint32_t total_tokens = 0, matching_tokens = 0;
        float total_rel_l2 = 0.0f, total_cosim = 0.0f;

        fprintf(f_json, "    {\n      \"name\": \"%s\",\n      \"max_function_error\": %.6f,\n      \"rms_function_error\": %.6f,\n",
                tst->name, tst->max_func_err, tst->rms_func_err);
        fprintf(f_json, "      \"prompts\": [\n");

        for (uint32_t p = 0; p < NUM_PROMPTS; ++p) {
            run_prompt_eval(s, p, &ctx);

            uint32_t prompt_match = 0;
            float prompt_l2 = 0.0f, prompt_sim = 0.0f;
            for (int t = 0; t < TOKENS_PER_SEQ; ++t) {
                if (ctx.generated_tokens[t] == s_baseline[p].tokens[t]) {
                    prompt_match++;
                    matching_tokens++;
                }
                total_tokens++;
                prompt_l2 += calc_rel_l2_diff(ctx.h_hidden[t], s_baseline[p].h_hidden[t], SD_HID);
                prompt_sim += calc_cosine_sim(ctx.h_hidden[t], s_baseline[p].h_hidden[t], SD_HID);
            }
            total_rel_l2 += prompt_l2;
            total_cosim += prompt_sim;

            char esc_text[2048];
            escape_json_str(ctx.output_text, esc_text, sizeof(esc_text));
            fprintf(f_json, "        {\n          \"prompt_id\": %u,\n          \"token_agreement\": %.4f,\n",
                    p, (float)prompt_match / TOKENS_PER_SEQ);
            fprintf(f_json, "          \"rel_l2_error\": %.4f,\n          \"cosine_sim\": %.4f,\n",
                    prompt_l2 / TOKENS_PER_SEQ, prompt_sim / TOKENS_PER_SEQ);
            fprintf(f_json, "          \"text\": \"%s\"\n        }%s\n",
                    esc_text, p + 1 < NUM_PROMPTS ? "," : "");
        }

        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double elapsed_sec = (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
        double ms_per_token = (elapsed_sec * 1000.0) / total_tokens;

        float avg_agreement = (float)matching_tokens / total_tokens;
        float avg_rel_l2 = total_rel_l2 / total_tokens;
        float avg_cosim = total_cosim / total_tokens;

        fprintf(f_json, "      ],\n      \"summary\": {\n");
        fprintf(f_json, "        \"token_agreement\": %.4f,\n        \"mean_rel_l2_error\": %.4f,\n        \"mean_cosine_sim\": %.4f,\n",
                avg_agreement, avg_rel_l2, avg_cosim);
        fprintf(f_json, "        \"ms_per_token\": %.4f\n      }\n    }%s\n",
                ms_per_token, ti + 1 < num_tests ? "," : "");

        printf("  Approximation '%-20s': Token Agreement=%5.2f%%, Rel L2 Err=%.4f, CosSim=%.4f | %.3f ms/tok\n",
               tst->name, avg_agreement * 100.0f, avg_rel_l2, avg_cosim, ms_per_token);
    }

    fprintf(f_json, "  ]\n}\n");
    fclose(f_json);
    printf("Saved nonlinear results to eval_outputs/nonlinear_sweep.json\n");
}

/* Phase 1 Step 5: Static Middle Layer Removal Sweep */
static void run_step5_layer_removal_sweep(sd_t *s)
{
    printf("\n=== Running Phase 1 Step 5: Static Middle Layer Removal Sweep ===\n");

    typedef struct {
        const char *desc;
        uint32_t mask;
        int num_removed;
    } layer_ablation_t;

    layer_ablation_t ablations[] = {
        {"drop_L10", (1u << 10), 1},
        {"drop_L11", (1u << 11), 1},
        {"drop_L12", (1u << 12), 1},
        {"drop_L13", (1u << 13), 1},
        {"drop_L14", (1u << 14), 1},
        {"drop_L15", (1u << 15), 1},
        {"drop_L11_L12", (1u << 11) | (1u << 12), 2},
        {"drop_L12_L13", (1u << 12) | (1u << 13), 2},
        {"drop_L13_L14", (1u << 13) | (1u << 14), 2}
    };
    int num_abl = sizeof(ablations) / sizeof(ablations[0]);

    FILE *f_json = fopen("eval_outputs/layer_removal_sweep.json", "w");
    if (!f_json) { perror("fopen layer_removal_sweep"); return; }
    fprintf(f_json, "{\n  \"sweep\": \"static_middle_layer_removal\",\n  \"results\": [\n");

    for (int ai = 0; ai < num_abl; ++ai) {
        layer_ablation_t *abl = &ablations[ai];
        sd_eval_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.layer_skip_mask = abl->mask;

        uint32_t total_tokens = 0, matching_tokens = 0;
        float total_rel_l2 = 0.0f, total_cosim = 0.0f;

        fprintf(f_json, "    {\n      \"experiment\": \"%s\",\n      \"layers_removed\": %d,\n",
                abl->desc, abl->num_removed);
        fprintf(f_json, "      \"compute_reduction_pct\": %.2f,\n      \"dma_saved_mb_per_token\": %.2f,\n",
                (abl->num_removed / 24.0f) * 100.0f, abl->num_removed * 2.05f);
        fprintf(f_json, "      \"prompts\": [\n");

        for (uint32_t p = 0; p < NUM_PROMPTS; ++p) {
            run_prompt_eval(s, p, &ctx);

            uint32_t prompt_match = 0;
            float prompt_l2 = 0.0f, prompt_sim = 0.0f;
            for (int t = 0; t < TOKENS_PER_SEQ; ++t) {
                if (ctx.generated_tokens[t] == s_baseline[p].tokens[t]) {
                    prompt_match++;
                    matching_tokens++;
                }
                total_tokens++;
                prompt_l2 += calc_rel_l2_diff(ctx.h_hidden[t], s_baseline[p].h_hidden[t], SD_HID);
                prompt_sim += calc_cosine_sim(ctx.h_hidden[t], s_baseline[p].h_hidden[t], SD_HID);
            }
            total_rel_l2 += prompt_l2;
            total_cosim += prompt_sim;

            char esc_text[2048];
            escape_json_str(ctx.output_text, esc_text, sizeof(esc_text));
            fprintf(f_json, "        {\n          \"prompt_id\": %u,\n          \"token_agreement\": %.4f,\n",
                    p, (float)prompt_match / TOKENS_PER_SEQ);
            fprintf(f_json, "          \"rel_l2_error\": %.4f,\n          \"cosine_sim\": %.4f,\n",
                    prompt_l2 / TOKENS_PER_SEQ, prompt_sim / TOKENS_PER_SEQ);
            fprintf(f_json, "          \"text\": \"%s\"\n        }%s\n",
                    esc_text, p + 1 < NUM_PROMPTS ? "," : "");
        }

        float avg_agreement = (float)matching_tokens / total_tokens;
        float avg_rel_l2 = total_rel_l2 / total_tokens;
        float avg_cosim = total_cosim / total_tokens;

        fprintf(f_json, "      ],\n      \"summary\": {\n");
        fprintf(f_json, "        \"token_agreement\": %.4f,\n        \"mean_rel_l2_error\": %.4f,\n        \"mean_cosine_sim\": %.4f\n",
                avg_agreement, avg_rel_l2, avg_cosim);
        fprintf(f_json, "      }\n    }%s\n", ai + 1 < num_abl ? "," : "");

        printf("  Ablation '%-14s' (%d layers): Token Agreement=%5.2f%%, Rel L2 Err=%.4f, CosSim=%.4f | Saved=%.2f MB/tok\n",
               abl->desc, abl->num_removed, avg_agreement * 100.0f, avg_rel_l2, avg_cosim, abl->num_removed * 2.05f);
    }

    fprintf(f_json, "  ]\n}\n");
    fclose(f_json);
    printf("Saved layer removal results to eval_outputs/layer_removal_sweep.json\n");
}

int main(int argc, char **argv)
{
    printf("=================================================================\n");
    printf("  Tensor64 Phase 1 Native Lossy Co-Design Evaluation Testbed     \n");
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

    /* Precompute Frobenius norms of DOWN projection groups */
    printf("Precomputing Frobenius norms of DOWN projection groups...\n");
    sd_eval_compute_down_norms(s);

    /* Run Step 1: Baseline */
    run_step1_baseline(s);

    /* Run Step 2: FFN Oracle and Deployable Sweeps */
    run_step2_ffn_sweep(s, false); /* Oracle */
    run_step2_ffn_sweep(s, true);  /* Deployable */

    /* Run Step 4: Nonlinear Approximations Sweep */
    run_step4_nonlinear_sweep(s);

    /* Run Step 5: Static Middle Layer Removal Sweep */
    run_step5_layer_removal_sweep(s);

    printf("\nPhase 1 Native sweeps 1, 2, 4, 5 complete.\n");
    return 0;
}
