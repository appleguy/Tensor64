/* eval_shortlist_sweep.c
 * Standalone native simulation harness for Phase 1 Step 3:
 * Clustered Vocab Head Shortlist sweep on Falcon-H1-Tiny-90M-Instruct.
 * Evaluates 7 pinned slabs + K in {4, 6, 8, 13, 21, 25} unpinned slabs.
 * Uses data/falcon-h1-tiny-90m-g64-perm.t64f, data/falcon_vocab_centroids.bin, data/falcon_vocab_permutation.bin.
 * Dumps structured JSON telemetry to eval_outputs/head_shortlist_sweep.json.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>

#define T64_NATIVE_FALCON 1
#define T64_FALCON_INT16_MAMBA 1
#define T64_FALCON_BATCH_EPILOGUE 1
#define T64_FALCON_VOCAB_SHORTLIST 1
#define T64_EVAL_HOOKS 1
#define T64_SMOL_MAX_NEW 24
#define T64_SMOL_PROMPT_TRUNC 64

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
    uint32_t tokens[TOKENS_PER_SEQ];
    float winner_logits[TOKENS_PER_SEQ];
    float runnerup_logits[TOKENS_PER_SEQ];
    float margins[TOKENS_PER_SEQ];
    float h_hidden[TOKENS_PER_SEQ][SD_HID];
    char text[1024];
} baseline_ref_t;

static baseline_ref_t s_baseline[NUM_PROMPTS];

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

int main(int argc, char **argv)
{
    printf("=================================================================\n");
    printf("  Tensor64 Phase 1 Clustered Vocab Head Shortlist Sweep          \n");
    printf("  Model: Falcon-H1-Tiny-90M-Instruct (Permuted Pack T64FHM01)    \n");
    printf("=================================================================\n");

    /* Point to permuted pack */
    setenv("T64_PACK", "../../data/falcon-h1-tiny-90m-g64-perm.t64f", 1);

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
    if (!sd_init_centroids(s)) {
        fprintf(stderr, "Failed to initialize centroids and permutation tables\n");
        return 1;
    }
    printf("Loaded centroids and permutation tables (perm=%p, inv_perm=%p)\n",
           (void *)s->perm, (void *)s->inv_perm);

    /* 1. Run K=25 (full 32 slabs) as the unpinned reference baseline */
    printf("\nEstablishing permuted full-head reference baseline (K=25: 7 pinned + 25 unpinned)...\n");
    setenv("T64_VOCAB_K", "25", 1);
    for (uint32_t p = 0; p < NUM_PROMPTS; ++p) {
        sd_eval_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        run_prompt_eval(s, p, &ctx);
        memcpy(s_baseline[p].tokens, ctx.generated_tokens, sizeof(uint32_t) * TOKENS_PER_SEQ);
        memcpy(s_baseline[p].winner_logits, ctx.winner_logits, sizeof(float) * TOKENS_PER_SEQ);
        memcpy(s_baseline[p].runnerup_logits, ctx.runnerup_logits, sizeof(float) * TOKENS_PER_SEQ);
        memcpy(s_baseline[p].margins, ctx.margins, sizeof(float) * TOKENS_PER_SEQ);
        memcpy(s_baseline[p].h_hidden, ctx.h_hidden, sizeof(float) * TOKENS_PER_SEQ * SD_HID);
        strncpy(s_baseline[p].text, ctx.output_text, sizeof(s_baseline[p].text) - 1);
        printf("  Prompt %u [%s]: \"%s\"\n", p, PROMPT_LABELS[p], ctx.output_text);
    }

    /* 2. Sweep K in {4, 6, 8, 13, 21, 25} */
    int k_values[] = {4, 6, 8, 13, 21, 25};
    int num_k = sizeof(k_values) / sizeof(k_values[0]);

    FILE *f_json = fopen("eval_outputs/head_shortlist_sweep.json", "w");
    if (!f_json) { perror("fopen head_shortlist_sweep.json"); return 1; }
    fprintf(f_json, "{\n  \"sweep\": \"clustered_vocab_head_shortlist\",\n");
    fprintf(f_json, "  \"pinned_slabs\": 7,\n  \"pinned_zipf_frequency_mass\": 0.8098,\n  \"results\": [\n");

    for (int ki = 0; ki < num_k; ++ki) {
        int K = k_values[ki];
        char k_str[16];
        snprintf(k_str, sizeof(k_str), "%d", K);
        setenv("T64_VOCAB_K", k_str, 1);

        uint32_t total_slabs_evaluated = 7 + K;
        uint32_t slabs_skipped = 32 - total_slabs_evaluated;
        uint32_t bytes_skipped = slabs_skipped * 294912;

        uint32_t total_tokens = 0, matching_tokens = 0;
        float total_rel_l2 = 0.0f, total_cosim = 0.0f;
        float total_missed_margin = 0.0f;
        uint32_t missed_count = 0;

        fprintf(f_json, "    {\n      \"K\": %d,\n      \"total_slabs_evaluated\": %u,\n", K, total_slabs_evaluated);
        fprintf(f_json, "      \"slabs_skipped\": %u,\n      \"bytes_skipped_per_token\": %u,\n", slabs_skipped, bytes_skipped);
        fprintf(f_json, "      \"prompts\": [\n");

        for (uint32_t p = 0; p < NUM_PROMPTS; ++p) {
            sd_eval_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            run_prompt_eval(s, p, &ctx);

            uint32_t prompt_match = 0;
            float prompt_l2 = 0.0f, prompt_sim = 0.0f;
            for (int t = 0; t < TOKENS_PER_SEQ; ++t) {
                if (ctx.generated_tokens[t] == s_baseline[p].tokens[t]) {
                    prompt_match++;
                    matching_tokens++;
                } else {
                    missed_count++;
                    float missed_margin = s_baseline[p].winner_logits[t] - ctx.winner_logits[t];
                    if (missed_margin > 0.0f) total_missed_margin += missed_margin;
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

        float argmax_recall = (float)matching_tokens / total_tokens;
        float avg_rel_l2 = total_rel_l2 / total_tokens;
        float avg_cosim = total_cosim / total_tokens;
        float avg_missed_margin = missed_count > 0 ? total_missed_margin / missed_count : 0.0f;

        fprintf(f_json, "      ],\n      \"summary\": {\n");
        fprintf(f_json, "        \"argmax_recall\": %.4f,\n        \"mean_missed_winner_margin\": %.4f,\n",
                argmax_recall, avg_missed_margin);
        fprintf(f_json, "        \"mean_rel_l2_error\": %.4f,\n        \"mean_cosine_sim\": %.4f\n      }\n    }%s\n",
                avg_rel_l2, avg_cosim, ki + 1 < num_k ? "," : "");

        printf("  Shortlist K=%-2d (eval %2u slabs / skip %2u slabs): Recall=%5.2f%%, Mean Missed Margin=%.3f | Skipped=%.2f MB/tok\n",
               K, total_slabs_evaluated, slabs_skipped, argmax_recall * 100.0f, avg_missed_margin, bytes_skipped / (1024.0f * 1024.0f));
    }

    fprintf(f_json, "  ]\n}\n");
    fclose(f_json);
    printf("Saved shortlist sweep results to eval_outputs/head_shortlist_sweep.json\n");
    return 0;
}
