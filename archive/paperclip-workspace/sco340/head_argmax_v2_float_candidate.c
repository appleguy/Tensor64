#include "t64_kernels.h"
#include <math.h>
#include <stdlib.h>

uint32_t t64_argmax_q6(const int32_t *scores, unsigned count) {
    if (scores == NULL || count == 0) return UINT32_MAX;
    uint32_t best_id = 0;
    int32_t best = scores[0];
    for (unsigned i = 1; i < count; i++) {
        if (scores[i] > best) {
            best = scores[i];
            best_id = i;
        }
    }
    return best_id;
}

t64_status t64_head_stage_a(const t64_mat *head_a, const t64_quant *q,
                            float *out_f32, unsigned out_count) {
    if (head_a == NULL || q == NULL || out_f32 == NULL || out_count < head_a->rows
            || !isfinite(q->scale) || q->scale <= 0.0f)
        return T64_STATUS_ARGUMENT;
    if ((size_t)head_a->rows > SIZE_MAX / sizeof(int32_t)) return T64_STATUS_ALLOCATION;
    int32_t *scores = (int32_t *)malloc((size_t)head_a->rows * sizeof(*scores));
    if (scores == NULL) return T64_STATUS_ALLOCATION;
    t64_status status = t64_gemv_i4_q6_checked(head_a, q, scores);
    if (status == T64_STATUS_OK) {
        for (unsigned r = 0; r < head_a->rows; r++) {
            if (!t64_q6_epilogue(scores[r], q->scale, &out_f32[r])) {
                status = T64_STATUS_NONFINITE;
                break;
            }
        }
    }
    free(scores);
    return status;
}

t64_status t64_head_stage_b(const t64_mat *emb, const t64_quant *q,
                            float *out_logits, unsigned vocab_size,
                            uint32_t *out_token) {
    if (out_token != NULL) *out_token = UINT32_MAX;
    if (emb == NULL || q == NULL || vocab_size == 0 || out_token == NULL
            || emb->rows != vocab_size || !isfinite(q->scale) || q->scale <= 0.0f)
        return T64_STATUS_ARGUMENT;
    if ((size_t)vocab_size > SIZE_MAX / sizeof(int32_t)) return T64_STATUS_ALLOCATION;
    int32_t *scores = (int32_t *)malloc((size_t)vocab_size * sizeof(*scores));
    if (scores == NULL) return T64_STATUS_ALLOCATION;
    /* Validate every integer score before producing logits or a token ID. */
    t64_status status = t64_gemv_i4_q6_checked(emb, q, scores);
    /* Validate both modes before publishing any logits or token. */
    if (status == T64_STATUS_OK) {
        for (unsigned r = 0; r < vocab_size; r++) {
            float value;
            if (!t64_q6_epilogue(scores[r], q->scale, &value)) {
                status = T64_STATUS_NONFINITE;
                break;
            }
        }
    }
    if (status == T64_STATUS_OK && out_logits != NULL) {
        for (unsigned r = 0; r < vocab_size; r++)
            (void)t64_q6_epilogue(scores[r], q->scale, &out_logits[r]);
    }
    /* Greedy selection is over the same rounded FP32 logits exposed to callers.
       Strict greater-than resolves equal values, including signed zero, to the
       lowest token ID. The preceding pass has rejected all nonfinite values. */
    if (status == T64_STATUS_OK) {
        float best;
        (void)t64_q6_epilogue(scores[0], q->scale, &best);
        uint32_t best_id = 0;
        for (unsigned r = 1; r < vocab_size; r++) {
            float value;
            (void)t64_q6_epilogue(scores[r], q->scale, &value);
            if (value > best) { best = value; best_id = r; }
        }
        *out_token = best_id;
    }
    free(scores);
    return status;
}

int t64_head_argmax(const t64_mat *emb, const t64_quant *q,
                    float *out_logits, unsigned vocab_size) {
    uint32_t token = UINT32_MAX;
    if (t64_head_stage_b(emb, q, out_logits, vocab_size, &token) != T64_STATUS_OK
            || token > INT32_MAX) return -1;
    return (int)token;
}
