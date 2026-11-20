/* Reusable rank-128 head for the pinned e2e backend. Caller supplies the
 * final-normalized and quantized 512-vector in q and the usual state buffers.
 * Both factors are actual Q15/i4 tiled matrices consumed by the backend. */
#ifndef T64_G3_RANK_HEAD_H
#define T64_G3_RANK_HEAD_H
#include "e2e_core.h"
#include "../kernels/t64_kernels.h"

enum { G3_HEAD_RANK = 128 };

static inline int g3_rank_head(const e_backend *be, void *fallback_ctx,
                               const e_mat *a, const e_mat *b, e_quant *q,
                               int32_t *q6, float *rank, float *logits) {
    if (!be || !be->gemv || a->rows != G3_HEAD_RANK || a->cols != E_D ||
        b->rows != E_VOCAB || b->cols != G3_HEAD_RANK) return -1;
    void *ctx = be->ctx ? be->ctx : fallback_ctx;
    if (!be->gemv(ctx, a, q, q6)) return -1;
    float f = q->scale / 64.0f;
    for (unsigned i = 0; i < G3_HEAD_RANK; ++i) rank[i] = (float)q6[i] * f;
    t64_quant tq = {q->act, q->sums, 0.0f, G3_HEAD_RANK};
    if (!t64_quantize_act(rank, G3_HEAD_RANK, &tq)) return -1;
    q->scale = tq.scale;
    if (!be->gemv(ctx, b, q, q6)) return -1;
    f = q->scale / 64.0f;
    int best = 0;
    for (unsigned i = 0; i < E_VOCAB; ++i) {
        logits[i] = (float)q6[i] * f;
        if (q6[i] > q6[best]) best = (int)i;
    }
    return best;
}
#endif
