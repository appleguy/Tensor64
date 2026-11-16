#include "t64_kernels.h"
#include <math.h>
#include <string.h>

bool t64_attention_gqa(
    const float *q,
    const int8_t *kc,
    const float *ks,
    const int8_t *vc,
    const float *vs,
    unsigned pos,
    const t64_attn_config *cfg,
    float *out_a
) {
    unsigned q_heads = cfg->q_heads;   /* 8 */
    unsigned kv_heads = cfg->kv_heads; /* 2 */
    unsigned head_dim = cfg->head_dim; /* 64 */
    unsigned max_ctx = cfg->max_ctx;   /* 128 */
    /* Scratch arrays below hold at most 128 positions. Check before adding
     * one so an out-of-range unsigned position cannot wrap to zero. */
    if (max_ctx > 128 || pos >= max_ctx) return false;
    unsigned n = pos + 1;

    /* Step 1: Quantize Q heads to int16 codes */
    int16_t qcodes[8 * 64];
    float qscale[8];
    for (unsigned h = 0; h < q_heads; h++) {
        float mx = 1e-8f;
        const float *qh = q + h * head_dim;
        for (unsigned d = 0; d < head_dim; d++) {
            float v = qh[d];
            if (!isfinite(v)) return false;
            float a = fabsf(v);
            if (a > mx) mx = a;
        }
        float qs = mx / 8191.0f;
        qscale[h] = qs;
        float inv_qs = 1.0f / qs;
        int16_t *qch = qcodes + h * head_dim;
        for (unsigned d = 0; d < head_dim; d++) {
            long c = t64_fast_lrintf(qh[d] * inv_qs);
            if (c > 8191) c = 8191;
            if (c < -8191) c = -8191;
            qch[d] = (int16_t)c;
        }
    }

    /* Step 2 & 3: Q · K^T and Softmax */
    int16_t wcodes[8 * 128];
    float wscale[8];
    unsigned heads_per_kv = q_heads / kv_heads; /* 4 */

    for (unsigned h = 0; h < q_heads; h++) {
        unsigned kv_h = h / heads_per_kv;
        const int8_t *k_bank = kc + kv_h * (max_ctx * head_dim);
        const float *ks_head = ks + kv_h * max_ctx;
        const float *vs_head = vs + kv_h * max_ctx;
        const int16_t *qch = qcodes + h * head_dim;

        /* Q · K^T */
        int32_t kdots[128];
        for (unsigned t = 0; t < n; t++) {
            int64_t sum = 0;
            /* Planar strided K bank: ((t >> 3) * 64 + d) * 8 + (t & 7) */
            size_t t_major = (t >> 3) * head_dim;
            unsigned t_minor = t & 7;
            for (unsigned d = 0; d < head_dim; d++) {
                sum += (int64_t)k_bank[(t_major + d) * 8 + t_minor] * qch[d];
            }
            if (sum < INT32_MIN || sum > INT32_MAX) return false;
            kdots[t] = (int32_t)sum;
        }

        /* Scaled scores and max */
        float sc[128];
        float mxs = -3.402823466e+38f;
        float q_sc = qscale[h] * 0.125f;
        for (unsigned t = 0; t < n; t++) {
            float v = ((float)kdots[t] * q_sc) * ks_head[t];
            sc[t] = v;
            if (v > mxs) mxs = v;
        }

        /* Exponentials and sum */
        float sum_exp = 0.0f;
        for (unsigned t = 0; t < n; t++) {
            sc[t] = t64_expf(sc[t] - mxs);
            sum_exp += sc[t];
        }

        /* Normalize and weight by V scale */
        float inv_sum = 1.0f / sum_exp;
        float maxw = 0.0f;
        for (unsigned t = 0; t < n; t++) {
            float w = (sc[t] * inv_sum) * vs_head[t];
            sc[t] = w;
            if (w > maxw) maxw = w;
        }

        float ws = maxw / 32767.0f;
        if (ws < 1e-12f) ws = 1e-12f;
        wscale[h] = ws;
        float inv_ws = 1.0f / ws;

        int16_t *wch = wcodes + h * max_ctx;
        for (unsigned t = 0; t < max_ctx; t++) {
            long c = 0;
            if (t < n) {
                c = t64_fast_lrintf(sc[t] * inv_ws);
                if (c < 0) c = 0;
                if (c > 32767) c = 32767;
            }
            wch[t] = (int16_t)c;
        }
    }

    /* Step 4 & 5: W · V and final scaling */
    for (unsigned h = 0; h < q_heads; h++) {
        unsigned kv_h = h / heads_per_kv;
        const int8_t *v_bank = vc + kv_h * (max_ctx * head_dim);
        const int16_t *wch = wcodes + h * max_ctx;
        float *ah = out_a + h * head_dim;
        float ws = wscale[h];

        for (unsigned d = 0; d < head_dim; d++) {
            int64_t sum = 0;
            /* Linear V bank: [t * 64 + d] */
            for (unsigned t = 0; t < n; t++) {
                sum += (int64_t)v_bank[t * head_dim + d] * wch[t];
            }
            if (sum < INT32_MIN || sum > INT32_MAX) return false;
            ah[d] = (float)((int32_t)sum) * ws;
        }
    }

    return true;
}
