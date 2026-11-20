#include "t64_kernels.h"
#include <math.h>

void t64_kv_store(
    const float *k,
    const float *v,
    unsigned kv_heads,
    unsigned head_dim,
    unsigned pos,
    int8_t *kc_bank,
    float *ks_table,
    int8_t *vc_bank,
    float *vs_table
) {
    for (unsigned h = 0; h < kv_heads; h++) {
        float km = 1e-8f;
        float vm = 1e-8f;
        const float *kh = k + h * head_dim;
        const float *vh = v + h * head_dim;

        for (unsigned d = 0; d < head_dim; d++) {
            float ka = fabsf(kh[d]);
            float va = fabsf(vh[d]);
            if (ka > km) km = ka;
            if (va > vm) vm = va;
        }

        float ks = km / 127.0f;
        float vs = vm / 127.0f;
        ks_table[h * E_CTX + pos] = ks;
        vs_table[h * E_CTX + pos] = vs;

        float inv_ks = 1.0f / ks;
        float inv_vs = 1.0f / vs;

        int8_t *kc_h = kc_bank + h * (E_CTX * head_dim);
        int8_t *vc_h = vc_bank + h * (E_CTX * head_dim);

        size_t p_major = (pos >> 3) * head_dim;
        unsigned p_minor = pos & 7;

        for (unsigned d = 0; d < head_dim; d++) {
            long k_val = lrintf(kh[d] * inv_ks);
            long v_val = lrintf(vh[d] * inv_vs);
            if (k_val > 127) k_val = 127;
            if (k_val < -127) k_val = -127;
            if (v_val > 127) v_val = 127;
            if (v_val < -127) v_val = -127;

            /* K planar strided: ((pos >> 3) * 64 + d) * 8 + (pos & 7) */
            kc_h[(p_major + d) * 8 + p_minor] = (int8_t)k_val;
            /* V linear: pos * 64 + d */
            vc_h[pos * head_dim + d] = (int8_t)v_val;
        }
    }
}
