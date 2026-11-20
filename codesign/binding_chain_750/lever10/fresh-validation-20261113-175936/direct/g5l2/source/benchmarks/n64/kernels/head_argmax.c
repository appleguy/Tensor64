#include "t64_kernels.h"
#include <math.h>

int t64_head_argmax(
    const t64_mat *emb,
    const t64_quant *q,
    float *out_logits,
    unsigned vocab_size
) {
    if (emb->rows < vocab_size) return -1;
    float f = q->scale / 64.0f;
    int best_id = 0;

    if (out_logits != NULL) {
        float max_logit = -3.402823466e+38f;
        for (unsigned r = 0; r < vocab_size; r++) {
            int64_t acc = 0;
            for (unsigned g = 0; g < emb->cols / 64; g++) {
                int32_t dot = 0;
                const int16_t *act_g = q->act + g * 64;
                for (unsigned j = 0; j < 64; j++) {
                    dot += t64_mat_get_code(emb, r, g * 64 + j) * (int32_t)act_g[j];
                }
                int64_t prod = (int64_t)dot * t64_mat_get_scale_q15(emb, r, g);
                acc += prod >= 0 ? prod / 512 : -((-prod + 511) / 512);
            }
            float val = (float)((int32_t)acc) * f;
            out_logits[r] = val;
            if (val > max_logit) {
                max_logit = val;
                best_id = (int)r;
            }
        }
    } else {
        /* Fused integer argmax: identical result since scale factor f > 0 */
        int32_t max_q6 = INT32_MIN;
        for (unsigned r = 0; r < vocab_size; r++) {
            int64_t acc = 0;
            for (unsigned g = 0; g < emb->cols / 64; g++) {
                int32_t dot = 0;
                const int16_t *act_g = q->act + g * 64;
                for (unsigned j = 0; j < 64; j++) {
                    dot += t64_mat_get_code(emb, r, g * 64 + j) * (int32_t)act_g[j];
                }
                int64_t prod = (int64_t)dot * t64_mat_get_scale_q15(emb, r, g);
                acc += prod >= 0 ? prod / 512 : -((-prod + 511) / 512);
            }
            int32_t q6_val = (int32_t)acc;
            if (q6_val > max_q6) {
                max_q6 = q6_val;
                best_id = (int)r;
            }
        }
    }

    return best_id;
}
