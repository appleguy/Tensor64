#include "t64_kernels.h"
#include <math.h>

int t64_mat_get_code(const t64_mat *m, unsigned r, unsigned c) {
    size_t t = (size_t)(c / 64) * (m->rows / 8) + r / 8;
    size_t p = t * 256 + ((c % 64) / 4) * 16 + (r % 8) * 2;
    if (m->cols % 64 && c / 64 == m->cols / 64)
        p = (size_t)(m->cols / 64) * (m->rows / 8) * 256
            + (r / 8) * ((m->cols % 64) * 4) + ((c % 64) / 4) * 16 + (r % 8) * 2;
    unsigned word = ((unsigned)m->codes[p] << 8) | m->codes[p + 1];
    return (int)((word >> (4 * (c % 4))) & 15u) - 8;
}

unsigned t64_mat_get_scale_q15(const t64_mat *m, unsigned r, unsigned g) {
    size_t t = (size_t)g * (m->rows / 8) + r / 8;
    return ((unsigned)m->scales[2 * t] << 8) | m->scales[2 * t + 1];
}

bool t64_gemv_i4_q6(const t64_mat *m, const t64_quant *q, int32_t *out_q6) {
    for (unsigned r = 0; r < m->rows; r++) {
        int64_t acc = 0;
        for (unsigned g = 0; g < (m->cols + 63) / 64; g++) {
            int32_t dot = 0;
            const int16_t *act_g = q->act + g * 64;
            for (unsigned j = 0; j < (g * 64 + 64 <= m->cols ? 64u : m->cols - g * 64); j++) {
                dot += t64_mat_get_code(m, r, g * 64 + j) * (int32_t)act_g[j];
            }
            int64_t prod = (int64_t)dot * t64_mat_get_scale_q15(m, r, g);
            acc += prod >= 0 ? prod / 512 : -((-prod + 511) / 512);
        }
        if (acc < INT32_MIN || acc > INT32_MAX) return false;
        out_q6[r] = (int32_t)acc;
    }
    return true;
}

bool t64_gemv_i4_f32(const t64_mat *m, const t64_quant *q, float *out_f32) {
    float f = q->scale / 64.0f;
    for (unsigned r = 0; r < m->rows; r++) {
        int64_t acc = 0;
        for (unsigned g = 0; g < (m->cols + 63) / 64; g++) {
            int32_t dot = 0;
            const int16_t *act_g = q->act + g * 64;
            for (unsigned j = 0; j < (g * 64 + 64 <= m->cols ? 64u : m->cols - g * 64); j++) {
                dot += t64_mat_get_code(m, r, g * 64 + j) * (int32_t)act_g[j];
            }
            int64_t prod = (int64_t)dot * t64_mat_get_scale_q15(m, r, g);
            acc += prod >= 0 ? prod / 512 : -((-prod + 511) / 512);
        }
        if (acc < INT32_MIN || acc > INT32_MAX) return false;
        float v = (float)((int32_t)acc) * f;
        if (!isfinite(v)) return false;
        out_f32[r] = v;
    }
    return true;
}
