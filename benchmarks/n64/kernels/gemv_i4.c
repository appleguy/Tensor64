#include "t64_kernels.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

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

static bool t64_mat_quant_valid(const t64_mat *m, const t64_quant *q) {
    return m != NULL && q != NULL && m->codes != NULL && m->scales != NULL
        && q->act != NULL && m->rows > 0 && m->rows % 8 == 0
        && m->cols > 0 && q->cols > 0 && q->cols <= m->cols;
}

static int64_t t64_floor_div_pow2(int64_t value, unsigned shift) {
    int64_t divisor = INT64_C(1) << shift;
    int64_t quotient = value / divisor;
    int64_t remainder = value % divisor;
    return quotient - (remainder < 0 ? 1 : 0);
}

static t64_status t64_scale_product_q6(int64_t product, unsigned scale_exp,
                                       int64_t *out) {
    if (scale_exp <= 9) {
        *out = t64_floor_div_pow2(product, 9 - scale_exp);
        return T64_STATUS_OK;
    }
    unsigned shift = scale_exp - 9;
    int64_t factor = INT64_C(1) << shift;
    if (product > INT64_MAX / factor || product < INT64_MIN / factor)
        return T64_STATUS_OVERFLOW;
    *out = product * factor;
    return T64_STATUS_OK;
}

static t64_status t64_row_q6(const t64_mat *m, const t64_quant *q,
                             unsigned scale_exp, unsigned row, int32_t *out) {
    int64_t acc = 0;
    unsigned groups = (m->cols + 63) / 64;
    for (unsigned g = 0; g < groups; g++) {
        int32_t dot = 0;
        const int16_t *act_g = q->act + g * 64;
        unsigned start = g * 64;
        unsigned width = m->cols - start < 64 ? m->cols - start : 64;
        for (unsigned j = 0; j < width; j++) {
            dot += t64_mat_get_code(m, row, start + j) * (int32_t)act_g[j];
        }
        unsigned scale = t64_mat_get_scale_q15(m, row, g);
        if (scale > 32767) return T64_STATUS_RANGE;
        int64_t product = (int64_t)dot * (int64_t)scale;
        int64_t scaled;
        t64_status status = t64_scale_product_q6(product, scale_exp, &scaled);
        if (status != T64_STATUS_OK) return status;
        if ((scaled > 0 && acc > INT64_MAX - scaled) ||
            (scaled < 0 && acc < INT64_MIN - scaled)) return T64_STATUS_OVERFLOW;
        acc += scaled;
    }
    if (acc < INT32_MIN || acc > INT32_MAX) return T64_STATUS_OVERFLOW;
    *out = (int32_t)acc;
    return T64_STATUS_OK;
}

t64_status t64_gemv_i4_q6_exp_checked(const t64_mat *m, const t64_quant *q,
                                      unsigned scale_exp, int32_t *out_q6) {
    if (!t64_mat_quant_valid(m, q) || out_q6 == NULL) return T64_STATUS_ARGUMENT;
    if (scale_exp > 30) return T64_STATUS_RANGE;
    for (unsigned r = 0; r < m->rows; r++) {
        t64_status status = t64_row_q6(m, q, scale_exp, r, &out_q6[r]);
        if (status != T64_STATUS_OK) return status;
    }
    return T64_STATUS_OK;
}

t64_status t64_gemv_i4_q6_checked(const t64_mat *m, const t64_quant *q, int32_t *out_q6) {
    return t64_gemv_i4_q6_exp_checked(m, q, 0, out_q6);
}

bool t64_gemv_i4_q6(const t64_mat *m, const t64_quant *q, int32_t *out_q6) {
    return t64_gemv_i4_q6_checked(m, q, out_q6) == T64_STATUS_OK;
}

bool t64_gemv_i4_q6_exp(const t64_mat *m, const t64_quant *q,
                        unsigned scale_exp, int32_t *out_q6) {
    return t64_gemv_i4_q6_exp_checked(m, q, scale_exp, out_q6) == T64_STATUS_OK;
}

bool t64_q6_epilogue(int32_t q6, float activation_scale, float *out) {
    if (out == NULL || !isfinite(activation_scale) || activation_scale <= 0.0f)
        return false;
    volatile float factor = activation_scale / 64.0f;
    volatile float value = (float)q6 * factor;
    if (!isfinite(value)) return false;
    *out = value == 0.0f ? 0.0f : value;
    return true;
}

bool t64_gemv_i4_f32(const t64_mat *m, const t64_quant *q, float *out_f32) {
    if (!t64_mat_quant_valid(m, q) || out_f32 == NULL
            || !isfinite(q->scale) || q->scale <= 0.0f) return false;
    if ((size_t)m->rows > SIZE_MAX / sizeof(int32_t)) return false;
    int32_t *scores = (int32_t *)malloc((size_t)m->rows * sizeof(*scores));
    if (scores == NULL) return false;
    t64_status status = t64_gemv_i4_q6_checked(m, q, scores);
    if (status == T64_STATUS_OK) {
        for (unsigned r = 0; r < m->rows; r++) {
            if (!t64_q6_epilogue(scores[r], q->scale, &out_f32[r])) {
                status = T64_STATUS_NONFINITE;
                break;
            }
        }
    }
    free(scores);
    if (status != T64_STATUS_OK) return false;
    return true;
}
