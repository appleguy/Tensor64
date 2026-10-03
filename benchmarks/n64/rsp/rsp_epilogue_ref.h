#ifndef TENSOR64_RSP_EPILOGUE_REF_H
#define TENSOR64_RSP_EPILOGUE_REF_H

#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>

#define T64_EPI_Q_SCALE     15
#define T64_EPI_Q_ZERO      11
#define T64_EPI_OUT_SHIFT    3

static inline float rsp_epilogue_bf16_to_f32(uint16_t v) {
    uint32_t bits = (uint32_t)v << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline void rsp_epilogue_meta_to_fixed(uint32_t meta_word, int16_t *scale_q15, int16_t *zero_q11) {
    uint16_t s_bf16 = (uint16_t)(meta_word >> 16);
    uint16_t b_bf16 = (uint16_t)(meta_word & 0xFFFFu);
    float s = rsp_epilogue_bf16_to_f32(s_bf16);
    float b = rsp_epilogue_bf16_to_f32(b_bf16);

    long sq = lrintf(s * 32768.0f);
    if (sq > 32767) sq = 32767;
    if (sq < -32768) sq = -32768;
    *scale_q15 = (int16_t)sq;

    if (s != 0.0f) {
        float z = (-b / s) * 2048.0f;
        long zq = lrintf(z);
        if (zq > 32767) zq = 32767;
        if (zq < -32768) zq = -32768;
        *zero_q11 = (int16_t)zq;
    } else {
        *zero_q11 = 0;
    }
}

static inline int16_t rsp_epilogue_ref_lane(int32_t dot, int32_t sum_a, int16_t scale_q15, int16_t zero_q11) {
    int64_t bias_prod = (int64_t)zero_q11 * (int64_t)sum_a;
    int32_t bias_term = (int32_t)((bias_prod + (1LL << (T64_EPI_Q_ZERO - 1))) >> T64_EPI_Q_ZERO);
    int32_t centered_dot = dot - bias_term;

    int64_t prod = (int64_t)centered_dot * (int64_t)scale_q15;

    int total_shift = T64_EPI_Q_SCALE + T64_EPI_OUT_SHIFT;
    int64_t rounded = (prod + (1LL << (total_shift - 1))) >> total_shift;

    if (rounded > 32767) rounded = 32767;
    if (rounded < -32768) rounded = -32768;
    return (int16_t)rounded;
}

static inline void rsp_epilogue_ref_block8(const int32_t dots[8], int32_t sum_a,
                                          const int16_t scale_q15[8], const int16_t zero_q11[8],
                                          int16_t out[8]) {
    for (int i = 0; i < 8; ++i) {
        out[i] = rsp_epilogue_ref_lane(dots[i], sum_a, scale_q15[i], zero_q11[i]);
    }
}

static inline float rsp_epilogue_fixed_to_unscaled(int16_t fixed_val) {
    return (float)fixed_val * (float)(1 << T64_EPI_OUT_SHIFT);
}

static inline float rsp_epilogue_fixed_to_float(int16_t fixed_val, float ascale) {
    return (float)fixed_val * (float)(1 << T64_EPI_OUT_SHIFT) * ascale;
}

#endif
