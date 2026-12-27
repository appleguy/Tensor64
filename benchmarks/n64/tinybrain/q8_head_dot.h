#ifndef TINYBRAIN_Q8_HEAD_DOT_H
#define TINYBRAIN_Q8_HEAD_DOT_H

#include <math.h>
#include <stdint.h>
#include <string.h>

enum {
    Q8_HEAD_BLOCK_COLUMNS = 32,
    Q8_HEAD_BLOCK_COUNT = 24,
    Q8_HEAD_COLUMNS = Q8_HEAD_BLOCK_COLUMNS * Q8_HEAD_BLOCK_COUNT,
    Q8_HEAD_BLOCK_BYTES = 2 + Q8_HEAD_BLOCK_COLUMNS,
    Q8_HEAD_ROW_BYTES = Q8_HEAD_BLOCK_COUNT * Q8_HEAD_BLOCK_BYTES,
};

static inline float q8_head_half(uint16_t half)
{
    uint32_t magnitude = half & 0x7fffu;
    uint32_t sign = (uint32_t)(half & 0x8000u) << 16;
    if (magnitude < 0x0400u) {
        float value = magnitude * 0x1p-24f;
        return sign ? -value : value;
    }
    uint32_t bias = magnitude < 0x7c00u ? 0x38000000u : 0x70000000u;
    uint32_t bits = sign | ((magnitude << 13) + bias);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

/* x has 768 finite values. Compile with FP contraction and reassociation
 * disabled, as in the RSP benchmark. */
static void q8_head_prepare(const float *x, int8_t *codes, float *scales)
{
    for (int block = 0; block < Q8_HEAD_BLOCK_COUNT; ++block) {
        int first = block * Q8_HEAD_BLOCK_COLUMNS;
        float max_abs = 0.0f;
        for (int lane = 0; lane < Q8_HEAD_BLOCK_COLUMNS; ++lane)
            max_abs = fmaxf(max_abs, fabsf(x[first + lane]));
        float scale = max_abs / 127.0f;
        scales[block] = scale;
        if (scale == 0.0f) {
            memset(codes + first, 0, Q8_HEAD_BLOCK_COLUMNS);
            continue;
        }
        for (int lane = 0; lane < Q8_HEAD_BLOCK_COLUMNS; ++lane) {
            float scaled = x[first + lane] / scale;
            int rounded = (int)(scaled + (scaled < 0.0f ? -0.5f : 0.5f));
            /* A subnormal scale can round down far enough to exceed int8_t. */
            if (rounded < INT8_MIN)
                rounded = INT8_MIN;
            if (rounded > INT8_MAX)
                rounded = INT8_MAX;
            codes[first + lane] = (int8_t)rounded;
        }
    }
}

/* Each native Q8_0 block contains a little-endian FP16 scale followed by
 * 32 signed bytes. Keep both FP32 products and the running K-order sum. */
static float q8_head_dot(const uint8_t *row, const int8_t *codes, const float *scales)
{
    float result = 0.0f;
    for (int block = 0; block < Q8_HEAD_BLOCK_COUNT; ++block) {
        uint16_t half = (uint16_t)(row[0] | (uint16_t)row[1] << 8);
        const int8_t *weights = (const int8_t *)(row + 2);
        int32_t dot = 0;
        for (int lane = 0; lane < Q8_HEAD_BLOCK_COLUMNS; ++lane)
            dot += (int32_t)codes[lane] * weights[lane];
        float combined_scale = scales[block] * q8_head_half(half);
        float contribution = (float)dot * combined_scale;
        result += contribution;
        codes += Q8_HEAD_BLOCK_COLUMNS;
        row += Q8_HEAD_BLOCK_BYTES;
    }
    return result;
}

#endif
