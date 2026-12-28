#ifndef TB_V8_AFFINE_H
#define TB_V8_AFFINE_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef TB_V8_BLOCKS_H
#include "v8_blocks.h"
#endif

/* Include after scale_of(). Use FP32 round-to-nearest with -fno-fast-math
 * -ffp-contract=off. cols is a multiple of 256 through 768. */
typedef struct {
    float d[3];
    int16_t sums[3][8];
    int8_t qs[3][256];
} tb_v8_input;

/* llama.cpp 79513e8f, quantize_row_q8_K_ref. Keep the first signed maximum
 * and the reciprocal of the rounded inverse scale. Each Q4_K group consumes
 * the sum of two adjacent 16-value bsums, so store their sum directly. */
static inline void tb_v8_prepare(const float *in, int cols, tb_v8_input *quant)
{
    for (int b = 0; b < cols / 256; ++b, in += 256) {
        float peak = 0.0f, magnitude = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float a = fabsf(in[j]);
            if (a > magnitude) {
                magnitude = a;
                peak = in[j];
            }
        }
        if (magnitude == 0.0f) {
            quant->d[b] = 0.0f;
            memset(quant->qs[b], 0, sizeof quant->qs[b]);
            memset(quant->sums[b], 0, sizeof quant->sums[b]);
            continue;
        }
        const float inv = -127.0f / peak;
        quant->d[b] = 1.0f / inv;
        for (int g = 0; g < 8; ++g) {
            int sum = 0;
            for (int j = 32*g; j < 32*(g+1); ++j) {
                /* The reference nearest_int uses a binary32 add at unit ULP. */
                const float scaled = inv * in[j];
                const float biased = scaled + 12582912.0f;
                uint32_t bits;
                memcpy(&bits, &biased, sizeof bits);
                const int v = (int32_t)(bits & 0x007fffffu) - 0x00400000;
                const int code = v > 127 ? 127 : v;
                quant->qs[b][j] = (int8_t)code;
                sum += code;
            }
            quant->sums[b][g] = (int16_t)sum;
        }
    }
}

/* Match weight_affine.cpp project() in GGUF block order. Each byte holds
 * two adjacent groups' nibbles. Both integer totals fit signed 32 bits. */
static inline float tb_v8_affine(const uint8_t *row, const tb_v8_input *quant, int cols)
{
    float sum = 0.0f;
    for (int b = 0; b < cols / 256; ++b, row += 144) {
        int32_t p = 0, n = 0;
        for (int g = 0; g < 8; g += 2) {
            const uint8_t *w = row + 16 + 16*g;
            const int8_t *x = quant->qs[b] + 32*g;
            int32_t lo = 0, hi = 0;
            for (int j = 0; j < 32; ++j) {
                lo += (w[j] & 15) * x[j];
                hi += (w[j] >> 4) * x[j+32];
            }
            p += (int32_t)tb_v8_q4_scale(row+4, g) * lo;
            p += (int32_t)tb_v8_q4_scale(row+4, g+1) * hi;
            n += (int32_t)tb_v8_q4_min(row+4, g) * quant->sums[b][g];
            n += (int32_t)tb_v8_q4_min(row+4, g+1) * quant->sums[b][g+1];
        }
        const float pos = scale_of(row) * (float)p;
        const float neg = scale_of(row+2) * (float)n;
        const float contribution = quant->d[b] * (pos - neg);
        sum += contribution;
    }
    return sum;
}
#endif
