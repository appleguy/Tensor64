/* Compact 672-column final half-tile must match a zero-padded 704-column oracle,
 * including negative Q15 floor rounding. Entirely host-side. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "t64_kernels.h"

enum { ROWS = 32, COMPACT = 672, PADDED = 704, GROUPS = 11 };
static void put_code(uint8_t *codes, unsigned cols, unsigned r, unsigned c, int code) {
    size_t t = (size_t)(c / 64) * (ROWS / 8) + r / 8;
    size_t offset = t * 256 + ((c % 64) / 4) * 16 + (r % 8) * 2;
    if (cols % 64 && c / 64 == cols / 64)
        offset = (size_t)(cols / 64) * (ROWS / 8) * 256
                 + (r / 8) * ((cols % 64) * 4) + ((c % 64) / 4) * 16 + (r % 8) * 2;
    unsigned w = ((unsigned)codes[offset] << 8) | codes[offset + 1];
    unsigned shift = (c % 4) * 4;
    w = (w & ~(15u << shift)) | ((unsigned)(code + 8) << shift);
    codes[offset] = w >> 8;
    codes[offset + 1] = w;
}
int main(void) {
    uint8_t compact_codes[ROWS * COMPACT / 2] = {0};
    uint8_t padded_codes[ROWS * PADDED / 2] = {0};
    uint8_t scales[(ROWS / 8) * GROUPS * 2];
    for (unsigned g = 0; g < GROUPS; ++g)
        for (unsigned tile_row = 0; tile_row < ROWS / 8; ++tile_row) {
            unsigned scale = 2049 + g * 17 + tile_row;
            unsigned off = 2 * (g * (ROWS / 8) + tile_row);
            scales[off] = (uint8_t)(scale >> 8);
            scales[off + 1] = (uint8_t)scale;
        }
    for (unsigned r = 0; r < ROWS; ++r)
        for (unsigned c = 0; c < PADDED; ++c) {
            int v = c < COMPACT ? (int)((r * 41 + c * 29) % 16) - 8 : 0;
            put_code(padded_codes, PADDED, r, c, v);
            if (c < COMPACT) put_code(compact_codes, COMPACT, r, c, v);
        }
    float x[PADDED];
    for (unsigned c = 0; c < PADDED; ++c)
        x[c] = c < COMPACT ? (float)((int)((c * 59) % 311) - 155) / 111.0f : 0.0f;
    int16_t act0[COMPACT], act1[PADDED];
    int32_t sum0[GROUPS], sum1[GROUPS];
    t64_quant q0 = {act0, sum0, 0, 0}, q1 = {act1, sum1, 0, 0};
    assert(t64_quantize_act(x, COMPACT, &q0));
    assert(t64_quantize_act(x, PADDED, &q1));
    assert(q0.scale == q1.scale);
    assert(memcmp(act0, act1, sizeof(act0)) == 0);
    assert(memcmp(sum0, sum1, sizeof(sum0)) == 0);
    t64_mat m0 = {ROWS, COMPACT, compact_codes, scales};
    t64_mat m1 = {ROWS, PADDED, padded_codes, scales};
    int32_t a[ROWS], b[ROWS];
    float af[ROWS], bf[ROWS];
    assert(t64_gemv_i4_q6(&m0, &q0, a));
    assert(t64_gemv_i4_q6(&m1, &q1, b));
    assert(t64_gemv_i4_f32(&m0, &q0, af));
    assert(t64_gemv_i4_f32(&m1, &q1, bf));
    assert(memcmp(a, b, sizeof(a)) == 0);
    assert(memcmp(af, bf, sizeof(af)) == 0);
    assert(t64_mat_get_code(&m0, ROWS - 1, COMPACT - 1) ==
           t64_mat_get_code(&m1, ROWS - 1, COMPACT - 1));
    puts("x5v6 compact 672-column INT4 tail: PASS");
    return 0;
}
