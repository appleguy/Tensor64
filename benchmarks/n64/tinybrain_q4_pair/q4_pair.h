#ifndef TB_V8_Q4_PAIR_H
#define TB_V8_Q4_PAIR_H

#include "../tinybrain/v8_blocks.h"

/* Include after the native scale_of(). Use native Q4_K bytes and strict
 * FP32 (-fno-fast-math -ffp-contract=off). Inputs may alias each other.
 * cols is a positive multiple of 256, and destinations are separate. */
static inline void tb_v8_dot_q4_pair(const uint8_t *row, const float *x,
                                      const float *y, int cols,
                                      float *out_x, float *out_y)
{
    float xa=0, xb=0, xc=0, xd=0, ya=0, yb=0, yc=0, yd=0;
    for (; cols > 0; cols -= 256, row += 144, x += 256, y += 256) {
        const float d = scale_of(row), min = scale_of(row + 2);
        for (int g = 0; g < 8; ++g) {
            const float dg = d * tb_v8_q4_scale(row + 4, g);
            const float mg = min * tb_v8_q4_min(row + 4, g);
            const uint8_t *q = row + 16 + (g / 2) * 32;
            const float *u = x + g * 32, *v = y + g * 32;
            const int shift = (g & 1) * 4;
            for (int j = 0; j < 32; j += 4) {
                const float w0 = tb_v8_q4_value(q[j], shift, dg, mg);
                xa += u[j] * w0;
                ya += v[j] * w0;
                const float w1 = tb_v8_q4_value(q[j+1], shift, dg, mg);
                xb += u[j+1] * w1;
                yb += v[j+1] * w1;
                const float w2 = tb_v8_q4_value(q[j+2], shift, dg, mg);
                xc += u[j+2] * w2;
                yc += v[j+2] * w2;
                const float w3 = tb_v8_q4_value(q[j+3], shift, dg, mg);
                xd += u[j+3] * w3;
                yd += v[j+3] * w3;
            }
        }
    }
    *out_x = (xa+xb) + (xc+xd);
    *out_y = (ya+yb) + (yc+yd);
}

#endif
