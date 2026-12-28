#ifndef TB_V8_VALUE_STRIPE32_H
#define TB_V8_VALUE_STRIPE32_H

#include <stdint.h>

/* Include after TinyBrain's scale_of (little-endian FP16). Compile with
 * -ffp-contract=off -fno-fast-math. Inputs are unquantized normalized FP32.
 * Weight, LUT, input and output regions must not overlap any output region.
 * A band has no sector padding. Output indices preserve original row order. */
enum {
    TB_V8_V_COLS = 768, TB_V8_V_ROWS = 64, TB_V8_V_STRIPE = 32,
    TB_V8_V_GROUP = 32, TB_V8_V_GROUPS = TB_V8_V_COLS / TB_V8_V_GROUP,
    TB_V8_V_BLOCK = 34,
    TB_V8_V_BYTES = TB_V8_V_ROWS * TB_V8_V_GROUPS * TB_V8_V_BLOCK,
};

static inline void tb_v8_value_lut(float lut[static 256])
{
    for (unsigned i = 0; i < 256; ++i)
        lut[i] = (float)((int)i - (i >= 128 ? 256 : 0));
}

static inline void tb_v8_value_one(
    const uint8_t weights[static TB_V8_V_BYTES],
    const float lut[static 256], const float x[static TB_V8_V_COLS],
    float out[static TB_V8_V_ROWS])
{
    for (unsigned r = 0; r < TB_V8_V_ROWS; ++r)
        out[r] = 0.0f;
    const uint8_t *w = weights;
    for (unsigned stripe = 0; stripe < TB_V8_V_ROWS; stripe += TB_V8_V_STRIPE) {
        for (unsigned g = 0; g < TB_V8_V_GROUPS; ++g) {
            const float *in = x + g * TB_V8_V_GROUP;
            for (unsigned r = stripe; r < stripe + TB_V8_V_STRIPE; r += 2, w += 2 * TB_V8_V_BLOCK) {
                const uint8_t *w0 = w, *w1 = w + TB_V8_V_BLOCK;
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                for (unsigned j = 0; j < TB_V8_V_GROUP; j += 4) {
                    const float x0 = in[j], x1 = in[j+1], x2 = in[j+2], x3 = in[j+3];
                    a0 += x0 * lut[w0[2+j]];
                    b0 += x0 * lut[w1[2+j]];
                    a1 += x1 * lut[w0[3+j]];
                    b1 += x1 * lut[w1[3+j]];
                    a2 += x2 * lut[w0[4+j]];
                    b2 += x2 * lut[w1[4+j]];
                    a3 += x3 * lut[w0[5+j]];
                    b3 += x3 * lut[w1[5+j]];
                }
                out[r] += ((a0+a1)+(a2+a3)) * scale_of(w0);
                out[r+1] += ((b0+b1)+(b2+b3)) * scale_of(w1);
            }
        }
    }
}

static inline void tb_v8_value_two(
    const uint8_t weights[static TB_V8_V_BYTES], const float lut[static 256],
    const float x0[static TB_V8_V_COLS], const float x1[static TB_V8_V_COLS],
    float out0[static TB_V8_V_ROWS], float out1[static TB_V8_V_ROWS])
{
    for (unsigned r = 0; r < TB_V8_V_ROWS; ++r) {
        out0[r] = 0.0f;
        out1[r] = 0.0f;
    }
    const uint8_t *w = weights;
    for (unsigned stripe = 0; stripe < TB_V8_V_ROWS; stripe += TB_V8_V_STRIPE) {
        for (unsigned g = 0; g < TB_V8_V_GROUPS; ++g) {
            const float *in0 = x0 + g * TB_V8_V_GROUP, *in1 = x1 + g * TB_V8_V_GROUP;
            for (unsigned r = stripe; r < stripe + TB_V8_V_STRIPE; ++r, w += TB_V8_V_BLOCK) {
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
                for (unsigned j = 0; j < TB_V8_V_GROUP; j += 8) {
#define TB_VALUE_STEP(lane, i) do { \
    const float q = lut[w[2+j+i]]; \
    a##lane += in0[j+i] * q; \
    b##lane += in1[j+i] * q; \
} while (0)
                    TB_VALUE_STEP(0, 0);
                    TB_VALUE_STEP(1, 1);
                    TB_VALUE_STEP(2, 2);
                    TB_VALUE_STEP(3, 3);
                    TB_VALUE_STEP(0, 4);
                    TB_VALUE_STEP(1, 5);
                    TB_VALUE_STEP(2, 6);
                    TB_VALUE_STEP(3, 7);
#undef TB_VALUE_STEP
                }
                const float d = scale_of(w);
                out0[r] += ((a0+a1)+(a2+a3)) * d;
                out1[r] += ((b0+b1)+(b2+b3)) * d;
            }
        }
    }
}
#endif
