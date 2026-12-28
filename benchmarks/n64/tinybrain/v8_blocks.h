#ifndef TB_V8_BLOCKS_H
#define TB_V8_BLOCKS_H

#include <stdint.h>

/* Include after scale_of(), which reads a little-endian binary16.
 * Dot rows have a nonnegative column count divisible by 256. */
static inline unsigned tb_v8_q4_scale(const uint8_t *packed, int group)
{
    if (group < 4)
        return packed[group] & 63u;
    return (packed[group + 4] & 15u) | ((packed[group - 4] >> 6) << 4);
}

static inline unsigned tb_v8_q4_min(const uint8_t *packed, int group)
{
    if (group < 4)
        return packed[group + 4] & 63u;
    return (packed[group + 4] >> 4) | ((packed[group] >> 6) << 4);
}

static inline float tb_v8_q4_value(uint8_t packed, int shift, float d, float min)
{
    return d * ((packed >> shift) & 15) - min;
}

static inline void tb_v8_decode_q4(const uint8_t *block, float *out)
{
    const float d = scale_of(block), min = scale_of(block + 2);
    for (int g = 0; g < 8; ++g) {
        const float dg = d * tb_v8_q4_scale(block + 4, g);
        const float mg = min * tb_v8_q4_min(block + 4, g);
        const uint8_t *q = block + 16 + (g / 2) * 32;
        const int shift = (g & 1) * 4;
        for (int j = 0; j < 32; ++j)
            out[g * 32 + j] = tb_v8_q4_value(q[j], shift, dg, mg);
    }
}

static inline float tb_v8_dot_q4(const uint8_t *row, const float *in, int cols)
{
    float a = 0.0f, b = 0.0f, c = 0.0f, e = 0.0f;
    for (; cols > 0; cols -= 256, row += 144, in += 256) {
        const float d = scale_of(row), min = scale_of(row + 2);
        for (int g = 0; g < 8; ++g) {
            const float dg = d * tb_v8_q4_scale(row + 4, g);
            const float mg = min * tb_v8_q4_min(row + 4, g);
            const uint8_t *q = row + 16 + (g / 2) * 32;
            const float *x = in + g * 32;
            const int shift = (g & 1) * 4;
            for (int j = 0; j < 32; j += 4) {
                a += x[j]     * tb_v8_q4_value(q[j],     shift, dg, mg);
                b += x[j + 1] * tb_v8_q4_value(q[j + 1], shift, dg, mg);
                c += x[j + 2] * tb_v8_q4_value(q[j + 2], shift, dg, mg);
                e += x[j + 3] * tb_v8_q4_value(q[j + 3], shift, dg, mg);
            }
        }
    }
    return (a + b) + (c + e);
}

typedef struct {
    const uint8_t *lo, *hi;
    int lo_shift, hi_shift;
    float scale;
} tb_v8_q6_group;

static inline tb_v8_q6_group tb_v8_q6_at(const uint8_t *block, int g, float d)
{
    const int half = g / 8;
    const int lane = (g / 2) & 3;
    const int offset = (g & 1) * 16;
    const int scale = block[192 + g];
    return (tb_v8_q6_group){
        .lo = block + half * 64 + (lane & 1) * 32 + offset,
        .hi = block + 128 + half * 32 + offset,
        .lo_shift = (lane / 2) * 4, .hi_shift = lane * 2,
        .scale = d * (scale < 128 ? scale : scale - 256),
    };
}

static inline float tb_v8_q6_value(tb_v8_q6_group group, int j)
{
    const int low = (group.lo[j] >> group.lo_shift) & 15;
    const int high = (group.hi[j] >> group.hi_shift) & 3;
    return group.scale * (low + 16 * high - 32);
}

static inline void tb_v8_decode_q6(const uint8_t *block, float *out)
{
    const float d = scale_of(block + 208);
    for (int g = 0; g < 16; ++g) {
        const tb_v8_q6_group group = tb_v8_q6_at(block, g, d);
        for (int j = 0; j < 16; ++j)
            out[g * 16 + j] = tb_v8_q6_value(group, j);
    }
}

static inline float tb_v8_dot_q6(const uint8_t *row, const float *in, int cols)
{
    float a = 0.0f, b = 0.0f, c = 0.0f, e = 0.0f;
    for (; cols > 0; cols -= 256, row += 210, in += 256) {
        const float d = scale_of(row + 208);
        for (int g = 0; g < 16; ++g) {
            const tb_v8_q6_group group = tb_v8_q6_at(row, g, d);
            const float *x = in + g * 16;
            for (int j = 0; j < 16; j += 4) {
                a += x[j]     * tb_v8_q6_value(group, j);
                b += x[j + 1] * tb_v8_q6_value(group, j + 1);
                c += x[j + 2] * tb_v8_q6_value(group, j + 2);
                e += x[j + 3] * tb_v8_q6_value(group, j + 3);
            }
        }
    }
    return (a + b) + (c + e);
}

#endif
