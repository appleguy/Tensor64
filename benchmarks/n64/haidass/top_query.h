/* The first pass's DMEM image from the output state: int8 activations and one
 * factor for each 256 columns, as t64-kernels' tb_pk_top_begin makes them for
 * 768. PC and console; the image is 0x6e0 bytes, big-endian halfwords. */
#ifndef HD_TOP_QUERY_H
#define HD_TOP_QUERY_H
#include <stdint.h>

#define TOP4_INPUT 0x6e0
#define TOP4_GROUP_LIMIT 1337

static void top4_put(uint8_t *image, unsigned at, int value)
{
    image[at] = (uint8_t)((unsigned)value >> 8);
    image[at + 1] = (uint8_t)value;
}

/* -> the halves bits: nonzero means the scores are at half size. */
static unsigned top4_query(const float *x, int threshold, uint8_t image[TOP4_INPUT])
{
    static const uint16_t constants[8] = {0x3003, 0xc00c, 2048, 1, 0x8000, 32, 0, 0};
    float alpha[2], peak = 0.0f;
    unsigned halved = 0;
    for (unsigned i = 0; i < TOP4_INPUT; i++) image[i] = 0;
    for (unsigned slab = 0; slab < 2; slab++) {
        float top = 0.0f;
        int8_t code[256];
        for (unsigned j = 0; j < 256; j++) {
            const float a = x[256 * slab + j] < 0 ? -x[256 * slab + j] : x[256 * slab + j];
            if (a > top) top = a;
        }
        alpha[slab] = top / 127.0f;
        if (top > peak * 127.0f) peak = alpha[slab];
        const float inverse = top > 0.0f ? 127.0f / top : 0.0f;
        for (unsigned j = 0; j < 256; j++) {
            const float v = x[256 * slab + j] * inverse;
            const int n = (int)(v < 0 ? v - 0.5f : v + 0.5f);
            code[j] = (int8_t)(n > 127 ? 127 : n < -127 ? -127 : n);
        }
        for (unsigned again = 0; again < 2; again++) {
            unsigned worst = 0;
            for (unsigned g = 0; g < 16; g++) {
                int even = 0, odd = 0;
                unsigned size = 0;
                for (unsigned j = 0; j < 8; j++) {
                    const int a = code[16 * g + 2 * j] / (int)(again + 1);
                    const int b = code[16 * g + 2 * j + 1] / (int)(again + 1);
                    top4_put(image, 0x200 * slab + 32 * g + 4 * j, 16 * a);
                    top4_put(image, 0x200 * slab + 32 * g + 4 * j + 2, 4 * b);
                    even += a;
                    odd += b;
                    size += (unsigned)(a < 0 ? -a : a) + (unsigned)(b < 0 ? -b : b);
                }
                const int s = -49 * (even + odd);
                top4_put(image, 0x600 + 64 * slab + 4 * g, s >> 1);
                top4_put(image, 0x600 + 64 * slab + 4 * g + 2, -2 * ((s + 64 * odd + 16) >> 5));
                if (size > worst) worst = size;
            }
            if (worst <= TOP4_GROUP_LIMIT) break;
            halved |= 1u << slab;
        }
    }
    const float unit = peak > 0.0f ? 32767.0f / peak : 0.0f;
    for (unsigned slab = 0; slab < 2; slab++) {
        float f = alpha[slab] * unit;
        if (halved && !(halved >> slab & 1)) f *= 0.5f;
        top4_put(image, 0x6d0 + 2 * slab, (int)(f + 0.5f));
    }
    for (unsigned i = 0; i < 8; i++) top4_put(image, 0x6c0 + 2 * i, constants[i]);
    top4_put(image, 0x6d6, threshold);
    return halved;
}

/* The two bits' error for TOP4_COLS columns of x, kept in int8 behind each
 * first-pass block (column by column, 256 rows each) and added to its scores.
 * The same integers on PC and console. factor comes with the card file and is
 * in score units times 256. */
#define TOP4_COLS 4
#define TOP4_TAIL (TOP4_COLS * 256)

static void top4_column_weights(const float *x, unsigned halved, const uint32_t column[TOP4_COLS],
                                const float factor[TOP4_COLS], int32_t weight[TOP4_COLS])
{
    float peak = 0.0f;
    for (unsigned j = 0; j < 512; j++) {
        const float a = x[j] < 0 ? -x[j] : x[j];
        if (a > peak) peak = a;
    }
    const float g = peak > 0.0f ? (halved ? 0.5f : 1.0f) / peak : 0.0f;
    for (unsigned k = 0; k < TOP4_COLS; k++) {
        const float v = g * factor[k] * x[column[k]];
        weight[k] = (int32_t)(v < 0 ? v - 0.5f : v + 0.5f);
    }
}

/* Row r's corrected score, halved so that the sum stays an int16. */
static inline int top4_correct(int score, const int8_t *tail, unsigned r, const int32_t weight[TOP4_COLS])
{
    int32_t sum = 0;
    for (unsigned k = 0; k < TOP4_COLS; k++) sum += weight[k] * tail[256 * k + r];
    const int v = (score + (sum >> 8)) >> 1;
    return v > 32767 ? 32767 : v < -32768 ? -32768 : v;
}
#endif
