#ifndef HAIDASS_VOCAB_WINDOW_H
#define HAIDASS_VOCAB_WINDOW_H

#include <stdint.h>
#include <string.h>

enum {
    ROWS = 128, COLS = 512, GROUP = 32, GROUPS = COLS / GROUP,
    CODES = ROWS * COLS, BAND = CODES + ROWS * 4,
    PAGE = 131072, CARRIER = 524288, CART_PHASE = 37472,
    CART0 = CARRIER + CART_PHASE, CART_DELTA = 39228000 - CART0,
    BASE = 7284912, END = BASE + 3 * BAND,
    GUARD = 64, RAW = 0x730000, RAW_BYTES = GROUPS * ROWS * 4,
    ACT = 0x735000, ACT_BYTES = COLS * 2, SCORE = 0x736000, SCORE_BYTES = 2 * ROWS * 4,
    CASES = 12,
};
_Static_assert(BAND == 66048 && RAW_BYTES == 8192, "packet");
_Static_assert(CART_DELTA % PAGE == 0, "PI page phase");
_Static_assert(END + GUARD < RAW - GUARD && RAW + 2 * RAW_BYTES + GUARD < ACT - GUARD &&
               ACT + ACT_BYTES + GUARD < SCORE - GUARD, "disjoint leases");

typedef struct { unsigned offset, bytes; } cut;
static const cut cuts[2][3] = {
    {{BAND, 27552}, {BAND + 27552, 38496}, {2 * BAND, BAND}},
    {{BAND, 27552}, {BAND + 27552, 53248}, {2 * BAND + 14752, 51296}},
};

enum { W0 = 1, F0 = 2, W1 = 4, F1 = 8 };
static const unsigned work[3][3] = {
    {W0, F0, W1 | F1}, {0, W0, F0 | W1 | F1}, {0, W0 | F0, W1 | F1},
};
static const char arms[] = "odggdoodggdo";

static inline unsigned arm_index(char arm)
{
    return arm == 'o' ? 0 : arm == 'd' ? 1 : 2;
}

static inline uint32_t fixture_mix(uint32_t x)
{
    x ^= x >> 16;
    x *= UINT32_C(0x7feb352d);
    x ^= x >> 15;
    x *= UINT32_C(0x846ca68b);
    return x ^ (x >> 16);
}

static inline int16_t activation(unsigned col)
{
    return (int16_t)((int)(fixture_mix(col + 0x973u) % 4095u) - 2047);
}

static inline uint32_t scale_bits(unsigned band, unsigned row)
{
    return 0x3b000000u | (fixture_mix(1 + band * ROWS + row) & 0x007fffffu);
}

/* Independent address oracle. Codes are [group][row][column-in-group],
 * followed by one big-endian IEEE binary32 scale for each row. */
static inline uint8_t expected_byte(unsigned offset)
{
    unsigned band = offset / BAND;
    unsigned at = offset % BAND;
    if (at < CODES)
        return fixture_mix(offset + 0x2437u) >> 24;
    at -= CODES;
    return scale_bits(band, at / 4) >> (24 - 8 * (at % 4));
}

static inline int32_t ref_group(unsigned band, unsigned row, unsigned group)
{
    unsigned at = band * BAND + (group * ROWS + row) * GROUP;
    int32_t dot = 0;
    for (unsigned col = 0; col < GROUP; col++) {
        int w = expected_byte(at + col);
        dot += (w < 128 ? w : w - 256) * activation(group * GROUP + col);
    }
    return dot;
}

static inline float fp32(uint32_t bits)
{
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

/* A single activation scale applies to all 512 signed codes. The fixture
 * starts from already quantized input and charges its writeback once. */
#define ACT_SCALE 0.00048828125f

static inline void scaled_rows(const int32_t *raw, const float *scale, float *out,
                               unsigned band, unsigned *winner, float *best)
{
    int32_t sums[ROWS] = {0};
    for (unsigned group = 0; group < GROUPS; group++)
        for (unsigned row = 0; row < ROWS; row++)
            sums[row] += raw[group * ROWS + row] >> 8;
    for (unsigned row = 0; row < ROWS; row++) {
        float combined = scale[row] * ACT_SCALE;
        float score = (float)sums[row] * combined;
        out[row] = score;
        if (score > *best) {
            *best = score;
            *winner = band * ROWS + row;
        }
    }
}

#endif
