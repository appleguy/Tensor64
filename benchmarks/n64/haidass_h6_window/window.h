#ifndef HAIDASS_H6_WINDOW_H
#define HAIDASS_H6_WINDOW_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <float.h>

enum {
    ROWS = 128, COLS = 512, FULL = 66048, HIGH = 49664, LOW = 128,
    PAGE = 131072, CARRIER = 0x81000, CART10 = 0xaa660, CART_LOW = 0x215260,
    RING_LO = 6962928, RING_HI = 7487216,
    HELD = 7359216, LOW_DST = 7421680,
    RAW = 0x730000, RAW_STRIDE = 8192, ACT = 0x735000, GUARD = 64,
    CASES = 12, PIECES = 6, ROW10 = 17, ROW11 = 61
};
#define ACT_SCALE 0.00048828125f

enum format { NATIVE, WIDE, SIX };
static const char arms[] = "nz/wz/hz/hr/wr/nr/nr/wr/hr/hz/wz/nz";
static const char formats[] = "nwhhwnnwhhwn";
static const char seeds[] = "zzzrrrrrrzzz";

typedef struct { unsigned cart, dest, bytes; } cut;
typedef struct { float score; unsigned id; } best_pair;
typedef struct { int sum, lower, upper; } activation_sums;

static inline unsigned bytes_for(enum format f) { return f == SIX ? HIGH : FULL; }
static inline unsigned landing(enum format f, unsigned band)
{
    return f == SIX ? 7247600 + band * HIGH : RING_LO + band * FULL;
}
static inline unsigned cart_for(enum format f, unsigned band)
{
    return CART10 + (unsigned)f * 0x80000u + band * bytes_for(f);
}
static inline unsigned seed_cart(bool refine) { return CART10 - FULL + (refine ? 0 : 0x100000); }
static inline unsigned low_cart(unsigned band, unsigned row)
{
    return CART_LOW + (band * ROWS + row) * LOW;
}
static inline unsigned next_cut(unsigned cart, unsigned bytes)
{
    unsigned take = PAGE - cart % PAGE;
    return take < bytes ? take : bytes;
}

static inline uint32_t mix(uint32_t x)
{
    x ^= x >> 16;
    x *= UINT32_C(0x7feb352d);
    x ^= x >> 15;
    x *= UINT32_C(0x846ca68b);
    return x ^ (x >> 16);
}

static inline int code_a(unsigned col)
{
    return (int)(mix(col + 0x973u) % 4095u) - 2047;
}

static inline int weight(unsigned band, unsigned row, unsigned col)
{
    if ((band == 9 && row == 0) || (band == 10 && row == ROW10) ||
        (band == 11 && row == ROW11)) {
        int magnitude = band == 11 ? 65 : 64;
        return code_a(col) < 0 ? -magnitude : magnitude;
    }
    return (int)(mix(band * 65536u + row * COLS + col + 0x2437u) >> 24) - 128;
}

static inline uint32_t scale_bits(unsigned band, unsigned row, bool refine)
{
    if (band == 9 && row == 0)
        return refine ? 0x3f800000u : 0x3fc00000u;
    if ((band == 10 && row == ROW10) || (band == 11 && row == ROW11))
        return 0x3f800000u;
    return 0x3b000000u | (mix(band * ROWS + row) & 0x007fffffu);
}

static inline float fp32(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline void consider(best_pair *best, unsigned id, float score)
{
    if (score > best->score || (score == best->score && id < best->id))
        *best = (best_pair){score, id};
}

static inline activation_sums summarize(const int16_t *act)
{
    activation_sums s = {0};
    for (unsigned k = 0; k < COLS; ++k) {
        int a = act[k];
        s.sum += 128 * a;
        if (a < 0)
            s.lower += 3 * a;
        else
            s.upper += 3 * a;
    }
    return s;
}

static inline int32_t exact_dot(unsigned band, unsigned row)
{
    int32_t dot = 0;
    for (unsigned k = 0; k < COLS; ++k)
        dot += weight(band, row, k) * code_a(k);
    return dot;
}

static inline int32_t omitted_dot(const uint8_t *low, const int16_t *act)
{
    int32_t dot = 0;
    for (unsigned k = 0; k < COLS; k += 4) {
        unsigned b = low[k / 4];
        dot += (int)(b & 3) * act[k];
        dot += (int)((b >> 2) & 3) * act[k + 1];
        dot += (int)((b >> 4) & 3) * act[k + 2];
        dot += (int)(b >> 6) * act[k + 3];
    }
    return dot;
}

static inline uint8_t low_byte(unsigned band, unsigned row, unsigned at)
{
    unsigned byte = 0;
    for (unsigned i = 0; i < 4; ++i)
        byte |= ((unsigned)weight(band, row, at * 4 + i) & 3) << (2 * i);
    return (uint8_t)byte;
}

static inline float scaled(int dot, float coefficient) { return (float)dot * coefficient; }

static inline bool can_win(int coarse, activation_sums a, float coefficient,
                           unsigned id, best_pair best)
{
    /* Fixture row scales and ACT_SCALE are strictly positive. Both ordered
       rounded products are monotone, including across float integer ties. */
    float upper = scaled(coarse + a.upper, coefficient);
    return upper > best.score || (upper == best.score && id < best.id);
}

static inline unsigned raw_addr(unsigned band) { return RAW + (band % 2) * RAW_STRIDE; }
#endif
