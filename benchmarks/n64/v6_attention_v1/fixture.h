#include <math.h>
#include <stdint.h>
#include <string.h>
#include "oracle.inc"
#include "v6_fp16_attention.h"

enum { CAP = 128, WIDTH = 64, KV_COUNT = 4, QUERY_COUNT = 12, OUT = QUERY_COUNT * WIDTH };
static const int live_cases[] = {4, 8, 16, 32, 64, 96, 127, 128};
static _Alignas(64) uint16_t keys[KV_COUNT * CAP * WIDTH], values[KV_COUNT * CAP * WIDTH];
static _Alignas(64) float query[OUT], want[OUT], result[OUT], scores[3 * CAP];

static uint32_t next_bits(uint32_t *r)
{
    *r = *r * UINT32_C(1664525) + UINT32_C(1013904223);
    return *r >> 9;
}

static uint16_t half_fixture(uint32_t bits, int i)
{
    static const uint16_t corners[] = {0, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400};
    if (i < 8)
        return corners[i];
    return (uint16_t)((bits & 0x8000) | (0x3000 + ((bits >> 5) & 0x0fff)));
}

static void prepare(int capacity, uint32_t seed)
{
    for (int i = 0; i < KV_COUNT * capacity * WIDTH; ++i) {
        keys[i] = half_fixture(next_bits(&seed), i % (WIDTH * 7));
        values[i] = half_fixture(next_bits(&seed), i % (WIDTH * 5));
    }
    for (int i = 0; i < OUT; ++i) {
        const int code = (int)(next_bits(&seed) & 255) - 128;
        query[i] = code * 0x1p-7f;
    }
}

static unsigned mismatches(void)
{
    unsigned bad = 0;
    for (int i = 0; i < OUT; ++i) {
        uint32_t a, b;
        memcpy(&a, &want[i], sizeof(a));
        memcpy(&b, &result[i], sizeof(b));
        bad += a != b;
    }
    return bad;
}
