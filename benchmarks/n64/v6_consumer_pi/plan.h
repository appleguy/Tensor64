#ifndef V6_PI_PLAN_H
#define V6_PI_PLAN_H

#include <stdbool.h>
#include <stdint.h>

enum {
    SOURCE_OFFSET = 0x00081000, CART = 0x10081000, TARGET = 0x00600040,
    CAPACITY = 65536, GUARD = 64, PAGE = 131072,
    RESERVATION = TARGET + CAPACITY + GUARD, SHAPES_PI = 4,
};
static const unsigned lengths[SHAPES_PI] = {28416,18944,26880,65536};

static bool legal(unsigned cart, unsigned dram, unsigned len)
{
    return cart == CART && dram == TARGET && len &&
           len <= CAPACITY && !(len & 15u) &&
           (cart & (PAGE-1u)) + len <= PAGE &&
           dram + len + GUARD <= RESERVATION;
}

static uint32_t pattern_pi(unsigned word)
{
    return ((uint32_t)word * 0x9e3779b9u) ^ 0xe1247a55u;
}

typedef struct { unsigned bad, before, after, digest; } pi_check;

static pi_check inspect(volatile uint32_t *arena, unsigned len, bool fill)
{
    pi_check c = {.digest = 2166136261u};
    for (unsigned i = 0; i < GUARD/4; ++i) {
        if (fill) {
            arena[i] = 0x55773311u ^ i;
            arena[GUARD/4 + CAPACITY/4 + i] = 0xaa88cceeu ^ i;
        } else {
            c.before += arena[i] != (0x55773311u ^ i);
            c.after += arena[GUARD/4 + CAPACITY/4 + i] != (0xaa88cceeu ^ i);
        }
    }
    for (unsigned i = 0; i < CAPACITY/4; ++i) {
        uint32_t expected = pattern_pi(i);
        if (i >= len/4 || fill)
            expected = ~expected;
        if (fill)
            arena[GUARD/4+i] = expected;
        else {
            uint32_t got = arena[GUARD/4+i];
            c.bad += got != expected;
            c.digest = (c.digest ^ got) * 16777619u;
        }
    }
    return c;
}

#endif
