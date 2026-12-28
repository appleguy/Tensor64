#include <stdbool.h>
#include <stdint.h>
#include "pattern.h"

enum {
    ROM_START = 0x10080000, ROM_END = 0x10480000, PAGE = 0x20000,
    DRAM = 0x600000, GUARD = 2048, MAX_BYTES = 52224,
    ARENA_BYTES = DRAM + MAX_BYTES + GUARD,
    SHAPES = 9, PASSES = 4, CASES = SHAPES * PASSES * 3,
};

enum arm { PLAIN, CROSS, SPLIT };
typedef struct {
    unsigned bytes, left;
} shape;

static const shape shapes[SHAPES] = {
    {27648,20480}, {27648,13312}, {27648,6144},
    {18432,8192}, {18432,10240}, {26880,1280},
    {26880,24832}, {27648,4096}, {52224,4096},
};
typedef struct {
    unsigned pass, shape, bytes, left, fragments;
    enum arm arm;
    uint32_t cart, seam;
} plan;

typedef struct {
    uint32_t cart, dram;
    unsigned bytes;
} fragment;

typedef struct {
    unsigned bad, before, after;
} check;

static plan make_plan(unsigned id)
{
    static const enum arm order[PASSES][3] = {
        {PLAIN,CROSS,SPLIT}, {SPLIT,PLAIN,CROSS},
        {CROSS,PLAIN,SPLIT}, {SPLIT,CROSS,PLAIN},
    };
    const unsigned pass = id / (3 * SHAPES);
    const unsigned index = id / 3 % SHAPES;
    const unsigned k = pass < 2 ? index : SHAPES - 1 - index;
    const enum arm arm = order[pass][id % 3];
    const uint32_t seam = pass == 0 || pass == 3 ? 0x10100000 : 0x10200000;
    const shape s = shapes[k];
    return (plan){pass, k, s.bytes, s.left, arm == SPLIT ? 2 : 1, arm,
                  seam - s.left - (arm == PLAIN ? PAGE/2 : 0), seam};
}

static fragment make_fragment(plan p, unsigned part)
{
    if (part)
        return (fragment){p.cart + p.left, DRAM + p.left, p.bytes - p.left};
    return (fragment){p.cart, DRAM, p.arm == SPLIT ? p.left : p.bytes};
}

static bool safe(plan p)
{
    if (!p.left || p.left >= p.bytes || p.bytes > MAX_BYTES ||
        ((p.left | p.bytes | p.cart) & 7) ||
        (p.seam & (PAGE - 1)) || p.cart < ROM_START || p.cart + p.bytes > ROM_END)
        return false;
    if (p.arm == PLAIN)
        return p.cart + p.left + PAGE/2 == p.seam && p.cart + p.bytes <= p.seam &&
               p.cart >= p.seam - PAGE;
    return p.cart + p.left == p.seam &&
           p.cart >= p.seam - PAGE && p.cart + p.bytes <= p.seam + PAGE;
}

static uint32_t word_at(uint32_t addr)
{
    return pattern((addr - ROM_START) / 4);
}

static uint32_t guard_word(unsigned index)
{
    return 0x9bc58e17u ^ (0x9e3779b1u * index);
}

static check buffer(volatile uint32_t *target, plan p, bool seed)
{
    check r = {0};
    for (unsigned i = 0; i < GUARD / 4; ++i) {
        const uint32_t expected = guard_word(i);
        volatile uint32_t *word = target - GUARD/4 + i;
        if (seed)
            *word = expected;
        else
            r.before += *word != expected;
    }
    for (unsigned i = 0; i < p.bytes / 4; ++i) {
        const uint32_t expected = word_at(p.cart + i*4);
        if (seed)
            target[i] = ~expected;
        else
            r.bad += target[i] != expected;
    }
    /* Check all unused bytes in the reserved target, including the inner
       boundary of every short transfer. */
    for (unsigned i = p.bytes / 4; i < (MAX_BYTES + GUARD) / 4; ++i) {
        const uint32_t expected = guard_word(i + GUARD/4);
        if (seed)
            target[i] = expected;
        else
            r.after += target[i] != expected;
    }
    return r;
}
