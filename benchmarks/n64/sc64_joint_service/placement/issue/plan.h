#include <stdbool.h>
#include <stdint.h>

enum {
    ROM_START = 0x10080000, ROM_END = 0x10480000, PAGE = 0x20000,
    DRAM0 = 0x600000, DRAM1 = 0x620000, GUARD = 2048, WIDTH = 27648,
    ARENA_BYTES = DRAM1 + WIDTH + GUARD,
    SLOTS = 288, BASE_SLOTS = 69, VALID = BASE_SLOTS + 213,
    PASSES = 4, ARMS = 15, CASES = PASSES * ARMS, REPS = 16,
    BLOCKS = 8, ITERATIONS = 1024,
};

#include "oracle.h"

#define INVALID UINT32_MAX
#define SEED UINT32_C(0x2ddd944f)

enum arm { ALU, DIRECT, TABLE, INLINE, SYNC };
typedef struct {
    unsigned pass, shape;
    enum arm arm;
    uint32_t cart0, cart1, dram;
    unsigned bytes0, bytes1, slot, first;
} plan;

typedef struct {
    unsigned words, bad, before, after;
} check;

static uint32_t seam(unsigned bank)
{
    return bank ? 0x10200000 : 0x10100000;
}

static uint32_t whole_cart(unsigned bank, unsigned shape)
{
    static const int displacement[] = {16384, -20480, -13312};
    return seam(bank) + displacement[shape - 1];
}

static unsigned whole_slot(unsigned bank, unsigned shape)
{
    static const unsigned slots[] = {17, 113, 208};
    return slots[shape - 1] + bank;
}

static uint32_t slot_cart(unsigned slot)
{
    if (slot >= VALID)
        return INVALID;
    for (unsigned shape = 1; shape <= 3; ++shape)
        for (unsigned bank = 0; bank <= 1; ++bank)
            if (slot == whole_slot(bank, shape))
                return whole_cart(bank, shape);
    return 0x10220000 + slot * 0x2000;
}

static plan make_plan(unsigned id)
{
    static const unsigned left[] = {14336, 1024, 14848, 1536};
    const unsigned pass = id / ARMS;
    const unsigned bank = pass == 1 || pass == 2;
    const unsigned order = bank ? ARMS - 1 - id % ARMS : id % ARMS;
    const unsigned shape = (order + 1) / 2;
    plan p = {.pass=pass, .shape=shape, .dram=bank ? DRAM1 : DRAM0,
              .slot=SLOTS, .first=BLOCKS};
    if (!shape)
        return p;
    if (shape <= 3) {
        p.arm = order & 1 ? DIRECT : TABLE;
        p.slot = whole_slot(bank, shape);
        p.cart0 = whole_cart(bank, shape);
        p.bytes0 = WIDTH;
        return p;
    }
    p.arm = order & 1 ? INLINE : SYNC;
    p.cart0 = seam(bank) + 0x4000;
    p.cart1 = seam(bank) + 0x28000;
    p.bytes0 = left[shape - 4];
    p.bytes1 = WIDTH - p.bytes0;
    if (p.arm == INLINE) {
        const unsigned rounded = (BLOCKS * p.bytes0 + WIDTH / 2) / WIDTH;
        p.first = rounded < 1 ? 1 : rounded >= BLOCKS ? BLOCKS - 1 : rounded;
    }
    return p;
}

static bool rom_range(uint32_t cart, unsigned bytes)
{
    return bytes && !((cart | bytes) & 7) && cart >= ROM_START &&
           cart < ROM_END && bytes <= ROM_END - cart;
}

static bool crosses(uint32_t cart, unsigned bytes)
{
    return bytes && cart / PAGE != (cart + bytes - 1) / PAGE;
}

static bool safe(plan p)
{
    if ((p.dram != DRAM0 && p.dram != DRAM1) || !p.first || p.first > BLOCKS)
        return false;
    if (p.arm == ALU)
        return !p.cart0 && !p.cart1 && !p.bytes0 && !p.bytes1;
    if (!rom_range(p.cart0, p.bytes0) || p.bytes0 + p.bytes1 != WIDTH)
        return false;
    if (!p.bytes1)
        return !p.cart1 && p.slot < VALID && slot_cart(p.slot) == p.cart0 &&
               crosses(p.cart0, p.bytes0) == (p.shape == 2 || p.shape == 3);
    return rom_range(p.cart1, p.bytes1) && p.cart0 + p.bytes0 <= p.cart1 &&
           !crosses(p.cart0, p.bytes0) && !crosses(p.cart1, p.bytes1);
}

static void check_span(volatile uint32_t *target, unsigned words, unsigned first,
                       uint32_t cart, bool seed, unsigned *bad)
{
    for (unsigned i = 0; i < words; ++i) {
        const uint32_t expected = cart ? word_at(cart + i*4) : guard_word(first+i);
        if (seed)
            target[i] = cart ? ~expected : expected;
        else
            *bad += target[i] != expected;
    }
}

/* Use the cross27 oracle for both independent PI sources and outer guards.
   ALU-only verifies the entire nominal payload span as a guard. */
static check buffer(volatile uint32_t *target, plan p, bool seed)
{
    check r = {.words=(p.bytes0 + p.bytes1) / 4};
    check_span(target - GUARD/4, GUARD/4, 0, 0, seed, &r.before);
    check_span(target, p.bytes0/4, 0, p.cart0, seed, &r.bad);
    check_span(target + p.bytes0/4, p.bytes1/4, 0, p.cart1, seed, &r.bad);
    check_span(target + r.words, (WIDTH + GUARD)/4 - r.words, GUARD/4 + r.words,
               0, seed, &r.after);
    return r;
}
