/* Fixed addresses are physical. All CPU accesses stay inside one live allocation. */
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
enum {
    PAD = 2048, REGION = 0x70000, ALLOCATION = 0x710000,
    A = 0x292a00, B = 0x2dda40, C = 0x700000, SCREEN = 640*240*2,
    WINDOW0 = 0x60000, WINDOW2 = 0x210000, WINDOW3 = 0x340000, WINDOW6 = 0x62c000,
    PI_CART = 0x10080000, PAGE = 131072, PAGES = 16,
    MAX_TRANSFERS = 64, TARGET_LINE = 194, CASES = 72
};
_Static_assert(WINDOW0 + REGION + PAD <= WINDOW2 - PAD &&
               WINDOW2 + REGION + PAD <= A - PAD && A + SCREEN + 64 == B &&
               B + SCREEN + PAD <= WINDOW3 - PAD &&
               WINDOW3 + REGION + PAD <= WINDOW6 - PAD &&
               WINDOW6 + REGION + PAD <= C - PAD, "guarded address map");
static const uint32_t frames[] = {A, B, C};
static const uint32_t windows[] = {WINDOW0, WINDOW2, WINDOW3, WINDOW6};

typedef struct { unsigned bytes, per_page, stride; } geometry;
static const geometry widths[] = {
    {27648, 4, 28672}, {80640, 1, 81920}, {52224, 2, 53248}
};
typedef struct {
    unsigned frame, rotation, count, bytes, per_page, stride;
} plan;
typedef struct { uint32_t cart, dram; } transfer;
static transfer jobs[MAX_TRANSFERS];

static plan build_plan(unsigned arm)
{
    unsigned order = arm < CASES/2 ? arm : CASES - 1 - arm;
    const geometry *g = &widths[order / 12];
    plan p = {order % 3, (order / 3) % 4, PAGES * g->per_page, g->bytes, g->per_page, g->stride};
    for (unsigned i = 0; i < p.count; ++i) {
        jobs[i].cart = PI_CART + (i / p.per_page) * PAGE + (i % p.per_page) * p.stride;
        jobs[i].dram = windows[(i + p.rotation) % 4] + (i / 4) * p.stride;
    }
    return p;
}

#include "pattern.h"

static uint8_t *arena;
static uint32_t base;
static const uint16_t *hud;
static inline uint8_t *at(uint32_t phys) { return arena + (phys - base); }

static bool fits(uint32_t first, uint32_t memory, uint32_t original)
{
    return !(first & (PAD-1)) && first <= WINDOW0 - PAD &&
           C + SCREEN + PAD <= first + ALLOCATION && first + ALLOCATION <= memory &&
           original && original < first && original + 320*128*2 <= first;
}

/* Each complete destination is initialized before use. Intra-stride padding,
 * untouched slots and both 2 KiB edges are checked beyond the requested bytes. */
static unsigned sentinel(uint8_t *address, unsigned bytes, bool setup)
{
    const uint32_t magic = 0xbadcafe5;
    uint32_t *d = (uint32_t *)address;
    unsigned errors = 0;
    for (unsigned i = 0; i < bytes/4; ++i) {
        if (setup)
            d[i] = magic;
        else
            errors += d[i] != magic;
    }
    return errors;
}

typedef struct { unsigned pi_bad, pi_guard, frame_bad, frame_guard; } result;

static void windows_check(const plan *p, bool setup, result *r)
{
    for (unsigned slot = 0; slot < 4; ++slot) {
        uint8_t *start = at(windows[slot]);
        r->pi_guard += sentinel(start - PAD, PAD, setup);
        unsigned used = 0;
        for (unsigned i = (slot + 4 - p->rotation) % 4; i < p->count; i += 4) {
            uint32_t *d = (uint32_t *)(start + used);
            const uint32_t index = (jobs[i].cart - PI_CART) / 4;
            for (unsigned j = 0; j < p->bytes / 4; ++j) {
                uint32_t expected = pattern(index + j);
                if (setup)
                    d[j] = ~expected;
                else
                    r->pi_bad += d[j] != expected;
            }
            r->pi_guard += sentinel(start + used + p->bytes, p->stride - p->bytes, setup);
            used += p->stride;
        }
        r->pi_guard += sentinel(start + used, REGION + PAD - used, setup);
    }
}

/* Display the same status band at all three origins, doubled horizontally,
 * with deterministic top and bottom bars. The two real frames share a 64 B gap. */
static void frames_check(bool setup, result *r)
{
    r->frame_guard += sentinel(at(A-PAD), PAD, setup);
    r->frame_guard += sentinel(at(A+SCREEN), 64, setup);
    r->frame_guard += sentinel(at(B+SCREEN), PAD, setup);
    r->frame_guard += sentinel(at(C-PAD), PAD, setup);
    r->frame_guard += sentinel(at(C+SCREEN), PAD, setup);
    for (unsigned f = 0; f < 3; ++f) {
        uint32_t *d = (uint32_t *)at(frames[f]);
        for (int y = 0; y < 240; ++y) {
            const uint16_t *line = y >= 56 && y < 184 ? hud + (y-56) * 320 : NULL;
            for (unsigned x = 0; x < 320; ++x) {
                const uint32_t pixel = line ? line[x] : 0x1085u;
                const uint32_t pair = (pixel << 16) | pixel;
                if (setup)
                    *d = pair;
                else
                    r->frame_bad += *d != pair;
                ++d;
            }
        }
    }
}

static bool passed(const result *r)
{
    return !(r->pi_bad || r->pi_guard || r->frame_bad || r->frame_guard);
}
