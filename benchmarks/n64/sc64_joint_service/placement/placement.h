/* PI-only matched controls. Flip bit 21 of the payload-relative address. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    PI_CART = 0x10080000, PI_SIZE = 0x400000, SWAP = PI_SIZE / 2,
    PAD = 2048, SMALL = 16384, LARGE = 65536, MAX_FRAGMENTS = PI_SIZE / SMALL,
    PREFERRED = 0x58000, EXTRA = 0x40000,
};
_Static_assert(SWAP % LARGE == 0 && LARGE % SMALL == 0 && SMALL % PAD == 0 &&
               PREFERRED % PAD == 0 && PI_CART % 131072 == 0, "aligned half swap");
typedef struct { const char *name; unsigned chunk, mask; char phase; } arm;
static const arm arms[] = {
    {"16A0_0", SMALL,0,'A'}, {"16A2_1", SMALL,SWAP,'A'},
    {"16B2_2", SMALL,SWAP,'B'}, {"16B0_3", SMALL,0,'B'},
    {"64B0_4", LARGE,0,'B'}, {"64B2_5", LARGE,SWAP,'B'},
    {"64A2_6", LARGE,SWAP,'A'}, {"64A0_7", LARGE,0,'A'},
    {"64A0_8", LARGE,0,'A'}, {"64A2_9", LARGE,SWAP,'A'},
    {"64B2_10", LARGE,SWAP,'B'}, {"64B0_11", LARGE,0,'B'},
    {"16B0_12", SMALL,0,'B'}, {"16B2_13", SMALL,SWAP,'B'},
    {"16A2_14", SMALL,SWAP,'A'}, {"16A0_15", SMALL,0,'A'},
};
enum { CASES = sizeof(arms) / sizeof(arms[0]) };

#include "pattern.h"

static uint32_t choose_base(uint32_t initial)
{
    uint32_t low = initial + PAD;
    return low <= PREFERRED && PREFERRED - low <= EXTRA ? PREFERRED : low;
}

static unsigned phase_line(char phase, uint32_t v_start, unsigned v_sync)
{
    const unsigned first = (v_start >> 16) & 1023, end = v_start & 1023;
    unsigned line = phase == 'A' ? first + 48 : end + 58;
    line += line & 1; /* progressive VI increments in pairs */
    if (end <= first || end >= v_sync || line >= v_sync ||
        (phase == 'A' ? line >= end : line <= end))
        return 0;
    return line;
}

/* Always poison the complement of the selected layout, including the seam. */
static void poison(uint32_t *dst, unsigned mask)
{
    memset(dst - PAD/4, 0xa6, PAD);
    memset(dst + PI_SIZE/4, 0x59, PAD);
    for (unsigned j = 0; j < PI_SIZE/4; ++j)
        dst[j] = ~pattern(j ^ (mask/4));
}

static void check(const uint32_t *dst, unsigned mask, unsigned *bad, unsigned *guard)
{
    for (unsigned j = 0; j < PI_SIZE/4; ++j)
        *bad += dst[j] != pattern(j ^ (mask/4));
    for (int i = 0; i < PAD/4; ++i) {
        *guard += dst[i-PAD/4] != 0xa6a6a6a6u;
        *guard += dst[PI_SIZE/4+i] != 0x59595959u;
    }
}
