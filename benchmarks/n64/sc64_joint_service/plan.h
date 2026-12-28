/* Fixed read-only file extents and cart offsets for Image C. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    MIX_SECTOR = 512, MIX_SECTORS = 2048, MIX_BYTES = MIX_SECTOR * MIX_SECTORS,
    MIX_SLAB = 128, MIX_GUARD = 16, MIX_WINDOWS = 2, MIX_JOBS = 16,
    MIX_SL_CTL = 0x1fff0050, MIX_SL_TAIL = 0x1fff0054, MIX_SL_RING = 0x1fff0800,
    MIX_OPEN = 0x6201, MIX_CLOSE = 0x6202,
    PAGE_BYTES = 256 * MIX_SECTOR, STRIPE = MIX_SLAB * MIX_SECTOR,
    PI_CART = 0x10080000, PI_SIZE = 4 * 1024 * 1024, PAD = 2048,
    SD_DELAY = 4000000, LONG_CHUNK = 65536, SHORT_CHUNK = 16384,
    MAX_FRAGMENTS = PI_SIZE / SHORT_CHUNK,
};
_Static_assert(MIX_JOBS * PAGE_BYTES == MIX_WINDOWS * MIX_BYTES && MIX_JOBS < 63,
               "one bounded publication");
_Static_assert(PI_CART % PAGE_BYTES == 0 && PAGE_BYTES % LONG_CHUNK == 0 &&
               LONG_CHUNK % SHORT_CHUNK == 0 && SHORT_CHUNK % PAD == 0,
               "aligned PI transfers within one 128 KiB PI page");

static const unsigned mixed_offsets[MIX_WINDOWS] = {4896, 7344};
static const uint32_t mixed_cart[MIX_WINDOWS] = {0x02000000, 0x02140000};
typedef struct { const char *name; unsigned jobs, chunk; } arm;
static const arm arms[] = {
    {"s_0",16,0}, {"p64_1",0,LONG_CHUNK}, {"j64_2",16,LONG_CHUNK},
    {"p16_3",0,SHORT_CHUNK}, {"j16_4",16,SHORT_CHUNK},
    {"j16_5",16,SHORT_CHUNK}, {"p16_6",0,SHORT_CHUNK},
    {"j64_7",16,LONG_CHUNK}, {"p64_8",0,LONG_CHUNK}, {"s_9",16,0},
};
enum { CASES = sizeof(arms) / sizeof(arms[0]) };

static void descriptors(uint32_t *words, const uint32_t lba[MIX_WINDOWS])
{
    for (unsigned w = 0; w < MIX_WINDOWS; ++w) {
        for (unsigned off = 0; off < MIX_BYTES; off += PAGE_BYTES) {
            *words++ = 0xff5;  /* 256 sectors, card to SDRAM */
            *words++ = mixed_cart[w] + off;
            *words++ = PAGE_BYTES;
            *words++ = lba[w] + off / MIX_SECTOR;
        }
    }
}

/* Bijective, including address bit 0 of the word index. */
static inline uint32_t pattern(uint32_t index)
{
    uint32_t v = 0x4a6f696eu + index * 0x9e3779b1u;
    return v ^ (v >> 16);
}

static void pi_prefill(uint32_t *dst)
{
    memset(dst - PAD / 4, 0xa6, PAD);
    for (unsigned i = 0; i < PI_SIZE / 4; ++i)
        dst[i] = ~pattern(i);
    memset(dst + PI_SIZE / 4, 0x59, PAD);
}

static void pi_check(const uint32_t *dst, bool read, unsigned *bad, unsigned *guard)
{
    for (unsigned i = 0; i < PI_SIZE / 4; ++i)
        *bad += dst[i] != (read ? pattern(i) : ~pattern(i));
    for (int i = 0; i < PAD / 4; ++i) {
        *guard += dst[i-PAD/4] != 0xa6a6a6a6u;
        *guard += dst[PI_SIZE/4+i] != 0x59595959u;
    }
}

/* Find a stock A stripe that witnesses any skipped sector in either window. */
static unsigned poison_stripe(uint8_t *const oracle[MIX_WINDOWS])
{
    for (unsigned from = 1; from + MIX_SLAB <= MIX_SECTORS; ++from) {
        bool distinct = true;
        for (unsigned w = 0; w < MIX_WINDOWS && distinct; ++w) {
            for (unsigned s = 0; s < MIX_SECTORS; ++s) {
                if (!memcmp(oracle[0] + (from + s % MIX_SLAB) * MIX_SECTOR,
                            oracle[w] + s * MIX_SECTOR, MIX_SECTOR)) {
                    distinct = false;
                    break;
                }
            }
        }
        if (distinct)
            return from;
    }
    return 0;
}
