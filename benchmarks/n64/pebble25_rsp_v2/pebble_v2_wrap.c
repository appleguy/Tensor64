#include "pebble_v2_wrap.h"

#include <libdragon.h>
#include <rspq.h>
#include <string.h>

#include "pebble_v2_coef.h"
#include "pebble_v2_tile.h"

/* One overlay per bit width: each carries exactly one validated kernel entry,
 * so the overlay code fits IMEM.  The wrapper still issues ONE RSPQ command
 * per matrix slice (design rule: one command per matrix). */
DEFINE_RSP_UCODE(rsp_pebble_tile_v2_b4);
DEFINE_RSP_UCODE(rsp_pebble_tile_v2_b5);
DEFINE_RSP_UCODE(rsp_pebble_tile_v2_b6);

enum { CMD_TILE_GEMV_V2 = 0 };

#define PHYS24(p) (((uint32_t)(uintptr_t)(p)) & 0x00FFFFFFu)

static uint32_t overlay_id[3]; /* index bits - 4 */
static uint8_t coef_buf[PEBBLE_V2_MAX_GROUPS * PEBBLE_V2_COEF_BYTES]
    __attribute__((aligned(16)));
uint32_t dbg_words, dbg_cmd[8];
static uint8_t raw_out[PEBBLE_V2_MAX_GROUPS * PEBBLE_V2_MAX_BLOCKS * 32]
    __attribute__((aligned(16)));

void pebble_v2_init(void)
{
    rspq_init();
    overlay_id[0] = rspq_overlay_register(&rsp_pebble_tile_v2_b4);
    overlay_id[1] = rspq_overlay_register(&rsp_pebble_tile_v2_b5);
    overlay_id[2] = rspq_overlay_register(&rsp_pebble_tile_v2_b6);
}

int pebble_v2_run(int bits, const uint8_t *blocks, uint32_t nblocks,
                  uint32_t ngroups, const int8_t *x, int32_t *out)
{
    if (bits != 4 && bits != 5 && bits != 6)
        return -1;
    if (nblocks == 0 || nblocks > PEBBLE_V2_MAX_BLOCKS)
        return -1;
    if (ngroups == 0 || ngroups > PEBBLE_V2_MAX_GROUPS)
        return -1;

    for (uint32_t g = 0; g < ngroups; ++g)
        if (pebble_v2_coef_table(bits, x + PEBBLE_V2_GROUP_COLS * g,
                                 coef_buf + PEBBLE_V2_COEF_BYTES * g))
            return -1;

    const size_t in_bytes = (size_t)pebble_v2_block_bytes(bits) * nblocks * ngroups;
    const size_t raw_bytes = (size_t)nblocks * ngroups * 32;

    /* Write back + invalidate before every PI DMA (commit 57fd2bd4f rule). */
    data_cache_hit_writeback((void *)blocks, in_bytes);
    data_cache_hit_writeback(coef_buf, PEBBLE_V2_COEF_BYTES * ngroups);
    data_cache_hit_writeback_invalidate(raw_out, raw_bytes);

    extern volatile uint32_t *rspq_cur_pointer;
    volatile uint32_t *p0 = rspq_cur_pointer;
    rspq_write(overlay_id[bits - 4], CMD_TILE_GEMV_V2,
               PHYS24(blocks), nblocks, ngroups,
               PHYS24(coef_buf), PHYS24(raw_out), (uint32_t)bits);
    dbg_words = (uint32_t)(rspq_cur_pointer - p0);
    for (int q = 0; q < 8; ++q) dbg_cmd[q] = p0[q];
    rspq_flush();
    rspq_wait();
    data_cache_hit_invalidate(raw_out, raw_bytes);

    for (uint32_t g = 0; g < ngroups; ++g)
        for (uint32_t b = 0; b < nblocks; ++b) {
            const uint8_t *p = raw_out + ((size_t)g * nblocks + b) * 32;
            for (int r = 0; r < PEBBLE_V2_ROWS_PER_BLOCK; ++r) {
                const uint32_t lo = ((uint32_t)p[2 * r] << 8) | p[2 * r + 1];
                const uint32_t hi = ((uint32_t)p[16 + 2 * r] << 8) | p[16 + 2 * r + 1];
                const uint32_t v = (hi << 16) | lo;
                const size_t idx = ((size_t)g * nblocks + b) * PEBBLE_V2_ROWS_PER_BLOCK + r;
                memcpy(&out[idx], &v, sizeof v);
            }
        }
    return 0;
}

const uint8_t *pebble_v2_last_raw(void)
{
    return raw_out;
}

uint32_t pebble_v2_overlay_id(int i)
{
    return (i >= 0 && i < 3) ? overlay_id[i] : 0xFFFFFFFFu;
}
