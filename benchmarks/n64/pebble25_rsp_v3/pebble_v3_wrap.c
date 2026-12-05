#include "pebble_v3_wrap.h"

#include <libdragon.h>
#include <rspq.h>

/* One overlay, one validated kernel entry: the T64TIL03 group command. */
DEFINE_RSP_UCODE(rsp_pebble_tile_v3);

enum { CMD_TILE_GEMV_V3 = 0 };

#define PHYS24(p) (((uint32_t)(uintptr_t)(p)) & 0x00FFFFFFu)

static uint32_t overlay_id;

void pebble_v3_init(void)
{
    rspq_init();
    overlay_id = rspq_overlay_register(&rsp_pebble_tile_v3);
}

int pebble_v3_submit(const void *records, uint32_t nblocks, const void *x16,
                     void *out)
{
    if (overlay_id == 0u || nblocks == 0u || nblocks > 0xFFFFu)
        return -1;

    rspq_write(overlay_id, CMD_TILE_GEMV_V3, PHYS24(records), nblocks,
               PHYS24(out), PHYS24(x16));
    rspq_flush();
    return 0;
}

void pebble_v3_wait(void)
{
    rspq_wait();
}

int pebble_v3_run(const void *records, uint32_t nblocks, const void *x16,
                  void *out)
{
    if (pebble_v3_submit(records, nblocks, x16, out) != 0)
        return -1;
    pebble_v3_wait();
    return 0;
}
