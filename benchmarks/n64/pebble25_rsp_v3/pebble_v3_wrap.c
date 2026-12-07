#include "pebble_v3_wrap.h"

#include <libdragon.h>
#include <rspq.h>

/* One overlay, one validated kernel entry: the T64TIL03 group command. */
DEFINE_RSP_UCODE(rsp_pebble_tile_v3);

enum { CMD_TILE_GEMV_V3 = 0, CMD_TILE_GEMV_V3_TAIL = 1,
       CMD_TILE_GEMV_V3_2D = 2, CMD_TILE_GEMV_V3_TAIL_2D = 3 };

#define PHYS24(p) (((uint32_t)(uintptr_t)(p)) & 0x00FFFFFFu)

static uint32_t overlay_id;

void pebble_v3_init(void)
{
    rspq_init();
    overlay_id = rspq_overlay_register(&rsp_pebble_tile_v3);
}

static int submit(const void *records, uint32_t nblocks, const void *x16,
                  void *out, bool fenced, bool tail, bool two)
{
    if (overlay_id == 0u || nblocks == 0u || nblocks > 0xFFFFu)
        return -1;

    const int cmd = tail ? (two ? CMD_TILE_GEMV_V3_TAIL_2D
                                : CMD_TILE_GEMV_V3_TAIL)
                         : (two ? CMD_TILE_GEMV_V3_2D : CMD_TILE_GEMV_V3);
    rspq_write(overlay_id, cmd,
               PHYS24(records), nblocks, PHYS24(out), PHYS24(x16));
    const int fence = fenced ? rspq_syncpoint_new() : 0;
    rspq_flush();
    return fence;
}

int pebble_v3_submit(const void *records, uint32_t nblocks, const void *x16,
                     void *out)
{
    return submit(records, nblocks, x16, out, false, false, false);
}

int pebble_v3_submit_tail(const void *records, uint32_t nblocks,
                          const void *x16, void *out)
{
    return submit(records, nblocks, x16, out, false, true, false);
}

int pebble_v3_submit_2d(const void *records, uint32_t nblocks,
                        const void *x16, void *out)
{
    return submit(records, nblocks, x16, out, false, false, true);
}

int pebble_v3_submit_tail_2d(const void *records, uint32_t nblocks,
                             const void *x16, void *out)
{
    return submit(records, nblocks, x16, out, false, true, true);
}

int pebble_v3_submit_fenced(const void *records, uint32_t nblocks,
                            const void *x16, void *out)
{
    return submit(records, nblocks, x16, out, true, false, false);
}

int pebble_v3_submit_fenced_tail(const void *records, uint32_t nblocks,
                                 const void *x16, void *out)
{
    return submit(records, nblocks, x16, out, true, true, false);
}

int pebble_v3_submit_fenced_2d(const void *records, uint32_t nblocks,
                               const void *x16, void *out)
{
    return submit(records, nblocks, x16, out, true, false, true);
}

int pebble_v3_submit_fenced_tail_2d(const void *records, uint32_t nblocks,
                                    const void *x16, void *out)
{
    return submit(records, nblocks, x16, out, true, true, true);
}

bool pebble_v3_ready(int fence)
{
    return rspq_syncpoint_check(fence);
}

void pebble_v3_wait_fence(int fence)
{
    rspq_syncpoint_wait(fence);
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
