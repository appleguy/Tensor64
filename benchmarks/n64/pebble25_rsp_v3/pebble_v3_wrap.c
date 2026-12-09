#include "pebble_v3_wrap.h"

#include <libdragon.h>
#include <rspq.h>

/* One overlay, one validated kernel entry: the T64TIL03 group command. */
DEFINE_RSP_UCODE(rsp_pebble_tile_v3);

/* The command ids follow the overlay header order.  The T64TIL06 commands
 * are appended after the TIL05 set so a non-TIL06 pack keeps ids 0..3. */
enum { CMD_TILE_GEMV_V3 = 0, CMD_TILE_GEMV_V3_TAIL = 1,
       CMD_TILE_GEMV_V3_2D = 2, CMD_TILE_GEMV_V3_TAIL_2D = 3,
#if PEBBLE_TIL06
       CMD_TILE_GEMV_V3_4 = 4, CMD_TILE_GEMV_V3_TAIL_4 = 5,
       CMD_TILE_GEMV_V3_2D_4 = 6, CMD_TILE_GEMV_V3_TAIL_2D_4 = 7,
#endif
     };

#define PHYS24(p) (((uint32_t)(uintptr_t)(p)) & 0x00FFFFFFu)

static uint32_t overlay_id;

#ifdef T64_GUEST
/* Crash forensics: the stock crash screen needs ~600 KB of heap that the ring
 * has already taken, so it dies in display_init and hides the real fault.
 * Dump the RSP snapshot over the debug channel instead: PC, GPRs and the
 * instruction words around the PC, all readable from state->imem. */
static void pb3_crash_dump(rsp_snapshot_t *st)
{
    uint32_t i;
    debugf("T64BENCH,RSPCRASH,pc=%08lx,status=%08lx\n",
           (unsigned long)st->pc, (unsigned long)st->cop0[4]);
    for (i = 0; i < 32u; i++)
        debugf("T64BENCH,RSPREG,r%lu=%08lx\n", (unsigned long)i,
               (unsigned long)st->gpr[i]);
    for (i = 0; i < 12u; i++) {
        uint32_t a = ((st->pc & 0xFFFu) & ~3u) + (i * 4u) - 16u;
        a &= 0xFFFu;
        uint32_t w = ((uint32_t)st->imem[a] << 24) |
                     ((uint32_t)st->imem[a + 1u] << 16) |
                     ((uint32_t)st->imem[a + 2u] << 8) |
                     (uint32_t)st->imem[a + 3u];
        debugf("T64BENCH,RSPCODE,addr=%03lx,w=%08lx\n", (unsigned long)a,
               (unsigned long)w);
    }
}
#endif

#ifdef T64_GUEST
/* libdragon's rspq ucode is the one loaded while commands run, so its crash
 * handler is the one that fires; the overlay's own handler never runs. */
extern rsp_ucode_t rsp_queue;
#endif

void pebble_v3_init(void)
{
    rspq_init();
#ifdef T64_GUEST
    rsp_queue.crash_handler = pb3_crash_dump;
    rsp_pebble_tile_v3.crash_handler = pb3_crash_dump;
#endif
    overlay_id = rspq_overlay_register(&rsp_pebble_tile_v3);
}

static int submit(const void *records, uint32_t nblocks, const void *x16,
                  void *out, bool fenced, bool tail, bool two, uint32_t bits)
{
    int cmd;

    if (overlay_id == 0u || nblocks == 0u || nblocks > 0xFFFFu)
        return -1;

#if PEBBLE_TIL06
    if (bits == 4u) {
        cmd = tail ? (two ? CMD_TILE_GEMV_V3_TAIL_2D_4 : CMD_TILE_GEMV_V3_TAIL_4)
                   : (two ? CMD_TILE_GEMV_V3_2D_4 : CMD_TILE_GEMV_V3_4);
        rspq_write(overlay_id, cmd,
                   PHYS24(records), nblocks, PHYS24(out), PHYS24(x16));
        const int fence = fenced ? rspq_syncpoint_new() : 0;
        rspq_flush();
        return fence;
    }
#endif
    (void)bits;
    cmd = tail ? (two ? CMD_TILE_GEMV_V3_TAIL_2D : CMD_TILE_GEMV_V3_TAIL)
               : (two ? CMD_TILE_GEMV_V3_2D : CMD_TILE_GEMV_V3);
    rspq_write(overlay_id, cmd,
               PHYS24(records), nblocks, PHYS24(out), PHYS24(x16));
    const int fence = fenced ? rspq_syncpoint_new() : 0;
    rspq_flush();
    return fence;
}

int pebble_v3_submit(const void *records, uint32_t nblocks, const void *x16,
                     void *out, uint32_t bits)
{
    return submit(records, nblocks, x16, out, false, false, false, bits);
}

int pebble_v3_submit_tail(const void *records, uint32_t nblocks,
                          const void *x16, void *out, uint32_t bits)
{
    return submit(records, nblocks, x16, out, false, true, false, bits);
}

int pebble_v3_submit_2d(const void *records, uint32_t nblocks,
                        const void *x16, void *out, uint32_t bits)
{
    return submit(records, nblocks, x16, out, false, false, true, bits);
}

int pebble_v3_submit_tail_2d(const void *records, uint32_t nblocks,
                             const void *x16, void *out, uint32_t bits)
{
    return submit(records, nblocks, x16, out, false, true, true, bits);
}

int pebble_v3_submit_fenced(const void *records, uint32_t nblocks,
                            const void *x16, void *out, uint32_t bits)
{
    return submit(records, nblocks, x16, out, true, false, false, bits);
}

int pebble_v3_submit_fenced_tail(const void *records, uint32_t nblocks,
                                 const void *x16, void *out, uint32_t bits)
{
    return submit(records, nblocks, x16, out, true, true, false, bits);
}

int pebble_v3_submit_fenced_2d(const void *records, uint32_t nblocks,
                               const void *x16, void *out, uint32_t bits)
{
    return submit(records, nblocks, x16, out, true, false, true, bits);
}

int pebble_v3_submit_fenced_tail_2d(const void *records, uint32_t nblocks,
                                    const void *x16, void *out, uint32_t bits)
{
    return submit(records, nblocks, x16, out, true, true, true, bits);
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
                  void *out, uint32_t bits)
{
    if (pebble_v3_submit(records, nblocks, x16, out, bits) != 0)
        return -1;
    pebble_v3_wait();
    return 0;
}
