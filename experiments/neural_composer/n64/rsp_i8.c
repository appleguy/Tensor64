#include "rsp_i8.h"
#include <libdragon.h>
#include <rspq.h>
#include <stdint.h>
#include <stdbool.h>
DEFINE_RSP_UCODE(rsp_gemv_i8);

static int registered;
static uint32_t overlay;
void nc_rsp_i8_init(void)
{
    if (registered) return;
    /* mixer_init() has already initialized rspq; this is another overlay. */
    overlay=rspq_overlay_register(&rsp_gemv_i8);
    registered=1;
}
void nc_rsp_i8_close(void)
{
    if (!registered) return;
    rspq_overlay_unregister(overlay);
    registered=0;
}
bool nc_rsp_i8_run(const int16_t xp[NC_RSP_K],
                   const int16_t wp[NC_RSP_WEIGHTS],
                   uint16_t out[2*NC_RSP_N])
{
    if (!registered || !xp || !wp || !out ||
        (((uintptr_t)xp | (uintptr_t)wp | (uintptr_t)out) & 15u))
        return false;
    data_cache_hit_writeback((void *)xp, NC_RSP_K*sizeof(*xp));
    data_cache_hit_writeback((void *)wp, NC_RSP_WEIGHTS*sizeof(*wp));
    data_cache_hit_writeback_invalidate(out, 2*NC_RSP_N*sizeof(*out));
    rspq_write(overlay, 0,
               PhysicalAddr(xp)&0x00ffffffu,
               PhysicalAddr(wp)&0x00ffffffu,
               PhysicalAddr(out)&0x00ffffffu);
    rspq_syncpoint_t done=rspq_syncpoint_new();
    rspq_flush();
    rspq_syncpoint_wait(done);
    data_cache_hit_invalidate(out, 2*NC_RSP_N*sizeof(*out));
    return true;
}
