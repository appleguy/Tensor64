#include "rsp_i8.h"
#include <libdragon.h>
#include <rspq.h>
#include <stdint.h>
#include <stdbool.h>
DEFINE_RSP_UCODE(rsp_gemv_i8);

static int registered;
static uint32_t overlay;
static rspq_syncpoint_t pending;
static bool has_pending;

void nc_rsp_i8_init(void)
{
    if (registered) return;
    overlay=rspq_overlay_register(&rsp_gemv_i8);
    registered=1;
}
void nc_rsp_i8_close(void)
{
    if (!registered) return;
    /* Callers must join outstanding probes before shutdown. */
    if (has_pending) return;
    rspq_overlay_unregister(overlay);
    registered=0;
}
bool nc_rsp_i8_submit(const int16_t xp[NC_RSP_K],
                      const int16_t wp[NC_RSP_WEIGHTS],
                      uint16_t out[2*NC_RSP_N])
{
    if (!registered || has_pending || !xp || !wp || !out ||
        (((uintptr_t)xp | (uintptr_t)wp | (uintptr_t)out) & 15u))
        return false;
    data_cache_hit_writeback((void *)xp, NC_RSP_K*sizeof(*xp));
    data_cache_hit_writeback((void *)wp, NC_RSP_WEIGHTS*sizeof(*wp));
    data_cache_hit_writeback_invalidate(out, 2*NC_RSP_N*sizeof(*out));
#if !NC_SUBMIT_SKIP_COMMAND
#if NC_DIAG_SMALL_COMMAND
    rspq_write(overlay, 0, PhysicalAddr(xp)&0x00ffffffu);
#else
    rspq_write(overlay, 0,
               PhysicalAddr(xp)&0x00ffffffu,
               PhysicalAddr(wp)&0x00ffffffu,
               PhysicalAddr(out)&0x00ffffffu);
#endif
#endif
    pending=rspq_syncpoint_new();
    rspq_flush();
    has_pending=true;
    return true;
}
bool nc_rsp_i8_wait(uint16_t out[2*NC_RSP_N])
{
    if (!has_pending || !out) return false;
#if NC_DIAG_BOUNDED_WAIT
    /* Emulator-only control: never turn an unresponsive queue into a
     * silent endless wait. Do not reuse this as a production timeout. */
    const uint32_t start=TICKS_READ();
    while(!rspq_syncpoint_check(pending)) {
        if((uint32_t)(TICKS_READ()-start) >
           (uint32_t)(TICKS_PER_SECOND / 2u))
            return false;
    }
#else
    rspq_syncpoint_wait(pending);
#endif
    data_cache_hit_invalidate(out, 2*NC_RSP_N*sizeof(*out));
    has_pending=false;
    return true;
}
bool nc_rsp_i8_run(const int16_t xp[NC_RSP_K],
                   const int16_t wp[NC_RSP_WEIGHTS],
                   uint16_t out[2*NC_RSP_N])
{
    return nc_rsp_i8_submit(xp,wp,out) && nc_rsp_i8_wait(out);
}
