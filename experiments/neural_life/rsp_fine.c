/* N64 RSPQ transport for the Neural Life fine-cell 64x8 kernel.
 * Guarded asynchronous dispatch; no work is claimed until guest oracle
 * independently verifies real DMA data. Not enabled in the V16/V17 art ROM.
 */
#include "rsp_fine.h"
#include <libdragon.h>
#include <rspq.h>

#ifndef LIFE_RSP_VEC
#define LIFE_RSP_VEC 0
#endif
#if LIFE_RSP_VEC
DEFINE_RSP_UCODE(rsp_fine_vec);
#else
DEFINE_RSP_UCODE(rsp_fine);
#endif
static uint32_t overlay;
static bool active;
static bool inflight;
static rspq_syncpoint_t syncpoint;

void life_rsp_init(void){
    if(active)return;
    rspq_init();
#if LIFE_RSP_VEC
    overlay=rspq_overlay_register(&rsp_fine_vec);
#else
    overlay=rspq_overlay_register(&rsp_fine);
#endif
    active=true;
}
bool life_rsp_submit(const life_rsp_input_t *in,life_rsp_output_t *out){
    if(!active || inflight || !in || !out ||
        (((uintptr_t)in | (uintptr_t)out)&15u))
        return false;
    /* SP DMA does not snoop CPU D-cache. */
    data_cache_hit_writeback((void*)in,sizeof(*in));
    data_cache_hit_writeback_invalidate(out,sizeof(*out));
    rspq_write(overlay,0,
               PhysicalAddr(in)&0x00ffffffu,
               PhysicalAddr(out)&0x00ffffffu);
    syncpoint=rspq_syncpoint_new();
    rspq_flush();
    inflight=true;
    return true;
}
bool life_rsp_wait(life_rsp_output_t *out){
    if(!inflight || !out)return false;
    /* Bounded on guest failure; unlike blocking syncpoint_wait, a broken
       microcode cannot hang the oracle forever. Caller must not reuse
       buffers or unregister overlay after timeout. */
    uint32_t start=TICKS_READ();
    while(!rspq_syncpoint_check(syncpoint)){
        if((uint32_t)(TICKS_READ()-start)>TICKS_PER_SECOND/2u)
            return false;
    }
    data_cache_hit_invalidate(out,sizeof(*out));
    inflight=false;
    return true;
}
void life_rsp_close(void){
    if(!active || inflight)return;
    rspq_overlay_unregister(overlay);
    active=false;
}
