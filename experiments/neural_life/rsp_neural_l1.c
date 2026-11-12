#include "rsp_neural_l1.h"
#include <libdragon.h>
#include <rspq.h>
DEFINE_RSP_UCODE(rsp_neural_l1);
static uint32_t overlay;
static bool active,inflight;
static rspq_syncpoint_t checkpoint;
bool ln_init(void){
    if(active)return true;
    rspq_init();
    overlay=rspq_overlay_register(&rsp_neural_l1);
    active=true;
    return true;
}
bool ln_submit(const ln_input_t *in,ln_output_t *out){
    if(!active||inflight||!in||!out||(((uintptr_t)in|(uintptr_t)out)&15u))return false;
    data_cache_hit_writeback((void*)in,sizeof(*in));
    data_cache_hit_writeback_invalidate(out,sizeof(*out));
    rspq_write(overlay,0,PhysicalAddr(in)&0xffffffu,PhysicalAddr(out)&0xffffffu);
    checkpoint=rspq_syncpoint_new();
    rspq_flush();
    inflight=true;
    return true;
}
bool ln_wait(ln_output_t *out){
    if(!inflight||!out)return false;
    uint32_t begin=TICKS_READ();
    while(!rspq_syncpoint_check(checkpoint)){
        if((uint32_t)(TICKS_READ()-begin)>TICKS_PER_SECOND/2u)return false;
    }
    data_cache_hit_invalidate(out,sizeof(*out));
    inflight=false;
    return true;
}
