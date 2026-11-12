#include "rsp_fine_vec2.h"
#include <libdragon.h>
#include <rspq.h>
#if LIFE_RSP_V30
DEFINE_RSP_UCODE(rsp_fine_vec2_v30);
#elif LIFE_RSP_DUAL
DEFINE_RSP_UCODE(rsp_fine_vec2_dual);
#else
DEFINE_RSP_UCODE(rsp_fine_vec2);
#endif
static uint32_t overlay;
static bool active,inflight;
static rspq_syncpoint_t checkpoint;
void lf2_init(void){
    if(active)return;
    rspq_init();
    #if LIFE_RSP_V30
    overlay=rspq_overlay_register(&rsp_fine_vec2_v30);
    #elif LIFE_RSP_DUAL
    overlay=rspq_overlay_register(&rsp_fine_vec2_dual);
#else
    overlay=rspq_overlay_register(&rsp_fine_vec2);
#endif
    active=true;
}
bool lf2_submit(const lf2_input_t *in,lf2_output_t *out){
    if(!active||inflight||!in||!out||
       (((uintptr_t)in|(uintptr_t)out)&15u))return false;
    data_cache_hit_writeback((void*)in,sizeof(*in));
    data_cache_hit_writeback_invalidate(out,sizeof(*out));
    rspq_write(overlay,0,PhysicalAddr(in)&0xffffffu,
               PhysicalAddr(out)&0xffffffu);
    checkpoint=rspq_syncpoint_new();
    rspq_flush();
    inflight=true;
    return true;
}
bool lf2_wait(lf2_output_t *out){
    if(!inflight||!out)return false;
    uint32_t begin=TICKS_READ();
    while(!rspq_syncpoint_check(checkpoint)){
        if((uint32_t)(TICKS_READ()-begin)>TICKS_PER_SECOND/2u)return false;
    }
    data_cache_hit_invalidate(out,sizeof(*out));
    inflight=false;
    return true;
}
#if LIFE_FINE_PREFETCH
/* The caller owns the full tile array and may do unrelated CPU texture/VI
 * work while the RSP consumes immutable, writeback-complete packets. Only
 * the final syncpoint and invalidation authorize CPU scatter/reuse. */
bool lf2_submit_batch(const lf2_input_t *in,lf2_output_t *out,unsigned count){
    if(!active||inflight||!in||!out||count==0||count>64u||
       (((uintptr_t)in|(uintptr_t)out)&15u))return false;
    for(unsigned i=0;i<count;i++){
        data_cache_hit_writeback((void*)&in[i],sizeof(in[i]));
        data_cache_hit_writeback_invalidate(&out[i],sizeof(out[i]));
        rspq_write(overlay,0,PhysicalAddr(&in[i])&0xffffffu,
                   PhysicalAddr(&out[i])&0xffffffu);
    }
    checkpoint=rspq_syncpoint_new();
    rspq_flush();
    inflight=true;
    return true;
}
bool lf2_wait_batch(lf2_output_t *out,unsigned count){
    if(!inflight||!out||count==0||count>64u)return false;
    uint32_t begin=TICKS_READ();
    while(!rspq_syncpoint_check(checkpoint)){
        if((uint32_t)(TICKS_READ()-begin)>TICKS_PER_SECOND/2u)return false;
    }
    for(unsigned i=0;i<count;i++)
        data_cache_hit_invalidate(&out[i],sizeof(out[i]));
    inflight=false;
    return true;
}
#endif /* LIFE_FINE_PREFETCH */
void lf2_close(void){
    if(!active||inflight)return;
    rspq_overlay_unregister(overlay);
    active=false;
}
