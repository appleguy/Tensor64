#include "sol5_quant.h"
#include <libdragon.h>
#include <rspq.h>
DEFINE_RSP_UCODE(rsp_sol5_quant);
static uint32_t overlay;
static bool ready;
void sol5_quant_rsp_init(void) {
    if (!ready) { rspq_init(); overlay=rspq_overlay_register(&rsp_sol5_quant); ready=true; }
}
static void invalidate(void *p,unsigned bytes) {
    uintptr_t a=(uintptr_t)p&~(uintptr_t)15;
    uintptr_t z=((uintptr_t)p+bytes+15)&~(uintptr_t)15;
    data_cache_hit_invalidate((void*)a,z-a);
}
bool sol5_quant_rsp_run(const float *x,unsigned n,int16_t *act,
                       int32_t *sums,sol5_normq_scale *scale) {
    if (!x||!act||!sums||!scale||n<128||n>4096||n%128||
        (((uintptr_t)x|(uintptr_t)act|(uintptr_t)sums|(uintptr_t)scale)&15)) return false;
    sol5_quant_rsp_init();
    data_cache_hit_writeback((void*)x,n*4);
    data_cache_hit_writeback_invalidate(act,n*2);
    data_cache_hit_writeback_invalidate(sums,n/16);
    data_cache_hit_writeback_invalidate(scale,sizeof(*scale));
    rspq_write(overlay,0,PhysicalAddr(x)&0xffffff,n,PhysicalAddr(act)&0xffffff,
               PhysicalAddr(sums)&0xffffff,PhysicalAddr(scale)&0xffffff,0,0,0);
    rspq_flush();rspq_wait();
    invalidate(act,n*2);invalidate(sums,n/16);invalidate(scale,sizeof(*scale));
    return scale->status==0;
}
