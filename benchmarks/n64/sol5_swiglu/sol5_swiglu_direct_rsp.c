#include "sol5_swiglu_direct_rsp.h"
#include <libdragon.h>
#include <rspq.h>
DEFINE_RSP_UCODE(rsp_sol5_swiglu_direct);
static uint32_t overlay;
static bool ready;
static uint32_t status[4] __attribute__((aligned(64)));
static bool disjoint(const void *a,const void *b,unsigned bytes) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return x<y?y-x>=bytes:x-y>=bytes;
}
void sol5_swiglu_direct_rsp_init(void) {
    if(!ready){rspq_init();overlay=rspq_overlay_register(&rsp_sol5_swiglu_direct);ready=true;}
}
bool sol5_swiglu_direct_rsp_run(const float *g,const float *u,unsigned n,float *out) {
    if(!g||!u||!out||(n!=1024&&n!=2048&&n!=4096)||
       (((uintptr_t)g|(uintptr_t)u|(uintptr_t)out)&15))return false;
    if(!disjoint(g,out,n*4)||!disjoint(u,out,n*4))return false;
    sol5_swiglu_direct_rsp_init();
    data_cache_hit_writeback((void*)g,n*4);data_cache_hit_writeback((void*)u,n*4);
    data_cache_hit_writeback_invalidate(out,n*4);
    data_cache_hit_writeback_invalidate(status,sizeof status);
    rspq_write(overlay,0,PhysicalAddr(g)&0xffffff,PhysicalAddr(u)&0xffffff,
               PhysicalAddr(out)&0xffffff,PhysicalAddr(status)&0xffffff,n,0,0,0);
    rspq_flush();rspq_wait();
    data_cache_hit_invalidate(out,n*4);data_cache_hit_invalidate(status,sizeof status);
    return status[0]==0;
}
