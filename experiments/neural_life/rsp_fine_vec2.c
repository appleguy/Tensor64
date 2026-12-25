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
static uint8_t active,inflight;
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
#if !LIFE_VEC2_SKIP_OUT_WBINV
    /* out is read-only from the CPU; lines are clean after lf2_wait's
     * invalidate and scatter reads. RSP DMA overwrite needs invalidation
     * after completion (lf2_wait), not a writeback before submit. */
    data_cache_hit_writeback_invalidate(out,sizeof(*out));
#endif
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
#if LIFE_VEC2_PIPE2
/* Two-slot queued API: submit tile i+1 while tile i is still running on
 * the RSP. Syncpoints are monotonic and RSP executes commands in order, so
 * waiting the slot's syncpoint proves that slot's task and DMAOut completed.
 * Only one syncpoint id is stored: with at most two outstanding tasks the
 * older one is always checkpoint-1 (no other syncpoint is created inside
 * the fine band loop). This keeps the layout-pinned .sbss size unchanged. */
bool lf2_submit_slot(const lf2_input_t *in,lf2_output_t *out,unsigned slot){
    if(!active||slot>1u||(inflight&(1u<<slot))||!in||!out||
       (((uintptr_t)in|(uintptr_t)out)&15u))return false;
    data_cache_hit_writeback((void*)in,sizeof(*in));
#if !LIFE_VEC2_SKIP_OUT_WBINV
    data_cache_hit_writeback_invalidate(out,sizeof(*out));
#endif
    rspq_write(overlay,0,PhysicalAddr(in)&0xffffffu,
               PhysicalAddr(out)&0xffffffu);
    checkpoint=rspq_syncpoint_new();
    rspq_flush();
    inflight|=(uint8_t)(1u<<slot);
    return true;
}
bool lf2_wait_slot(lf2_output_t *out,unsigned slot){
    uint8_t bit=(uint8_t)(1u<<slot);
    if(!active||slot>1u||!(inflight&bit)||!out)return false;
    rspq_syncpoint_t target=checkpoint;
    if(inflight&(uint8_t)(3u^bit))target=(rspq_syncpoint_t)(checkpoint-1u);
    uint32_t begin=TICKS_READ();
    while(!rspq_syncpoint_check(target)){
        if((uint32_t)(TICKS_READ()-begin)>TICKS_PER_SECOND/2u)return false;
    }
    data_cache_hit_invalidate(out,sizeof(*out));
    inflight&=(uint8_t)~bit;
    return true;
}
#endif
#if LIFE_VEC2_DIRECT_SCATTER
/* Inline cache-op loops: libdragon's helpers add call/loop overhead per row;
 * the 8x64-byte destination rows and the 154-line input packet have fixed
 * geometry, so emit the cache instructions directly. */
static inline void lf2_inval_row64(const uint8_t *p){
    __asm__ __volatile__(
        "cache 0x11,0(%0)\n\t"
        "cache 0x11,16(%0)\n\t"
        "cache 0x11,32(%0)\n\t"
        "cache 0x11,48(%0)\n\t" :: "r"(p) : "memory");
}
static inline void lf2_writeback_input(const lf2_input_t *in){
    const uint8_t *p=(const uint8_t*)in;
#if LIFE_VEC2_RSP_META
    for(int i=0;i<5;i++){
        __asm__ __volatile__(
            "cache 0x19,0(%0)\n\t"
            "cache 0x19,16(%0)\n\t"
            "cache 0x19,32(%0)\n\t"
            "cache 0x19,48(%0)\n\t"
            "cache 0x19,64(%0)\n\t"
            "cache 0x19,80(%0)\n\t"
            "cache 0x19,96(%0)\n\t"
            "cache 0x19,112(%0)\n\t"
            "cache 0x19,128(%0)\n\t"
            "cache 0x19,144(%0)\n\t"
            "cache 0x19,160(%0)\n\t"
            "cache 0x19,176(%0)\n\t"
            "cache 0x19,192(%0)\n\t"
            "cache 0x19,208(%0)\n\t"
            "cache 0x19,224(%0)\n\t"
            "cache 0x19,240(%0)\n\t" :: "r"(p) : "memory");
        p+=16*16;
    }
#else
    for(int i=0;i<11;i++){
        __asm__ __volatile__(
            "cache 0x19,0(%0)\n\t"
            "cache 0x19,16(%0)\n\t"
            "cache 0x19,32(%0)\n\t"
            "cache 0x19,48(%0)\n\t"
            "cache 0x19,64(%0)\n\t"
            "cache 0x19,80(%0)\n\t"
            "cache 0x19,96(%0)\n\t"
            "cache 0x19,112(%0)\n\t"
            "cache 0x19,128(%0)\n\t"
            "cache 0x19,144(%0)\n\t"
            "cache 0x19,160(%0)\n\t"
            "cache 0x19,176(%0)\n\t"
            "cache 0x19,192(%0)\n\t"
            "cache 0x19,208(%0)\n\t" :: "r"(p) : "memory");
        p+=14*16;
    }
#endif
}
static inline void lf2_emit_direct(const lf2_input_t *in, uint8_t *phase, uint8_t *energy) {
    rspq_write(overlay,0,PhysicalAddr(in)&0xffffffu,
               PhysicalAddr(phase)&0xffffffu,
               PhysicalAddr(energy)&0xffffffu);
}
#if PLANET_PIPE
#if LIFE_VEC2_INVAL_POSTFLUSH
#error "a queued band must invalidate output before submission"
#endif
void lf2_queue_direct(const lf2_input_t *in, uint8_t *phase, uint8_t *energy) {
    assert(active && !inflight);
    assert(!(((uintptr_t)in | (uintptr_t)phase | (uintptr_t)energy) & 15u));
#if !LIFE_VEC2_INVAL_POSTFLUSH
    for(int y=0;y<LF2_H;y++){
        lf2_inval_row64(phase+(size_t)y*LIFE_FINE_W);
        lf2_inval_row64(energy+(size_t)y*LIFE_FINE_W);
    }
#endif
#if !LIFE_VEC2_PACK_EAGER_WB
    lf2_writeback_input(in);
#endif
    lf2_emit_direct(in, phase, energy);
}
void lf2_fence_direct(void) {
    assert(active && !inflight);
    checkpoint = rspq_syncpoint_new();
    rspq_flush();
    inflight = 1;
}
#endif
/* RSP-side scatter: phase and energy tile rows are written directly by the
 * kernel's 2D DMAOut. Destination cache lines are invalidated before submit
 * so stale dirty lines (which the RSP wholly overwrites) are discarded and
 * later CPU readers fetch fresh RDRAM data. No result buffer is used. */
bool lf2_submit_direct_slot(const lf2_input_t *in,uint8_t *phase,
                            uint8_t *energy,unsigned slot){
    if(!active||slot>1u||(inflight&(1u<<slot))||!in||!phase||!energy||
       (((uintptr_t)in|(uintptr_t)phase|(uintptr_t)energy)&15u))return false;
#if !LIFE_VEC2_INVAL_POSTFLUSH
    for(int y=0;y<LF2_H;y++){
        lf2_inval_row64(phase+(size_t)y*LIFE_FINE_W);
        lf2_inval_row64(energy+(size_t)y*LIFE_FINE_W);
    }
#endif
#if !LIFE_VEC2_PACK_EAGER_WB
    lf2_writeback_input(in);
#endif
    lf2_emit_direct(in, phase, energy);
    checkpoint=rspq_syncpoint_new();
    rspq_flush();
#if LIFE_VEC2_INVAL_POSTFLUSH
    /* RSP has started and takes thousands of cycles before its DMAOut;
     * discard stale CPU copies of the destination rows now, off the
     * RSP-launch critical path. */
    for(int y=0;y<LF2_H;y++){
        lf2_inval_row64(phase+(size_t)y*LIFE_FINE_W);
        lf2_inval_row64(energy+(size_t)y*LIFE_FINE_W);
    }
#endif
    inflight|=(uint8_t)(1u<<slot);
    return true;
}
#if LIFE_VEC2_WAIT_INLINE
/* Leaf wait: read the syncpoint completion counter directly instead of
 * calling rspq_syncpoint_check. After pack/accept the stack lines are often
 * evicted from the 8 KiB direct-mapped D-cache; a callee-saved prologue/epilogue
 * then pays several RDRAM refills just to poll one cached word. */
extern volatile int __rspq_syncpoints_done[4];
bool lf2_wait_direct_slot(unsigned slot){
    uint8_t bit=(uint8_t)(1u<<slot);
    if(!active||slot>1u||!(inflight&bit))return false;
    rspq_syncpoint_t target=checkpoint;
    if(inflight&(uint8_t)(3u^bit))target=(rspq_syncpoint_t)(checkpoint-1u);
    uint32_t begin=TICKS_READ();
    while((int)((uint32_t)target-(uint32_t)__rspq_syncpoints_done[0])>0){
        if((uint32_t)(TICKS_READ()-begin)>TICKS_PER_SECOND/2u)return false;
    }
    inflight&=(uint8_t)~bit;
    return true;
}
#else
bool lf2_wait_direct_slot(unsigned slot){
    uint8_t bit=(uint8_t)(1u<<slot);
    if(!active||slot>1u||!(inflight&bit))return false;
    rspq_syncpoint_t target=checkpoint;
    if(inflight&(uint8_t)(3u^bit))target=(rspq_syncpoint_t)(checkpoint-1u);
    uint32_t begin=TICKS_READ();
    while(!rspq_syncpoint_check(target)){
        if((uint32_t)(TICKS_READ()-begin)>TICKS_PER_SECOND/2u)return false;
    }
    inflight&=(uint8_t)~bit;
    return true;
}
#endif
#endif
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
#if LIFE_VEC2_ODD_COPY
/* Copy even scanlines to odd scanlines on the RSP after the CPU wrote only
 * the even rows through KSEG1. The VR4300 flush buffer is an in-order FIFO
 * and loads/stores execute in program order, so reading back the last even
 * row word through the uncached alias drains the prior KSEG1 stores before
 * the uncached rspq_write/rspq_flush issue the DMA. Geometry is the fixed
 * 480i fine framebuffer: 1024 B scanline, 2048 B pair stride, rows % 3 == 0. */
bool lf2_submit_odd_copy(const void *even,unsigned row_bytes,
                         unsigned pair_stride_bytes,unsigned rows){
    if(!active||!even||row_bytes!=1024u||
       pair_stride_bytes!=2048u||!rows||rows>255u||(rows%3u)||
       (((uintptr_t)even)&7u))return false;
    const uint8_t *last=(const uint8_t*)even+
        (size_t)(rows-1u)*(size_t)pair_stride_bytes+(size_t)row_bytes-4u;
    uint32_t probe=*(const volatile uint32_t*)UncachedAddr((void*)last);
    __asm__ volatile("" : "+r"(probe) : : "memory");
    /* Chunks may be queued back-to-back: the newest syncpoint is waited,
     * and RSPQ executes commands in order so earlier chunks finish first. */
    rspq_write(overlay,1,PhysicalAddr(even)&0xffffffu,rows/3u);
    checkpoint=rspq_syncpoint_new();
    rspq_flush();
    inflight|=4u;
    return true;
}
bool lf2_wait_odd_copy(void){
    extern volatile int __rspq_syncpoints_done[4];
    if(!active||!(inflight&4u))return false;
    rspq_syncpoint_t target=checkpoint;
    uint32_t begin=TICKS_READ();
    while((int)((uint32_t)target-(uint32_t)__rspq_syncpoints_done[0])>0){
        if((uint32_t)(TICKS_READ()-begin)>TICKS_PER_SECOND/2u)return false;
    }
    inflight&=(uint8_t)~4u;
    return true;
}
#endif
void lf2_close(void){
    if(!active||inflight)return;
    rspq_overlay_unregister(overlay);
    active=false;
}
