#include "rsp_neural_l1.h"
#include <libdragon.h>
#include <rspq.h>
#ifndef LIFE_RSP_OUT_WB_ONCE
#define LIFE_RSP_OUT_WB_ONCE 0
#endif
#ifndef LIFE_RSP_FAST_CACHE
#define LIFE_RSP_FAST_CACHE 0
#endif
#ifndef LIFE_RSP_SKIP_WAIT_INVAL
#define LIFE_RSP_SKIP_WAIT_INVAL 0
#endif
#if LIFE_RSP_FAST_CACHE
/* Fixed-geometry cache maintenance for the hot 12 KiB input and 40 KiB
 * output buffers. libdragon's generic helpers run a 5-instruction loop per
 * 16-byte line; these unrolled loops keep the same cache ops in order with
 * one branch per 256 bytes. Buffers and lengths are 16-byte aligned/multiple. */
#define LN_CACHE_16(op) \
    "cache " op ",0(%0)\n\t" "cache " op ",16(%0)\n\t" \
    "cache " op ",32(%0)\n\t" "cache " op ",48(%0)\n\t" \
    "cache " op ",64(%0)\n\t" "cache " op ",80(%0)\n\t" \
    "cache " op ",96(%0)\n\t" "cache " op ",112(%0)\n\t" \
    "cache " op ",128(%0)\n\t" "cache " op ",144(%0)\n\t" \
    "cache " op ",160(%0)\n\t" "cache " op ",176(%0)\n\t" \
    "cache " op ",192(%0)\n\t" "cache " op ",208(%0)\n\t" \
    "cache " op ",224(%0)\n\t" "cache " op ",240(%0)\n\t"
static inline void ln_fast_cache_op(uint8_t *p, unsigned bytes, int kind){
    unsigned blocks=bytes>>8;
    unsigned tail=(bytes&255u)>>4;
    if(kind==0){
        if(blocks)__asm__ __volatile__("1:\n\t" LN_CACHE_16("0x11")
            "addiu %0,%0,256\n\t" "addiu %1,%1,-1\n\t" "bgtz %1,1b\n\t" "nop\n\t"
            : "+r"(p), "+r"(blocks) : : "memory");
        while(tail--){__asm__ __volatile__("cache 0x11,0(%0)"::"r"(p):"memory");p+=16;}
    }else if(kind==1){
        if(blocks)__asm__ __volatile__("1:\n\t" LN_CACHE_16("0x19")
            "addiu %0,%0,256\n\t" "addiu %1,%1,-1\n\t" "bgtz %1,1b\n\t" "nop\n\t"
            : "+r"(p), "+r"(blocks) : : "memory");
        while(tail--){__asm__ __volatile__("cache 0x19,0(%0)"::"r"(p):"memory");p+=16;}
    }else{
        if(blocks)__asm__ __volatile__("1:\n\t" LN_CACHE_16("0x15")
            "addiu %0,%0,256\n\t" "addiu %1,%1,-1\n\t" "bgtz %1,1b\n\t" "nop\n\t"
            : "+r"(p), "+r"(blocks) : : "memory");
        while(tail--){__asm__ __volatile__("cache 0x15,0(%0)"::"r"(p):"memory");p+=16;}
    }
}
static inline void ln_fast_invalidate(void *p,unsigned bytes){ln_fast_cache_op((uint8_t*)p,bytes,0);}
static inline void ln_fast_writeback(void *p,unsigned bytes){ln_fast_cache_op((uint8_t*)p,bytes,1);}
static inline void ln_fast_writeback_invalidate(void *p,unsigned bytes){ln_fast_cache_op((uint8_t*)p,bytes,2);}
#endif
DEFINE_RSP_UCODE(rsp_neural_l1);
static uint32_t overlay;
static bool active,inflight;
#if LIFE_RSP_OUT_WB_ONCE
static bool out_wb_done;
#endif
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
#if LIFE_RSP_OUT_WB_ONCE
    /* w1 is written once at init; ln_out is never CPU-written and ln_wait
     * invalidates it after each DMA. Write back everything once, then only
     * the per-step input matrix (skip repeat w1 wb and out wb-inv). */
    if(!out_wb_done){
#if LIFE_RSP_FAST_CACHE
        ln_fast_writeback((void*)in,sizeof(*in));
        ln_fast_writeback_invalidate(out,sizeof(*out));
#else
        data_cache_hit_writeback((void*)in,sizeof(*in));
        data_cache_hit_writeback_invalidate(out,sizeof(*out));
#endif
        out_wb_done=true;
    }else{
#if LIFE_RSP_FAST_CACHE
        ln_fast_writeback((void*)in->in,sizeof(in->in));
#else
        data_cache_hit_writeback((void*)in->in,sizeof(in->in));
#endif
    }
#else
#if LIFE_RSP_FAST_CACHE
    ln_fast_writeback((void*)in,sizeof(*in));
    ln_fast_writeback_invalidate(out,sizeof(*out));
#else
    data_cache_hit_writeback((void*)in,sizeof(*in));
    data_cache_hit_writeback_invalidate(out,sizeof(*out));
#endif
#endif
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
#if LIFE_RSP_SKIP_WAIT_INVAL
    (void)out;
    /* The exact teacher scan over both full state planes after ln_submit
     * touches all 512 direct-mapped 8 KiB D-cache sets, so no stale ln_out
     * line from the previous apply survives until this wait. Skip the 40 KiB
     * hit-invalidate pass; checked oracles verify the RSP output bit-exactly. */
#elif LIFE_RSP_FAST_CACHE
    ln_fast_invalidate(out,sizeof(*out));
#else
    data_cache_hit_invalidate(out,sizeof(*out));
#endif
    inflight=false;
    return true;
}
