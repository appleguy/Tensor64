#ifndef T64_V8_IMAGE_C_SD_PROBE_H
#define T64_V8_IMAGE_C_SD_PROBE_H
/* Standalone step5r2 diagnostic. Never included by the token reader.
 * The caller owns the ring, V8C_CART and both RDRAM ranges exclusively,
 * supplies a mapped contiguous MiB and brackets the sweep with fresh AUX,
 * v8_image_c_begin and v8_image_c_finish. No other cart or SP traffic.
 * Keep the result outside the DMA buffers. Check finish and quiesced. */
#include "v8_image_c.h"

enum {
    V8S_RING=0x1fff0800u, V8S_TAIL=0x1fff0054u, V8S_ON=0x80000000u,
    V8S_ERROR=0x40000000u, V8S_TIMEOUT=0x20000000u, V8S_BAD=0x10000000u,
    V8S_STATE=0x0f000000u, V8S_RATE=0x00c00000u, V8S_BUSY=0x8000u,
    V8S_JOBS=16, V8S_BYTES=65536, V8S_MIB=V8S_BYTES*V8S_JOBS
};
_Static_assert(V8C_MAX*512u==V8S_BYTES,"probe uses the 64 KiB guarded landing");

struct v8s_result {
    uint32_t start, echo, last, off, posted, compared, failed_lba;
    uint32_t bad_jobs, timeouts, mismatch_bytes;
    uint64_t sd_ticks, pi_ticks;
};
struct v8s_sweep {
    struct v8s_result control, phase[8], recovery;
};

static inline void v8s_check(struct v8_image_c *c)
{
    if (sc64aux_pi_reset_count()!=c->epoch || (v8c_peek(c,V8C_MODE)>>16)!=0x5b06 ||
        v8c_peek(c,V8C_CART-4)!=c->guard[0] ||
        v8c_peek(c,V8C_CART+V8S_BYTES)!=c->guard[1]) v8c_retain(c,270);
}

/* No cart PIO while PWD0 is enabled. Only an acknowledged, error-free
 * descriptor can reach this path. Count observations separately from SD. */
static inline void v8s_read_page(struct v8_image_c *c,void *dst,struct v8s_result *r,
                                 uint32_t source,uint32_t bytes)
{
    uint32_t t=v8c_clock();
    data_cache_hit_writeback_invalidate(dst,bytes);
    uint32_t clean=v8c_clock();
    ++c->armed;
    v8c_tune(V8C_PWD0);
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,271);
    v8c_idle(c);
    uint32_t issued=v8c_clock();
    dma_read_raw_async(dst,source,bytes);
    c->first_pi=*PI_STATUS;
    if ((c->first_pi&5u)!=1u) v8c_retain(c,271);
    v8c_idle(c);
    uint32_t idle=v8c_clock();
    *PI_STATUS=2;
    MEMORY_BARRIER();
    v8c_idle(c);
    uint32_t joined=v8c_clock();
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,271);
    v8c_tune(V8C_BOOT);
    if (v8c_tuple()!=V8C_BOOT) v8c_retain(c,271);
    v8s_check(c);
    ++c->restored;
    ++c->calls;
    c->sectors+=bytes/512u;
    c->cache_ticks+=clean-t;
    c->arm_ticks+=issued-clean;
    c->pi_ticks+=idle-issued;
    c->join_ticks+=joined-idle;
    c->restore_ticks+=v8c_clock()-joined;
    r->pi_ticks+=idle-issued;
}

/* Return 0 on byte equality, 1 for a failed sample and -1 for unsupported
 * rate readback. A fault with unresolved custody never advances the sweep. */
static inline int v8s_pass(struct v8_image_c *c,uint32_t lba,unsigned rate,unsigned phase,
                            const uint8_t *ref,uint8_t *dst,struct v8s_result *r)
{
    uint32_t echo=V8S_ON|(rate<<22);
    r->start=rate ? 0x5d005353u|(phase<<20)|(rate<<16) : 0x5353u;
    if ((v8c_peek(c,V8C_LIST)&(V8S_ON|V8S_BUSY|V8S_STATE|V8S_RATE)) ||
        (v8c_peek(c,V8C_MODE)>>16)!=0x5b00 || sc64aux_pi_reset_count()!=c->epoch)
        v8c_retain(c,272);
    v8c_poke(c,V8C_MODE,0x53430006u);
    v8s_check(c);
    v8c_poke(c,V8C_LIST,r->start);
    r->echo=v8c_peek(c,V8C_LIST);
    if ((r->echo&~V8S_RATE)!=V8S_ON) v8c_retain(c,272);
    int result=r->echo==echo ? 0 : -1; /* Reject older images before TAIL. */
    for (unsigned i=0;!result && i<V8S_JOBS;i++) {
        uint32_t addr=V8S_RING+i*16, sector=lba+i*V8C_MAX;
        uint32_t t=v8c_clock();
        v8c_poke(c,addr,((V8C_MAX-1u)<<4)|5u);
        v8c_poke(c,addr+4,V8C_CART-0x10000000u);
        v8c_poke(c,addr+8,V8S_BYTES);
        v8c_poke(c,addr+12,sector);
        v8c_poke(c,V8S_TAIL,i+1);
        ++r->posted;
        uint32_t posted=v8c_clock();
        c->select_ticks+=posted-t;
        for (;;) {
            uint32_t raw=v8c_peek(c,V8C_LIST);
            r->last=raw;
            if (sc64aux_pi_reset_count()!=c->epoch || v8c_clock()-posted>TICKS_FROM_MS(1000))
                v8c_retain(c,273);
            if (raw==(echo|((i+1)<<16)|(i+1))) break;
            /* S_ERROR loses the rate echo. Bit 28 also covers CMD, RX
             * overflow and card-busy errors. Never label it a CRC count. */
            uint32_t prefix=V8S_ON|(i<<16)|(i+1);
            if ((raw&~(V8S_TIMEOUT|V8S_BAD))==(prefix|V8S_ERROR|V8S_STATE) &&
                (raw&(V8S_TIMEOUT|V8S_BAD))) {
                if (raw&V8S_TIMEOUT) ++r->timeouts;
                else ++r->bad_jobs;
                result=1;
                break;
            }
            if ((raw&~(V8S_STATE|V8S_BUSY|V8S_ERROR|V8S_TIMEOUT|V8S_BAD))!=
                (prefix|(rate<<22))) v8c_retain(c,273);
        }
        uint32_t elapsed=v8c_clock()-posted;
        r->sd_ticks+=elapsed;
        c->sd_ticks+=elapsed;
        if (!result) {
            ++c->stages;
            v8s_check(c);
            v8s_read_page(c,dst,r,V8C_CART,V8S_BYTES);
            ++r->compared;
            for (unsigned j=0;j<V8S_BYTES;j++)
                r->mismatch_bytes+=dst[j]!=ref[i*V8S_BYTES+j];
            if (r->mismatch_bytes) result=1;
        }
        if (result) r->failed_lba=sector;
    }
    /* Exact idle completion or terminal S_ERROR. OFF does not clear sticky
     * error flags. A fresh start clears them and resets both ring indices. */
    v8c_poke(c,V8C_LIST,0);
    uint32_t t=v8c_clock();
    do {
        r->off=v8c_peek(c,V8C_LIST);
        if (v8c_clock()-t>TICKS_FROM_MS(1500)) v8c_retain(c,274);
    } while (r->off&(V8S_ON|V8S_BUSY|V8S_STATE|V8S_RATE));
    t=v8c_clock();
    while (v8c_clock()-t<TICKS_FROM_MS(5)) {}
    uint32_t after=v8c_peek(c,V8C_LIST);
    if (after!=r->off || ((after^r->last)&(V8S_ERROR|V8S_TIMEOUT|V8S_BAD)))
        v8c_retain(c,274);
    v8s_check(c);
    v8c_poke(c,V8C_MODE,0x53430000u);
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b00 || sc64aux_pi_reset_count()!=c->epoch)
        v8c_retain(c,274);
    return result;
}

/* Rate 1 = 66.7 MHz, 2 = 100 MHz. Sweep mask 0xff once, or explicitly
 * request repeated passes at one phase. Returns passed phase mask, or -1
 * for an invalid run. A rejected phase never contributes a successful bit. */
static inline int v8c_sd_sweep(struct v8_image_c *c,uint32_t lba,unsigned rate,
    unsigned mask,unsigned passes,uint8_t *ref,uint8_t *dst,struct v8s_sweep *out)
{
    if (!c || !c->active || !c->acquired || c->failure || c->quiesced ||
        !out || !ref || !dst || !mask || mask>255 || !passes || passes>65535 ||
        (passes>1 && (mask&(mask-1))) || (rate!=1 && rate!=2) ||
        !v8c_landing(ref,V8S_MIB) || !v8c_landing(dst,V8S_BYTES) ||
        ((uintptr_t)ref<(uintptr_t)dst+V8S_BYTES && (uintptr_t)dst<(uintptr_t)ref+V8S_MIB))
        return -1;
    *out=(struct v8s_sweep){0};
    /* Both ends can be admitted while the middle crosses the file gap. */
    for (unsigned i=0;i<V8S_JOBS;i++)
        if (!v8c_admitted(lba+i*V8C_MAX,V8C_MAX)) return -1;
    /* Establish the same bytes twice at 50 MHz, via the ordinary and LIST
     * readers, before any fast start. Both stage into guarded cart SDRAM. */
    for (unsigned i=0;i<V8S_JOBS;i++)
        if (v8_image_c_read_sectors(c,lba+i*V8C_MAX,V8C_MAX,ref+i*V8S_BYTES)) return -1;
    if (v8s_pass(c,lba,0,0,ref,dst,&out->control)) return -1;
    int passed=0;
    for (unsigned p=0;p<8;p++) if (mask&(1u<<p)) {
        for (unsigned k=0;k<passes;k++) {
            int rc=v8s_pass(c,lba,rate,p,ref,dst,&out->phase[p]);
            if (rc<0) return -1;
            if (rc) {
                /* Re-read the whole reference, including the failed job,
                 * from ring slot zero at 50 MHz before testing another phase. */
                if (v8s_pass(c,lba,0,0,ref,dst,&out->recovery)) return -1;
                break;
            }
            if (k+1==passes) passed|=1<<p;
        }
    }
    return passed;
}
#endif
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
