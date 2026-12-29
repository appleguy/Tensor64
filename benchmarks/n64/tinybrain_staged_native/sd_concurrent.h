#ifndef T64_SD_CONCURRENT_H
#define T64_SD_CONCURRENT_H
#include "v8_image_c_sd_probe.h"

/* Two separate 32 KiB cart pages. The ordinary 64 KiB reader finishes
 * before the page guards are acquired and is never used again here. */
enum { ZC_BYTES=32768, ZC_JOBS=32, ZC_A=0x12000800, ZC_B=0x12010800 };
_Static_assert(ZC_BYTES*ZC_JOBS==V8S_MIB && ZC_A-4>V8C_CART &&
               ZC_A+ZC_BYTES+4<V8C_CART+V8S_BYTES && ZC_B-4>V8C_CART+V8S_BYTES &&
               ZC_B+ZC_BYTES+4<=0x12020000,"cart scratch");
struct zc_arm {
    struct v8s_result r;
    uint32_t pending, busy, still_busy, wall, settle, total;
};
static inline unsigned zc_page(unsigned i) { return i&1 ? ZC_B : ZC_A; }

static inline void zc_guards(struct v8_image_c *c,uint32_t *guards,bool setup)
{
    for (unsigned i=0;i<4;i++) {
        uint32_t a=zc_page(i/2);
        uint32_t word=v8c_peek(c,(i&1) ? a+ZC_BYTES : a-4);
        if (setup) guards[i]=word;
        else if (guards[i]!=word) v8c_retain(c,277);
    }
}

/* Only one unretired descriptor. Sample LIST solely at boot timing.
 * Never treat an error state as a completed destination. */
static inline int zc_status(struct v8_image_c *c,struct v8s_result *r)
{
    unsigned n=r->posted;
    uint32_t raw=r->last=v8c_peek(c,V8C_LIST);
    if (sc64aux_pi_reset_count()!=c->epoch) v8c_retain(c,278);
    if (raw==(r->echo|(n<<16)|n)) return 1;
    uint32_t prefix=V8S_ON|((n-1)<<16)|n;
    if ((raw&~(V8S_TIMEOUT|V8S_BAD))==(prefix|V8S_ERROR|V8S_STATE) &&
        (raw&(V8S_TIMEOUT|V8S_BAD))) {
        r->failed_lba=V8C_FIRST+(n-1)*64;
        r->timeouts=!!(raw&V8S_TIMEOUT);
        r->bad_jobs=!r->timeouts;
        return -1;
    }
    if ((raw&~(V8S_STATE|V8S_BUSY|V8S_ERROR|V8S_TIMEOUT|V8S_BAD))!=
        (prefix|(r->echo&V8S_RATE))) v8c_retain(c,278);
    return 0;
}

static inline int zc_pass(struct v8_image_c *c,uint32_t *guards,
                          const uint8_t *ref,uint8_t *dst,struct zc_arm *a,
                          bool fast,bool concurrent)
{
    struct v8s_result *r=&a->r;
    /* A stale landing must not pass a later comparison. */
    for (unsigned i=0;i<V8S_MIB;i++) dst[i]=ref[i]^0xff;
    uint32_t begin=v8c_clock();
    if ((v8c_peek(c,V8C_LIST)&(V8S_ON|V8S_BUSY|V8S_STATE|V8S_RATE)) ||
        (v8c_peek(c,V8C_MODE)>>16)!=0x5b00) v8c_retain(c,279);
    v8c_poke(c,V8C_MODE,0x53430006u);
    v8s_check(c);
    zc_guards(c,guards,false);
    r->start=fast ? 0x5d415353u : 0x5353u;
    v8c_poke(c,V8C_LIST,r->start);
    r->echo=v8c_peek(c,V8C_LIST);
    if ((r->echo&~V8S_RATE)!=V8S_ON) v8c_retain(c,279);
    bool ok=r->echo==(fast ? 0x80400000u : V8S_ON);
    uint32_t body=v8c_clock();
    for (unsigned i=0;ok && i<ZC_JOBS;i++) {
        uint32_t addr=V8S_RING+16*i, t=v8c_clock();
        v8c_poke(c,addr,0x3f5);
        v8c_poke(c,addr+4,zc_page(i)-0x10000000u);
        v8c_poke(c,addr+8,ZC_BYTES);
        v8c_poke(c,addr+12,V8C_FIRST+i*64);
        v8c_poke(c,V8S_TAIL,++r->posted);
        uint32_t posted=v8c_clock();
        c->select_ticks+=posted-t;
        int state=zc_status(c,r);
        if (concurrent && i && state>=0) {
            a->pending+=state==0;
            a->busy+=!!(r->last&V8S_BUSY);
            v8s_read_page(c,dst+(i-1)*ZC_BYTES,r,zc_page(i-1),ZC_BYTES);
            uint32_t after=v8c_clock();
            state=zc_status(c,r);
            a->still_busy+=!!(r->last&V8S_BUSY);
            t=after;
        } else t=posted;
        while (!state) {
            if (v8c_clock()-posted>TICKS_FROM_MS(1000)) v8c_retain(c,280);
            state=zc_status(c,r);
        }
        uint32_t elapsed=v8c_clock()-t;
        r->sd_ticks+=elapsed;
        c->sd_ticks+=elapsed;
        if (state<0) { ok=false; break; }
        ++c->stages;
        if (!concurrent || i+1==ZC_JOBS)
            v8s_read_page(c,dst+i*ZC_BYTES,r,zc_page(i),ZC_BYTES);
    }
    a->wall=v8c_clock()-body;
    /* Only exact drain, no posted work, or terminal S_ERROR reaches OFF. */
    v8c_poke(c,V8C_LIST,0);
    uint32_t off=v8c_clock();
    do {
        r->off=v8c_peek(c,V8C_LIST);
        if (v8c_clock()-off>TICKS_FROM_MS(1500)) v8c_retain(c,281);
    } while (r->off&(V8S_ON|V8S_BUSY|V8S_STATE|V8S_RATE));
    uint32_t settle=v8c_clock();
    while (v8c_clock()-settle<TICKS_FROM_MS(5)) {}
    a->settle=v8c_clock()-settle;
    if (v8c_peek(c,V8C_LIST)!=r->off || r->off!=(r->last&0x703f003fu))
        v8c_retain(c,281);
    v8s_check(c);
    zc_guards(c,guards,false);
    v8c_poke(c,V8C_MODE,0x53430000u);
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b00 || sc64aux_pi_reset_count()!=c->epoch)
        v8c_retain(c,281);
    a->total=v8c_clock()-begin;
    if (!ok) return -1;
    for (unsigned i=0;i<V8S_MIB;i++) r->mismatch_bytes+=ref[i]!=dst[i];
    r->compared=ZC_JOBS;
    return r->mismatch_bytes ? -1 : 0;
}
#endif
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
