/* Incremental token check at physical RDRAM addresses. SD fixture rows
 * are resident. Internal correctness telemetry and warm CRCs are untimed. */
#include <libdragon.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "../common/t64_status.h"
#include "../common/t64_pi_profile.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "identity.h"
#if T64_PI_PWD != 3 || T64_PI_WINDOW != 0x000f0305u
#error L1 requires E3fix Domain 1 5/3/15/0
#endif
_Static_assert(DECODE_COUNT>0 && DECODE_COUNT<=128,"decode positions");
#define PI_STATE (*(volatile uint32_t *)(uintptr_t)0xa4600010u)
#define U(v) ((unsigned long)(v))
#define LOW 0xb0000u
#define HIGH 0x73e1c0u
#define L1_RSP_ONLY 1
static uint32_t crc_table[256],pi_ticks,pi_before,pi_err;
static unsigned token_i,mark,site_id;
static inline uint8_t *l1_ram(unsigned off) {
    return (uint8_t *)(uintptr_t)(0x80000000u|off);
}
__attribute__((noreturn)) static void l1_fail(unsigned line) {
    dma_wait();
    uint32_t restored=t64_pi_set(pi_before);
    debugf("LDEC,FAULT,%u,%u,%u,%u,%lx,%lx\n",token_i,mark,site_id,line,U(PI_STATE),U(restored));
    debugf("LDEC,DONE,1,0,%u\n",token_i);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
#define L1_MARK(kind,site) do {mark=kind; site_id=site;} while (0)
static void l1_pi_start(unsigned bus,unsigned dst,unsigned n);
static void l1_pi_finish(void);
static void l1_dma(unsigned bus,unsigned dst,unsigned n);
#include "decode.h"
static void l1_pi_start(unsigned bus,unsigned dst,unsigned n) {
    REQUIRE(dst>=LOW && dst+n<=HIGH && !((dst|n)&7));
    /* Scratch is CPU only. Cold destinations are immutable. The streaming
     * banks are DMA-only for the entire run (PI producer, SP consumer). */
    uint32_t t=TICKS_READ();
    dma_read_raw_async(l1_ram(dst),bus,n);
    pi_ticks+=TICKS_READ()-t;
}
static void l1_pi_finish(void) {
    uint32_t t=TICKS_READ();
    dma_wait();
    pi_ticks+=TICKS_READ()-t;
    pi_err|=PI_STATE&7;
    REQUIRE(!pi_err);
}
static void l1_dma(unsigned bus,unsigned dst,unsigned n) {
    l1_pi_start(bus,dst,n);
    l1_pi_finish();
}
static uint32_t crc(const void *src,unsigned n) {
    const uint8_t *p=src;
    uint32_t c=~0u;
    for (unsigned i=0;i<n;i++) c=(c>>8)^crc_table[(uint8_t)(c^p[i])];
    return ~c;
}
static bool arena(void) {
    unsigned len=HIGH-0x50000u;
    uint8_t *a=get_memory_size()==0x800000?malloc(len):NULL;
    uint32_t base=a?PhysicalAddr(a):0;
    bool ok=a && base<=LOW && base+len>=HIGH && base+len<=get_memory_size();
    debugf("LDEC,ARENA,%lx,%lx,%lx,%lx,%u,%u\n",U(base),U(len),U(LOW),U(HIGH),
            (unsigned)sizeof(l1_work)
#if L1_GQA_RSP
            +(unsigned)sizeof(l1_pair_arena)
#endif
            ,ok);
    if (!ok) return false;
    for (uint32_t i=0;i<256;i++) {
        uint32_t c=i;
        for (unsigned b=0;b<8;b++) c=(c>>1)^(0xedb88320u & (0u-(c&1)));
        crc_table[i]=c;
    }
    memset(l1_ram(LOW),0xa5,HIGH-LOW);
    data_cache_hit_writeback_invalidate(l1_ram(LOW),HIGH-LOW);
    data_cache_hit_writeback_invalidate(result,sizeof(result));
    return true;
}
static bool execute(l1_work *w,unsigned i) {
    pi_ticks=sp_ticks=sp_bytes=sp_calls=groups18_ticks=0;
#if L1_GQA_RSP
    att_ticks=att_bytes=att_calls=imem_ticks=0;
#endif
    dma_wait();
    pi_before=t64_pi_read();
    const uint32_t fast=t64_pi_set(T64_PI_WINDOW);
    REQUIRE(fast==T64_PI_WINDOW);
    uint32_t t=TICKS_READ();
    l1_decode(w,tokens[i]);
    uint32_t dt=TICKS_READ()-t;
    uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);
    uint32_t lh=crc(w->logits,sizeof(w->logits));
    uint32_t rh=crc(w->routed,30);
    unsigned at=0;
    for (unsigned j=1;j<2048;j++) if (w->logits[j]>w->logits[at]) at=j;
    int diff=memcmp(w->routed,expected_routes+i*30,30);
    bool ok=w->pos==i+1 && !diff && lh==expect_crc[i] && at==expect_top[i] &&
            end==fast && restore==pi_before && !pi_err;
    debugf("LDEC,T,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%08lx,%08lx,%u,%u\n",
           i,U(dt),U(pi_ticks),U(sp_ticks),U(groups18_ticks),U(sp_calls),U(sp_bytes),U(w->commands),
           U(w->pi_bytes),U(w->patches),U(w->rows_read),U(lh),U(rh),at,ok);
    debugf("LDEC,P,%u,%lx,%lx,%lx,%lx,%lx\n",i,U(pi_before),U(fast),U(end),U(restore),U(pi_err));
#if L1_GQA_RSP
    debugf("LDEC,A,%u,%lu,%lu,%lu,%lu\n",i,U(att_ticks),U(att_bytes),U(att_calls),U(imem_ticks));
#endif
    if (!ok) for (unsigned j=0;j<15;j++)
        debugf("LDEC,R,%u,%u,%u,%u,%u\n",j,w->routed[j][0],w->routed[j][1],
               expected_routes[i*30+j*2],expected_routes[i*30+j*2+1]);
    return ok;
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("L1 Decode","R1 V3");
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    rsp_init();
    wait_ms(3000);
    dma_wait();
    uint32_t incoming=PI_STATE;
    if ((incoming&7)==4) {PI_STATE=1; __asm__ volatile("sync" ::: "memory");}
    uint32_t idle=PI_STATE;
    debugf("LDEC,START,1," T64_PI_REQUIRED ",%s,%s,%lx,%lx,%u,%u,%u\n",MANIFEST_SHA,CAPSULE_SHA,
           U(incoming),U(idle),DECODE_COUNT,L1_PIPELINE,L1_GQA_RSP);
    bool ok=!(idle&7) && arena();
    if (ok) {
        rsp_load(&rsp_l1w4);
        dma_wait();
        pi_before=t64_pi_read();
        uint32_t fast=t64_pi_set(T64_PI_WINDOW);
        REQUIRE(fast==T64_PI_WINDOW);
        l1_boot_cold();
        uint32_t end=t64_pi_read(),restore=t64_pi_set(pi_before);
        ok=fast==end && restore==pi_before && !pi_err;
        debugf("LDEC,COLD,%lu,%lx,%lx,%lx,%lx,%lx,%u\n",U(pi_ticks),U(pi_before),U(fast),
               U(end),U(restore),U(pi_err),ok);
        l1_work *w=l1_reset();
        while (ok && token_i<DECODE_COUNT) {
            ok=execute(w,token_i);
            token_i+=ok;
            sc64aux_poll();
        }
    }
    debugf("LDEC,DONE,1,%u,%u\n",ok,token_i);
    for (;;) {sc64aux_poll();wait_ms(10);}
}
