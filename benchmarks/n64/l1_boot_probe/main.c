/* R1 physical cart and residency check. No model arithmetic or SD traffic.
 * The low arena belongs to the executable and UI. Only touch the high
 * interval after a real allocation proves ownership of the entire range. */
#include <libdragon.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "../common/t64_status.h"
#include "../common/t64_pi_profile.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
#if T64_PI_PWD != 0 && T64_PI_PWD != 3
#error Require PWD0 (default) or qualified E3fix Domain 1 profile
#endif
typedef struct { uint32_t bus, dst, size, crc; } command_t;
typedef struct { uint32_t first, count, bytes, crc; } phase_t;
#include "manifest.h"
#define DMA_STATE (*(volatile uint32_t *)(uintptr_t)0xa4600010u)
#define MEM(dst) ((void *)(uintptr_t)(0x80000000u | (dst)))
#define AREA MEM(LOWER)
#define LENGTH (UPPER-LOWER)
#define U(v) ((unsigned long)(v))
static uint32_t table[256];

static uint32_t checksum(const uint8_t *p, unsigned n) {
    uint32_t c=~0u;
    for (unsigned i=0; i<n; i++) c=(c>>8)^table[(uint8_t)(c^p[i])];
    return ~c;
}

static bool arena(void) {
    uint32_t size=get_memory_size(), start=0, bytes=0;
    void *a=NULL;
    if (size==8*1024*1024) {
        /* A single allocation, with 192 KiB guaranteed to the linked image.
           realloc can require a full-sized second extent on this libc. */
        bytes=UPPER-0x30000u;
        a=malloc(bytes);
        if (a) start=PhysicalAddr(a);
    }
    bool ok=a && start<=LOWER && start+bytes>=UPPER && start+bytes<=size;
    debugf("LBOOT,ARENA,%lx,%lx,%lx,%lx,%lx,%u\n",U(size),U(start),U(bytes),U(LOWER),U(UPPER),ok);
    if (!ok) return false;
    for (uint32_t i=0; i<256; i++) {
        uint32_t c=i;
        for (unsigned j=0; j<8; j++) c=(c>>1)^(0xedb88320u & (0u-(c&1)));
        table[i]=c;
    }
    memset(AREA,0xa5,LENGTH);
    data_cache_hit_writeback_invalidate(AREA,LENGTH);
    return true;
}

static bool run(unsigned phase, bool burst) {
    const phase_t *p=phases+phase;
    unsigned n=0, bytes=0;
    uint32_t err=0, sum=0, slow=0, failed=0, got=0, wanted=0;
    dma_wait();
    const uint32_t before=t64_pi_read(), incoming=DMA_STATE;
    if (incoming&7) return false;
    const uint32_t fast=t64_pi_set(T64_PI_WINDOW);
    bool ok=fast==T64_PI_WINDOW;
    /* All CPU access to the allocated interval is read-only after the
       initial writeback. Burst uses no cached reads before its final fence. */
    if (burst) data_cache_hit_invalidate(AREA,LENGTH);
    const uint32_t start=TICKS_READ();
    for (unsigned i=0; ok && i<p->count; i++) {
        const command_t *c=commands+p->first+i;
        if (c->dst<LOWER || c->dst>=UPPER || !c->size || c->size>UPPER-c->dst ||
            (c->dst&15) || ((c->size|c->bus)&7)) { ok=false; break; }
        void *dst=MEM(c->dst);
        if (!burst) data_cache_hit_invalidate(dst,(c->size+15)&~15u);
        uint32_t t=TICKS_READ();
        dma_read_raw_async(dst,c->bus,c->size);
        dma_wait();
        uint32_t dt=TICKS_READ()-t;
        sum+=dt;
        if (dt>slow) slow=dt;
        err|=(DMA_STATE&7);
        if (err) { ok=false; break; }
        if (!burst) {
            got=checksum(dst,c->size);
            if (got!=c->crc) {
                failed=p->first+i;
                wanted=c->crc;
                ok=false;
                break;
            }
        }
        n++;
        bytes+=c->size;
    }
    uint32_t elapsed=TICKS_READ()-start;
    dma_wait();
    const uint32_t end=t64_pi_read();
    const uint32_t restore=t64_pi_set(before);
    err|=(DMA_STATE&7);
    data_cache_hit_invalidate(AREA,LENGTH);
    const uint32_t full=checksum(AREA,LENGTH);
    ok=ok && !err && n==p->count && bytes==p->bytes && end==fast &&
       restore==before && full==p->crc;
    debugf("LBOOT,PHASE,%u,%u,%u,%u,%lu,%lu,%lu,%08lx,%lx,%lx,%lx,%lx,%lx,%u\n",
           phase,burst,n,bytes,U(sum),U(slow),U(elapsed),U(full),U(before),U(fast),U(end),U(restore),U(err),ok);
    if (!ok) debugf("LBOOT,ERROR,%u,%lu,%08lx,%08lx,%08lx\n",phase,U(failed),U(got),U(wanted),U(p->crc));
    return ok;
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("L1 cart and banks","CRC + PI");
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    wait_ms(3000);
    dma_wait();
    const uint32_t incoming=DMA_STATE;
    if ((incoming&7)==4) { DMA_STATE=1; __asm__ volatile ("sync" ::: "memory"); }
    const uint32_t idle=DMA_STATE;
    debugf("LBOOT,START,1," T64_PI_REQUIRED ",%s,%s,%lx,%lx\n",MANIFEST_SHA,CAPSULE_SHA,U(incoming),U(idle));
    bool ok=!(idle&7) && arena();
    unsigned completed=0;
    for (unsigned i=0; ok && i<PHASES; i++) {
        ok=run(i,false);
        completed+=ok;
        sc64aux_poll();
        if (ok && i>=2) {
            ok=run(i,true);
            completed+=ok;
            sc64aux_poll();
        }
    }
    debugf("LBOOT,DONE,1,%u,%u\n",ok,completed);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
