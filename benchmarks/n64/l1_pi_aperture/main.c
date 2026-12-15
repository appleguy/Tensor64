/* Read-only page sensitivity. Every request compared before any log traffic.
 * Fixed-width source windows. Interior copies have identical contents. */
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include "witness.h"
#define U(x) ((unsigned long)(x))
#define N 416u
#define LIMIT 2048u
#define TOTAL_EDITS 8192u
#define NB 256u
#include "timing.h"
static const uint8_t order[4][4]={{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
static uint32_t crc_table[256];
static uint32_t buf[32] __attribute__((aligned(128)));
typedef struct {unsigned request, word; uint32_t value;} delta;
static delta edits[LIMIT];
static unsigned wrong, dirty, requests, byte_total;
_Static_assert(sizeof(pit_want)==N*64 && sizeof(buf)==128,"geometry");
#ifdef PROBE_HOST
#include "mock.h"
#else
#include <libdragon.h>
#include "../common/t64_pi_profile.h"
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
_Static_assert(T64_PI_WINDOW == 0x000f0305u, "E3fix window");
#define REG32(addr) (*(volatile uint32_t *)(uintptr_t)(addr))
#define PIT_STATE REG32(0xa4600010u)
#define PIT_RESET() (PIT_STATE=1)
#define PIT_SYNC() __asm__ volatile("sync" ::: "memory")
#define PIT_LIMIT 93750000u
static bool pit_idle(void) {
    uint32_t start = TICKS_READ();
    while (PIT_STATE & 3u) {
        if ((uint32_t)(TICKS_READ() - start) >= PIT_LIMIT) return false;
    }
    PIT_SYNC();
    return (PIT_STATE & 7u) == 0;
}
static bool pit_transfer(uint32_t addr, uint32_t *dst, uint32_t bytes, uint32_t *ticks) {
    if (!pit_idle()) return false;
    uint32_t then = TICKS_READ();
    REG32(0xa4600000u) = (uint32_t)(uintptr_t)dst & 0x1fffffffu;
    REG32(0xa4600004u) = addr;
    PIT_SYNC();
    REG32(0xa460000cu) = bytes - 1;
    PIT_SYNC();
    if (!pit_idle()) return false;
    *ticks = (uint32_t)(TICKS_READ() - then);
    return *ticks != 0 && *ticks < PIT_LIMIT;
}
#endif

static void pit_crc_init(void) {
    for (unsigned i=0;i<256;i++) {
        uint32_t x=i;
        for (unsigned k=0;k<8;k++) x=(x>>1)^((x&1u)?0xedb88320u:0);
        crc_table[i]=x;
    }
}
static inline uint32_t feed(uint32_t v, uint32_t x) {
    for (int k=24;k>=0;k-=8)
        v=(v>>8)^crc_table[(v^(x>>k))&255u];
    return v;
}
static uint32_t pattern(unsigned a,unsigned i) {
    return 0x58e32d11u^(a*0x27d4eb2du)^(i*0x9e3779b1u);
}

static bool block(unsigned k) {
    unsigned r=k>>6, slot=(k>>4)&3, m=order[r][slot];
    unsigned c=(5*k+3*r+slot*4)&15;
    unsigned lead=(c&3)*8, intra=(c>>2)&1, wide=c>>3;
    unsigned bytes=wide?40:lead+16;
    unsigned wc=bytes/4, at=6-lead/4;
    unsigned d=0, n=0;
    uint32_t hash=~0u, total=0, min=~0u, max=0;
    if (!pit_idle()) return false;
    uint32_t init=t64_pi_read(), start=t64_pi_set(mode[m]);
    bool ok=(start==mode[m]);
    for (unsigned i=0;ok && i<2*N;i++) {
        bool rev=((i>=N)^(r&1))!=0;
        unsigned pg=rev?N-1-(i%N):(i%N);
        uint32_t cart=0x10000000u+((17+pg)<<17)+intra*4096u-lead;
        unsigned id=k*2*N+i;
        for (unsigned j=0;j<32;j++) buf[j]=pattern(id,j);
        data_cache_hit_writeback_invalidate(buf,sizeof(buf));
        uint32_t t=0;
        if (!pit_transfer(cart,buf+4,bytes,&t)) {ok=false;break;}
        data_cache_hit_invalidate(buf,sizeof(buf));
        for (unsigned j=0;j<32;j++) {
            if ((j<4 || j>=4+wc) && buf[j]!=pattern(id,j)) ok=false;
        }
        if (!ok || t>1000000u) {ok=false;break;}
        total+=t;
        if (t<min) min=t;
        if (t>max) max=t;
        hash=feed(feed(feed(hash,id),cart),bytes);
        unsigned prev=n;
        for (unsigned j=0;j<wc;j++) {
            uint32_t got=buf[4+j];
            hash=feed(hash,got);
            if (got==pit_want[pg][at+j]) continue;
            if (n>=LIMIT || wrong+n>=TOTAL_EDITS) {ok=false;break;}
            edits[n++]=(delta){i,j,got};
        }
        d+=n!=prev;
        ++requests;
        byte_total+=bytes;
    }
    uint32_t end=t64_pi_read(), state=PIT_STATE;
    if (state&7u) {
        PIT_RESET();PIT_SYNC();
        ok=false;
        if (!pit_idle()) return false;
    }
    uint32_t restored=t64_pi_set(init);
    if (!ok || end!=start || restored!=init) return false;
    dirty+=d;
    wrong+=n;
    debugf("PIT,B,%u,%u,%u,%u,%u,%08lx,%08lx,%08lx,%08lx,%08lx,%lu,%lu,%lu,%u,%u,%08lx\n",
        k,m,intra,lead,bytes,U(init),U(start),U(end),U(restored),U(state),U(total),U(min),U(max),d,n,U(~hash));
    for (unsigned j=0;j<n;j++)
        debugf("PIT,X,%u,%u,%u,%08lx\n",k,edits[j].request,edits[j].word,U(edits[j].value));
    return true;
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("PI timing","raw v1");
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    wait_ms(3000);
    if ((PIT_STATE&7u)==4u) {PIT_RESET();PIT_SYNC();}
    if (!pit_idle()) return 1;
    pit_crc_init();
    debugf("PIT,START,1,E3fix-ceea59df," PIT_SOURCE ",17,%u,%u,%u,%u\n",N,NB,LIMIT,TOTAL_EDITS);
    unsigned k=0;
    for (;k<NB;k++) {
        if (!block(k)) break;
        if ((k&15)==15) sc64aux_poll();
    }
    if (!pit_idle()) return 1;
    bool ok=k==NB && requests==2*N*NB && !((dirty>0)^(wrong>0));
    debugf("PIT,DONE,1,%u,%u,%u,%u,%u,%u,%u\n",ok,ok&&!wrong,k,requests,byte_total,dirty,wrong);
#ifdef PROBE_HOST
    return ok?0:1;
#else
    for (;;) {sc64aux_poll();wait_ms(10);}
#endif
}
