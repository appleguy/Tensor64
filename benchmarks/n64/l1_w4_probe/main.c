#include <libdragon.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_pi_profile.h"

#define ALIGNED __attribute__((aligned(16)))
#include "fixture.h"

#if T64_PI_PWD != 3
#error The L1 panel requires the E3fix PI window
#endif

DEFINE_RSP_UCODE(rsp_l1w4);

enum { N=512, STRIPES=16, CASES=8, TRIALS=3, COUNT_HZ=46875000 };
enum { KERNEL, RESIDENT, SHORT, LONG, CPU_LAST, PI_LAST, MODES };
#define PUBLISHED (SP_DMEM[0xf10 / 4])

typedef struct {
    struct { int16_t pair[64]; uint16_t rem[32]; } group[8];
    struct { int16_t high, low; } bias[8];
} operand;
_Static_assert(sizeof(operand)==1568, "activation DMA length");
static uint8_t body[16*8*1032] ALIGNED;
static uint8_t pending[74304] ALIGNED;
static operand act ALIGNED;
static uint16_t halves[2*N] ALIGNED;
static float out[N] ALIGNED;
static uint32_t args[8] ALIGNED;
static uint32_t cart;

static uint32_t hash32(const void *p, unsigned n) {
    const uint8_t *s=p;
    uint32_t h=2166136261u;
    for (unsigned i=0; i<n; ++i) h=(h^s[i])*16777619u;
    return h;
}

static void prepare(const int16_t *x, bool fast) {
    for (unsigned g=0; g<8; ++g) {
        int sum=0;
        for (unsigned j=0; j<32; ++j) {
            int l=*x++, r=*x++;
            int q=r>>4;
            if (fast) {
                q=(r+7+(q&1))>>4;
                r=q*16;
            }
            sum+=l+r;
            act.group[g].pair[2*j]=(int16_t)l;
            act.group[g].pair[2*j+1]=(int16_t)(q-l);
            act.group[g].rem[j]=(uint16_t)((r&15)<<12);
        }
        /* RSP seeds D*128 with -1024*sum before the first MAC.
         * The signed range includes all 32 rounded odd values. */
        act.bias[g].high=(int16_t)((-sum)>>4);
        act.bias[g].low=(int16_t)((-sum)&15);
    }
    data_cache_hit_writeback(&act,sizeof(act));
}

static inline int32_t join(unsigned i) {
    unsigned start=(i&~7u)*2+(i&7u);
    return (int32_t)(((uint32_t)halves[start+8]<<16)|halves[start]);
}

static void consume(unsigned stripe) {
    unsigned first=stripe*32;
    data_cache_hit_invalidate(halves+first*2,128);
    for (unsigned i=first; i<first+32; ++i)
        out[i]=(float)join(i)*(1.0f/(8191.0f*64.0f));
}

static bool measure(unsigned fast,unsigned mode,unsigned id,unsigned trial) {
    const unsigned len=mode==LONG?74304:mode>=SHORT?16512:0;
    uint32_t prior=0,phase=0,restore=0;
    dma_wait();
    if (len) {
        /* Poison the checksum sample outside timing. A missed PI request
         * cannot reuse the previous transfer's bytes. */
        memset(pending,0,len);
        data_cache_hit_writeback_invalidate(pending,len);
        prior=t64_pi_read();
        phase=t64_pi_set(T64_PI_WINDOW);
        if (phase!=T64_PI_WINDOW) { t64_pi_set(prior); return false; }
    }
    memset(halves,0xa5,sizeof(halves));
    data_cache_hit_writeback_invalidate(halves,sizeof(halves));
    if (mode==KERNEL) prepare(acts[id],fast);
    uint32_t begin=TICKS_READ(), pi=0, cpu=0, seen=0;
    if (mode!=KERNEL) prepare(acts[id],fast);
    uint32_t prepared=TICKS_READ();
    args[0]=PhysicalAddr(&act);
    args[1]=PhysicalAddr(body);
    args[2]=PhysicalAddr(halves);
    args[3]=STRIPES; args[4]=0; args[5]=fast;
    data_cache_hit_writeback(args,sizeof(args));
    rsp_load_data(args,sizeof(args),0xf00);
    uint32_t launch=TICKS_READ();
    if (len && mode!=PI_LAST) { pi=TICKS_READ(); dma_read_async(pending,cart,len); }
    uint32_t run=TICKS_READ();
    rsp_run_async();
    for (unsigned s=0; s<STRIPES; ++s) {
        while (PUBLISHED<=s) {
            if ((*SP_STATUS&SP_STATUS_HALTED) || TICKS_READ()-run>COUNT_HZ) {
                if (PUBLISHED<=s) goto fail;
                break;
            }
        }
        if (!s) seen=TICKS_READ();
        if (mode!=KERNEL && mode!=CPU_LAST) {
            uint32_t a=TICKS_READ();
            consume(s);
            cpu+=TICKS_READ()-a;
        }
    }
    while (!(*SP_STATUS&SP_STATUS_HALTED)) if (TICKS_READ()-run>COUNT_HZ) goto fail;
    uint32_t stopped=TICKS_READ();
    if (mode==CPU_LAST) {
        uint32_t a=TICKS_READ();
        for (unsigned s=0; s<STRIPES; ++s) consume(s);
        cpu=TICKS_READ()-a;
    }
    if (mode==PI_LAST) { pi=TICKS_READ(); dma_read_async(pending,cart,len); }
    uint32_t ready=TICKS_READ();
    if (len) dma_wait();
    uint32_t end=TICKS_READ();
    if (len) {
        restore=t64_pi_set(prior);
        if (prior!=restore || hash32(pending,len)!=(len==16512?SHORT_FNV:PARTIAL_FNV)) return false;
    }
    if (mode==KERNEL) data_cache_hit_invalidate(halves,sizeof(halves));
    for (unsigned j=0; j<N; ++j) {
        int32_t target=gold[fast*CASES+id][j];
        if (join(j)!=target || (mode!=KERNEL && out[j]!=(float)target*(1.0f/(8191.0f*64.0f)))) {
            debugf("ERROR,W4,trial=%u,mode=%u,fast=%u,id=%u,lane=%u,want=%ld,got=%ld\n",
                trial,mode,fast,id,j,(long)target,(long)join(j));
            return false;
        }
    }
    debugf("WFOUR,R,%u,%u,%u,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%u,%lu,%08lx,%08lx,%08lx,%08lx\n",
           trial,mode,fast,id,(unsigned long)(prepared-begin),(unsigned long)(launch-prepared),
           (unsigned long)(seen-run),(unsigned long)(stopped-run),(unsigned long)cpu,
           (unsigned long)(ready-begin),(unsigned long)(end-ready),(unsigned long)(end-begin),len,
           (unsigned long)(len?pi-begin:0),(unsigned long)prior,(unsigned long)phase,
           (unsigned long)restore,(unsigned long)hash32(halves,sizeof(halves)));
    return true;
fail:
    if (len) { dma_wait(); t64_pi_set(prior); }
    return false;
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("L1 scaled W4", "paired-Q6");
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    rsp_init();
    wait_ms(3000);
    bool ok=dfs_init(DFS_DEFAULT_LOCATION)==DFS_ESUCCESS;
    cart=ok?(dfs_rom_addr("panel.bin")&0x1fffffffu):0;
    ok=ok && cart>=0x10000000u && dfs_rom_size("panel.bin")==sizeof(body);
    if (ok) {
        dma_wait();
        uint32_t boot=t64_pi_read();
        ok=t64_pi_set(T64_PI_WINDOW)==T64_PI_WINDOW;
        if (ok) dma_read(body,cart,sizeof(body));
        dma_wait();
        ok=t64_pi_set(boot)==boot && ok && hash32(body,sizeof(body))==PANEL_FNV;
        rsp_load(&rsp_l1w4);
    }
    debugf("WFOUR,START,1," T64_PI_REQUIRED ",%s,%08lx,%u,%u,%u,%u\n",
        SOURCE_SHA,(unsigned long)PANEL_FNV,(unsigned)sizeof(body),TRIALS,CASES,ok);
    unsigned rows=0;
    for (unsigned t=0; ok && t<TRIALS; ++t)
        for (unsigned k=0; ok && k<MODES; ++k)
            for (unsigned j=0; ok && j<CASES; ++j)
                for (unsigned z=0; ok && z<2; ++z) {
                    ok=measure((j+t+z)&1,(k+2*t)%MODES,(j+t)%CASES,t);
                    rows+=ok;
                    sc64aux_poll();
                }
    debugf("WFOUR,DONE,1,%u,%u,%lu,%08lx\n",ok,rows,(unsigned long)PUBLISHED,(unsigned long)*SP_STATUS);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
