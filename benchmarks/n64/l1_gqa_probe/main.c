#include <libdragon.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_pi_profile.h"
#include "../heldout_x5_v6/x5v6_expf.h"
#include "fixture.h"

#if T64_PI_PWD != 3
#error The paired attention panel requires the qualified E3fix window
#endif
DEFINE_RSP_UCODE(rsp_l1gqa);
#define A16 __attribute__((aligned(16)))
#define DMA_STATE (*(volatile uint32_t *)(uintptr_t)0xa4600010u)
#define DONE SP_DMEM[0xf18/4]
enum { CASES=16, MODES=8, TRIALS=3, DMA_BYTES=16512, LIMIT=46875000 };
typedef struct {
    int16_t q[2][64];
    float qs[2];
    uint16_t ks[128], vs[128];
    int8_t k[128][64], v[128][64];
    int32_t qk[2][128];
    int16_t a[2][128];
    float ws[2];
    int32_t av[2][64];
    float out[2][64];
} Pair;
_Static_assert(sizeof(Pair)==19728, "record packing");
static Pair panel[CASES] A16;
static int8_t keys[16][64][8] A16;
static int8_t blocked[8][128][8] A16;
static int8_t linear[128][64] A16;
static int16_t query[2][64] A16, coeff[2][128] A16;
static uint32_t args[8] A16, cart;
static uint16_t dots[2][16][2][8] A16, sums[2][8][2][8] A16;
static float ks[128] A16, vs[128] A16, scratch[128] A16, scores[128] A16;
static float ws[2] A16, out[2][64] A16;
static uint8_t pending[DMA_BYTES] A16;

static uint32_t hash32(const void *ptr,unsigned n) {
    const uint8_t *b=ptr;
    uint32_t h=2166136261u;
    for (unsigned i=0;i<n;i++) h=(h^b[i])*16777619u;
    return h;
}

static float scale(uint16_t h) {
    /* The stored K/V scales are strictly positive, finite binary16 normals. */
    union { uint32_t u; float f; } v;
    v.u=((uint32_t)h<<13)+0x38000000u;
    return v.f;
}

static inline int32_t unpack(const uint16_t p[2][8],unsigned i) {
    return (int32_t)(((uint32_t)p[1][i]<<16)|p[0][i]);
}

static bool run(bool av,bool independent,bool stride) {
    args[0]=av?PhysicalAddr(coeff):PhysicalAddr(query);
    args[1]=av?(stride?PhysicalAddr(linear):PhysicalAddr(blocked)):PhysicalAddr(keys);
    args[2]=av?PhysicalAddr(sums):PhysicalAddr(dots);
    args[3]=av; args[4]=independent; args[5]=av && stride; args[6]=0; args[7]=0;
    data_cache_hit_writeback(args,sizeof(args));
    rsp_load_data(args,sizeof(args),0xf00);
    const uint32_t start=TICKS_READ();
    rsp_run_async();
    while (!(*SP_STATUS&SP_STATUS_HALTED)) if (TICKS_READ()-start>LIMIT) return false;
    if (DONE!=0x4751 || (*SP_STATUS&12)) return false;
    if (av) data_cache_hit_invalidate(sums,sizeof(sums));
    else data_cache_hit_invalidate(dots,sizeof(dots));
    return true;
}

static float reference(float mx, int16_t *a) {
    float sum=0.0f, maxw=0.0f;
    for (unsigned i=0;i<128;i++) {
        scores[i]=x5v6_expf(scores[i]-mx);
        sum+=scores[i];
    }
    for (unsigned i=0;i<128;i++) {
        const float v=(scores[i]/sum)*vs[i];
        if (v>maxw) maxw=v;
        scores[i]=v;
    }
    const float s=maxw/32767.0f<1e-12f?1e-12f:maxw/32767.0f;
    for (unsigned i=0;i<128;i++) a[i]=(int16_t)x5v6_roundf(scores[i]/s);
    return s;
}

static void bridge(const Pair *p,bool fast) {
    for (unsigned i=0;i<128;i++) {
        ks[i]=scale(p->ks[i]);
        vs[i]=scale(p->vs[i]);
    }
    for (unsigned h=0;h<2;h++) {
        float mx=-3.4028234e38f;
        const float q=p->qs[h];
        for (unsigned i=0;i<128;i++) {
            const float d=(float)unpack(dots[h][i/8],i&7);
            const float v=fast?((d*(q*0.125f))*ks[i]):(((d*q)*ks[i])*0.125f);
            if (v>mx) mx=v;
            scores[i]=v;
        }
        ws[h]=fast?x5v6_softmax_codes(scores,scratch,128,mx,vs,coeff[h]):reference(mx,coeff[h]);
    }
    data_cache_hit_writeback(coeff,sizeof(coeff));
}

static void prepare(const Pair *p) {
    for (unsigned t=0;t<128;t++)
        for (unsigned d=0;d<64;d++) {
            keys[t/8][d][t&7]=p->k[t][d];
            blocked[d/8][t][d&7]=p->v[t][d];
        }
    memcpy(linear,p->v,sizeof(linear));
    memcpy(query,p->q,sizeof(query));
    data_cache_hit_writeback(keys,sizeof(keys));
    data_cache_hit_writeback(blocked,sizeof(blocked));
    data_cache_hit_writeback(linear,sizeof(linear));
    data_cache_hit_writeback(query,sizeof(query));
    /* Poison every output, including all 32-bit halves. */
    memset(dots,0xa5,sizeof(dots));
    memset(sums,0xa5,sizeof(sums));
    data_cache_hit_writeback_invalidate(dots,sizeof(dots));
    data_cache_hit_writeback_invalidate(sums,sizeof(sums));
    /* Every PI trial must change every byte, including a consecutive read of
       the same payload in a different arm. Keep this outside the timer. */
    const uint8_t *src=(const uint8_t *)p;
    for (unsigned i=0;i<sizeof(pending);i++) pending[i]=(uint8_t)~src[i];
    data_cache_hit_writeback_invalidate(pending,sizeof(pending));
    data_cache_hit_writeback_invalidate((void *)p,sizeof(*p));
}

static bool measure(unsigned trial,unsigned id,unsigned mode) {
    const Pair *p=panel+id;
    const bool independent=mode==0 || mode==5, stride=mode==2 || mode==4 || mode==7;
    const bool fast=mode>=3, pi=mode>=6;
    prepare(p);
    dma_wait();
    const uint32_t inbound=DMA_STATE;
    const uint32_t prior=t64_pi_read(), phase=t64_pi_set(T64_PI_WINDOW);
    if (phase!=T64_PI_WINDOW || (inbound&7)) {
        t64_pi_set(prior);
        debugf("GQAX,FAIL,inbound,%lx\n",(unsigned long)inbound);
        return false;
    }
    const uint32_t begin=TICKS_READ();
    if (pi) dma_read_raw_async(pending,cart+id*sizeof(*p),DMA_BYTES);
    const uint32_t start=TICKS_READ();
    if (!run(false,independent,false)) goto fail;
    const uint32_t k=TICKS_READ();
    bridge(p,fast);
    const uint32_t middle=TICKS_READ();
    if (!run(true,independent,stride)) goto fail;
    const uint32_t v=TICKS_READ();
    for (unsigned h=0;h<2;h++)
        for (unsigned i=0;i<64;i++) out[h][i]=ws[h]*(float)unpack(sums[h][i/8],i&7);
    const uint32_t ready=TICKS_READ();
    dma_wait();
    const uint32_t end=TICKS_READ();
    const uint32_t status=DMA_STATE;
    const uint32_t restore=t64_pi_set(prior);
    if (pi) data_cache_hit_invalidate(pending,sizeof(pending));
    unsigned badK=0,badV=0;
    for (unsigned h=0;h<2;h++) {
        for (unsigned i=0;i<128;i++) badK+=p->qk[h][i]!=unpack(dots[h][i/8],i&7);
        for (unsigned i=0;i<64;i++) badV+=p->av[h][i]!=unpack(sums[h][i/8],i&7);
    }
    const bool badA=memcmp(p->a,coeff,sizeof(coeff)), badW=memcmp(p->ws,ws,sizeof(ws));
    const bool badO=memcmp(p->out,out,sizeof(out)), badP=pi && memcmp(p,pending,sizeof(pending));
    debugf("GQAX,R,%u,%u,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%08lx,%08lx,%08lx,%lx,%u,%u,%u,%u,%u,%u,%08lx\n",
        trial,id,mode,(unsigned long)(start-begin),(unsigned long)(k-start),
        (unsigned long)(middle-k),(unsigned long)(v-middle),(unsigned long)(ready-v),
        (unsigned long)(end-ready),(unsigned long)(end-begin),(unsigned long)prior,
        (unsigned long)phase,(unsigned long)restore,(unsigned long)status,
        badK,badA,badW,badV,badO,badP,(unsigned long)hash32(out,sizeof(out)));
    return !badK && !badA && !badW && !badV && !badO && !badP && !(status&7) && restore==prior;
fail:
    dma_wait();
    t64_pi_set(prior);
    debugf("GQAX,FAIL,%u,%u,%u,%08lx,%08lx\n",trial,id,mode,(unsigned long)*SP_STATUS,(unsigned long)DONE);
    return false;
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("L1 paired attention", "QK + V");
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    rsp_init();
    wait_ms(3000);
    dma_wait();
    const uint32_t incoming=DMA_STATE;
    /* Report any old error before we own the PI. Never reset a busy bus,
       and fail on any subsequent error, including DFS work. */
    if ((incoming&7)==4) { DMA_STATE=1; __asm__ volatile ("sync" ::: "memory"); }
    const uint32_t idle=DMA_STATE;
    bool ok=!(idle&7) && dfs_init(DFS_DEFAULT_LOCATION)==DFS_ESUCCESS;
    cart=ok?(dfs_rom_addr("gqa.bin")&0x1fffffffu):0;
    ok=ok && cart>=0x10000000u && cart<=0x14000000u-sizeof(panel)
        && !(cart&1) && dfs_rom_size("gqa.bin")==sizeof(panel);
    if (ok) {
        dma_wait();
        const uint32_t boot=t64_pi_read();
        ok=t64_pi_set(T64_PI_WINDOW)==T64_PI_WINDOW;
        if (ok) dma_read(panel,cart,sizeof(panel));
        dma_wait();
        ok=t64_pi_set(boot)==boot && ok && hash32(panel,sizeof(panel))==FIXTURE_FNV;
        rsp_load(&rsp_l1gqa);
    }
    dma_wait();
    const uint32_t loaded=DMA_STATE;
    ok=ok && !(loaded&7);
    debugf("GQAX,BOOT,%lx,%lx,%lx\n",(unsigned long)incoming,(unsigned long)idle,(unsigned long)loaded);
    debugf("GQAX,START,1," T64_PI_REQUIRED ",%s,%s,%08lx,%lu,%u,%u,%u,%u\n",
        SOURCE_SHA,FIXTURE_SHA,(unsigned long)FIXTURE_FNV,(unsigned long)sizeof(panel),TRIALS,CASES,MODES,ok);
    unsigned n=0;
    for (unsigned t=0;ok && t<TRIALS;t++)
        for (unsigned j=0;ok && j<CASES;j++)
            for (unsigned z=0;ok && z<MODES;z++) {
                ok=measure(t,(j+3*t)%CASES,(z+3*j+5*t)%MODES);
                n+=ok;
                sc64aux_poll();
            }
    debugf("GQAX,DONE,1,%u,%u,%lu,%08lx\n",ok,n,(unsigned long)DONE,(unsigned long)*SP_STATUS);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
