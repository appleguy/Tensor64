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
#include "l1_bridge.h"

#if T64_PI_PWD != 0 && T64_PI_PWD != 3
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

static uint32_t extend(uint32_t h,const void *ptr,unsigned n) {
    const uint8_t *b=ptr;
    for (unsigned i=0;i<n;i++) h=(h^b[i])*16777619u;
    return h;
}

static uint32_t hash32(const void *ptr,unsigned n) {
    return extend(2166136261u,ptr,n);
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

/* One 4-head site, with an independent physical visibility and neighbour
   witness. The write path never uses CDE for a partial line. */
typedef struct {
    uint8_t before[16];
    int8_t k[16][64][8];
    int8_t v[8192];
    uint16_t scales[128][2];
    uint8_t after[16];
} History;
_Static_assert(sizeof(History)==16928, "guarded head");
_Static_assert(__builtin_offsetof(Pair,v)%8==0 && sizeof(Pair)%8==0, "ld alignment");
static History histories[4] A16;

static inline void wbline(void *p) {
    __asm__ volatile("cache 0x15,0(%0)" :: "r"(p) : "memory");
}
static inline void copy8(void *dst,const void *src) {
    __asm__ volatile("ld $8,0(%0)\n\tsd $8,0(%1)" :: "r"(src),"r"(dst) : "$8","memory");
}
static inline void fill16(void *dst,const void *src,bool allocate) {
    /* Load both halves before CDE, even on a source/destination index alias. */
    if (allocate) {
        __asm__ volatile("ld $8,0(%0)\n\tld $9,8(%0)\n\tcache 0x0d,0(%1)\n\t"
            "sd $8,0(%1)\n\tsd $9,8(%1)" :: "r"(src),"r"(dst) : "$8","$9","memory");
    } else {
        __asm__ volatile("ld $8,0(%0)\n\tld $9,8(%0)\n\t"
            "sd $8,0(%1)\n\tsd $9,8(%1)" :: "r"(src),"r"(dst) : "$8","$9","memory");
    }
    wbline(dst);
}
enum { WRITE_CASES=5, WRITE_TRIALS=4 };
static bool append_trial(unsigned round,unsigned mode) {
    /* Each new round starts from cold, independent, line-aligned planes.
       Pass 0/1 writes even/odd positions leaving every neighbour poisoned.
       Pass 2/3 writes all slots forward or through wrap. */
    memset(histories,0xa5,sizeof(histories));
    data_cache_hit_writeback_invalidate(histories,sizeof(histories));
    dma_wait();
    const uint32_t prior=t64_pi_read(), phase=t64_pi_set(T64_PI_WINDOW);
    const unsigned rows=round<2 ? 64:128;
    uint32_t kt=0,vt=0,st=0;
    for (unsigned n=0;n<rows;n++) {
        unsigned t=round<2 ? 2*n+round : (n+(round==2 ? 0:117))&127;
        uint32_t a=TICKS_READ();
        for (unsigned h=0;h<4;h++) {
            const int8_t *src=panel[h+4*round].k[t];
            int8_t (*tile)[8]=histories[h].k[t/8];
            for (unsigned d=0;d<64;d+=2) {
                tile[d][t&7]=src[d];
                tile[d+1][t&7]=src[d+1];
                if (mode!=4) wbline(tile[d]);
            }
            if (mode==4) data_cache_hit_writeback_invalidate(tile,512);
        }
        __asm__ volatile("sync" ::: "memory");
        uint32_t b=TICKS_READ();
        for (unsigned h=0;h<4;h++) {
            const int8_t *src=panel[h+4*round].v[t];
            int8_t *dst=histories[h].v;
            if (mode==1 || mode==2) {
                for (unsigned d=0;d<64;d+=16)
                    fill16(dst+64*t+d,src+d,mode==2);
            } else {
                /* Only mode 3 uses KSEG1 and never via a cached alias. */
                if (mode==3) dst=(int8_t *)UncachedAddr(dst);
                for (unsigned d=0;d<64;d+=8) {
                    int8_t *p=dst+128*d+8*t;
                    copy8(p,src+d);
                    if (mode!=3) wbline(p);
                }
            }
        }
        __asm__ volatile("sync" ::: "memory");
        uint32_t c=TICKS_READ();
        for (unsigned h=0;h<4;h++) {
            const Pair *p=panel+h+4*round;
            histories[h].scales[t][0]=p->ks[t];
            histories[h].scales[t][1]=p->vs[t];
            wbline(histories[h].scales[t]);
        }
        __asm__ volatile("sync" ::: "memory");
        uint32_t d=TICKS_READ();
        kt+=b-a;
        vt+=c-b;
        st+=d-c;
    }
    uint32_t status=DMA_STATE;
    uint32_t restored=t64_pi_set(prior);
    uint32_t sig=hash32((const void *)UncachedAddr(histories),sizeof(histories));
    debugf("GQAX,WRITE,%u,%u,%u,%lu,%lu,%lu,%08lx,%08lx,%08lx,%lx,%08lx\n",
        round,mode,rows,(unsigned long)kt,(unsigned long)vt,(unsigned long)st,
        (unsigned long)prior,(unsigned long)phase,(unsigned long)restored,
        (unsigned long)status,(unsigned long)sig);
    return phase==T64_PI_WINDOW && restored==prior && !(status&7);
}

/* Four independent KV heads. Each uses both GQA queries before release.
   Separate, full-line regions avoid CPU/SP aliases during overlap. */
typedef struct {
    int16_t q[2][64];
    uint16_t dots[2][16][2][8];
    int16_t a[2][128];
    uint16_t sums[2][8][2][8];
    float out[2][64];
    float qs[2], ws[2];
} Work;
_Static_assert(sizeof(Work)==2832, "DMA region alignment");
enum { P_ISSUE, P_SEND, P_WAIT, P_SOFT, P_OUT, P_DRAIN, GROUP_BYTES=4*DMA_BYTES };
typedef struct {
    uint32_t last, ticks[6], start;
    unsigned calls,live,compact,bridge;
} Clock;
static Work work[4] A16;
static uint32_t batch[2][8] A16;
static uint8_t stream[GROUP_BYTES] A16;

static inline void mark(Clock *c,unsigned part) {
    uint32_t now=TICKS_READ();
    c->ticks[part]+=now-c->last;
    c->last=now;
}

static void descriptor(unsigned pos,unsigned op,unsigned compact) {
    unsigned h=op&3;
    bool av=op>=4;
    uint32_t *b=batch[pos];
    Work *w=&work[h];
    b[0]=av?PhysicalAddr(w->a):PhysicalAddr(w->q);
    b[1]=av?PhysicalAddr(histories[h].v):PhysicalAddr(histories[h].k);
    b[2]=av?PhysicalAddr(w->sums):PhysicalAddr(w->dots);
    b[3]=av;
    b[4]=b[5]=b[7]=0;
    b[6]=compact;
}

/* IDs 0..3 are QK and 4..7 are AV. Always wait for both descriptors
   before reusing the one command area. A negative next means single. */
static void launch(Clock *c,unsigned op,int next) {
    descriptor(0,op,c->compact);
    if (next>=0) {
        descriptor(1,(unsigned)next,c->compact);
        batch[0][7]=1;
    }
    unsigned bytes=next>=0?64:32;
    data_cache_hit_writeback(batch,bytes);
    rsp_load_data(batch,bytes,0xf00);
    c->start=TICKS_READ();
    rsp_run_async();
    c->calls++;
    mark(c,P_SEND);
}

static bool collect(Clock *c) {
    while (!(*SP_STATUS&SP_STATUS_HALTED)) if (TICKS_READ()-c->start>LIMIT) return false;
    if (DONE!=0x4751 || (*SP_STATUS&12)) return false;
    /* Destinations were writeback-invalidated before the whole group.
       No CPU access to a pending region until collect returns. */
    mark(c,P_WAIT);
    return true;
}

static void convert_pair(Clock *c,unsigned h) {
    Work *w=&work[h];
    unsigned t=0;
    if (c->bridge&1) {
        for (;t+1<c->live;t+=2)
            expand_two(histories[h].scales+t,ks+t,vs+t);
    }
    for (unsigned i=t;i<c->live;i++) {
        ks[i]=scale(histories[h].scales[i][0]);
        vs[i]=scale(histories[h].scales[i][1]);
    }
    for (unsigned q=0;q<2;q++) {
        float mx=-3.4028234e38f;
        float f=w->qs[q]*0.125f;
        for (unsigned i=0;i<c->live;i++) {
            const float d=(float)unpack(w->dots[q][i/8],i&7);
            const float v=(d*f)*ks[i];
            if (v>mx) mx=v;
            scores[i]=v;
        }
        w->ws[q]=(c->bridge&2)?pair_codes(scores,scratch,c->live,mx,vs,w->a[q]):
                                  x5v6_softmax_codes(scores,scratch,c->live,mx,vs,w->a[q]);
        /* AV always owns a full coefficient vector. Never depend on pad values. */
        memset(w->a[q]+c->live,0,2*(128-c->live));
    }
    data_cache_hit_writeback(w->a,sizeof(w->a));
    mark(c,P_SOFT);
}

static void finish_pair(Clock *c,unsigned h) {
    Work *w=&work[h];
    for (unsigned q=0;q<2;q++)
        for (unsigned i=0;i<64;i++)
            w->out[q][i]=w->ws[q]*(float)unpack(w->sums[q][i/8],i&7);
    mark(c,P_OUT);
}

static bool chain(Clock *c,unsigned mode) {
    if (mode==0) {
        for (unsigned h=0;h<4;h++) {
            launch(c,h,-1);
            if (!collect(c)) return false;
            convert_pair(c,h);
            launch(c,h+4,-1);
            if (!collect(c)) return false;
            finish_pair(c,h);
        }
        return true;
    }
    launch(c,0,-1);
    if (!collect(c)) return false;
    if (mode==1) {
        for (unsigned i=1;i<=4;i++) {
            launch(c,i,-1);
            convert_pair(c,i-1);
            if (!collect(c)) return false;
        }
        for (unsigned i=5;i<=7;i++) {
            launch(c,i,-1);
            finish_pair(c,i-5);
            if (!collect(c)) return false;
        }
    } else {
        /* Cover the first two softmax calls with two RSP commands each.
           Final AV overlaps the first three output conversions. */
        launch(c,1,2);
        convert_pair(c,0);
        if (!collect(c)) return false;
        launch(c,3,4);
        convert_pair(c,1);
        if (!collect(c)) return false;
        for (unsigned i=5;i<=6;i++) {
            launch(c,i,-1);
            convert_pair(c,i-3);
            if (!collect(c)) return false;
        }
        launch(c,7,-1);
        for (unsigned h=0;h<3;h++) finish_pair(c,h);
        if (!collect(c)) return false;
    }
    finish_pair(c,3);
    return true;
}

static bool group_trial(unsigned sweep,unsigned group,unsigned mode,unsigned prefix,unsigned arm,unsigned bridge_arm) {
    unsigned live=prefix?prefix:128;
    unsigned compact=(arm&1)?live:0;
    if (!live || live>128 || arm>3 || group>=4) return false;
    const Pair *p=&panel[4*group];
    memset(work,0xa5,sizeof(work));
    for (unsigned h=0;h<4;h++) {
        memcpy(work[h].q,p[h].q,sizeof(work[h].q));
        memcpy(work[h].qs,p[h].qs,sizeof(work[h].qs));
        for (unsigned t=0;t<128;t++) {
            if (t>=live) {
                /* Poison unused storage. V may contribute only through zero coefficients. */
                histories[h].scales[t][0]=histories[h].scales[t][1]=0x7c00;
                for (unsigned d=0;d<64;d++) {
                    histories[h].k[t/8][d][t&7]=(arm&1)?-128:127;
                    histories[h].v[1024*(d/8)+8*t+(d&7)]=(arm&1)?127:-128;
                }
                continue;
            }
            histories[h].scales[t][0]=p[h].ks[t];
            histories[h].scales[t][1]=p[h].vs[t];
            for (unsigned d=0;d<64;d++) {
                histories[h].k[t/8][d][t&7]=p[h].k[t][d];
                histories[h].v[1024*(d/8)+8*t+(d&7)]=p[h].v[t][d];
            }
        }
    }
    data_cache_hit_writeback_invalidate(histories,sizeof(histories));
    data_cache_hit_writeback_invalidate(work,sizeof(work));
    unsigned off=4*group*sizeof(Pair);
    const uint8_t *src=(const uint8_t *)panel+off;
    for (unsigned i=0;i<sizeof(stream);i++) stream[i]=(uint8_t)~src[i];
    data_cache_hit_writeback_invalidate(stream,sizeof(stream));
    bool pi=mode>=3;
    Clock c={.live=live,.compact=compact,.bridge=bridge_arm&3};
    dma_wait();
    uint32_t inbound=DMA_STATE, prior=t64_pi_read(), phase=t64_pi_set(T64_PI_WINDOW);
    if ((inbound&7) || phase!=T64_PI_WINDOW) {
        t64_pi_set(prior);
        return false;
    }
    uint32_t begin=TICKS_READ();
    c.last=begin;
    if (pi) dma_read_raw_async(stream,cart+off,sizeof(stream));
    mark(&c,P_ISSUE);
    bool ok=chain(&c,mode%3);
    dma_wait();
    mark(&c,P_DRAIN);
    uint32_t status=DMA_STATE;
    uint32_t restored=t64_pi_set(prior);
    if (!ok) return false;
    if (pi) data_cache_hit_invalidate(stream,sizeof(stream));
    unsigned errors=0;
    uint32_t witness=2166136261u;
    for (unsigned h=0;h<4;h++) {
        Work *w=&work[h];
        if (prefix) {
            for (unsigned q=0;q<2;q++) {
                for (unsigned i=0;i<live;i++)
                    errors+=unpack(w->dots[q][i/8],i&7)!=p[h].qk[q][i];
                if (compact)
                    for (unsigned i=(live+7)/8;i<16;i++)
                        for (unsigned half=0;half<2;half++)
                            for (unsigned j=0;j<8;j++) errors+=w->dots[q][i][half][j]!=0xa5a5;
                for (unsigned i=live;i<128;i++) errors+=w->a[q][i]!=0;
                for (unsigned i=0;i<64;i++) {
                    int32_t acc=0;
                    for (unsigned t=0;t<live;t++)
                        acc+=(int32_t)w->a[q][t]*p[h].v[t][i];
                    errors+=unpack(w->sums[q][i/8],i&7)!=acc;
                }
            }
            witness=extend(witness,w->a,sizeof(w->a));
            witness=extend(witness,w->ws,sizeof(w->ws));
            witness=extend(witness,w->out,sizeof(w->out));
            continue;
        }
        for (unsigned q=0;q<2;q++) {
            for (unsigned i=0;i<128;i++)
                errors+=unpack(w->dots[q][i/8],i&7)!=p[h].qk[q][i];
            for (unsigned i=0;i<64;i++)
                errors+=unpack(w->sums[q][i/8],i&7)!=p[h].av[q][i];
        }
        errors+=memcmp(w->a,p[h].a,sizeof(w->a))!=0;
        errors+=memcmp(w->ws,p[h].ws,sizeof(w->ws))!=0;
        errors+=memcmp(w->out,p[h].out,sizeof(w->out))!=0;
    }
    unsigned bad=pi && memcmp(stream,src,sizeof(stream));
    if (prefix) {
        debugf("GQAX,LIVE,%u,%u,%u,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%08lx,%08lx,%08lx,%lx,%u,%u,%08lx\n",
            live,group,arm,c.calls,(unsigned long)c.ticks[P_ISSUE],(unsigned long)c.ticks[P_SEND],
            (unsigned long)c.ticks[P_WAIT],(unsigned long)c.ticks[P_SOFT],(unsigned long)c.ticks[P_OUT],
            (unsigned long)c.ticks[P_DRAIN],(unsigned long)(c.last-begin),(unsigned long)prior,
            (unsigned long)phase,(unsigned long)restored,(unsigned long)status,errors,bad,(unsigned long)witness);
    } else if (bridge_arm) {
        debugf("GQAX,BRIDGE,%u,%u,%u,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%08lx,%08lx,%08lx,%lx,%u,%u,%08lx\n",
            sweep,group,bridge_arm&7,c.calls,(unsigned long)c.ticks[P_ISSUE],(unsigned long)c.ticks[P_SEND],
            (unsigned long)c.ticks[P_WAIT],(unsigned long)c.ticks[P_SOFT],(unsigned long)c.ticks[P_OUT],
            (unsigned long)c.ticks[P_DRAIN],(unsigned long)(c.last-begin),(unsigned long)prior,
            (unsigned long)phase,(unsigned long)restored,(unsigned long)status,errors,bad,
            (unsigned long)hash32(work[3].out,sizeof(work[3].out)));
    } else debugf("GQAX,CHAIN,%u,%u,%u,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%08lx,%08lx,%08lx,%lx,%u,%u,%08lx\n",
        sweep,group,mode,c.calls,(unsigned long)c.ticks[P_ISSUE],(unsigned long)c.ticks[P_SEND],
        (unsigned long)c.ticks[P_WAIT],(unsigned long)c.ticks[P_SOFT],(unsigned long)c.ticks[P_OUT],
        (unsigned long)c.ticks[P_DRAIN],(unsigned long)(c.last-begin),(unsigned long)prior,
        (unsigned long)phase,(unsigned long)restored,(unsigned long)status,errors,bad,
        (unsigned long)hash32(work[3].out,sizeof(work[3].out)));
    return !errors && !bad && !(status&7) && prior==restored;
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
    for (unsigned r=0;ok && r<WRITE_TRIALS;r++)
        for (unsigned j=0;ok && j<WRITE_CASES;j++) {
            ok=append_trial(r,(j+2*r)%WRITE_CASES);
            sc64aux_poll();
        }
    for (unsigned t=0;ok && t<6;t++)
        for (unsigned j=0;ok && j<4;j++)
            for (unsigned i=0;ok && i<6;i++) {
                ok=group_trial(t,(j+t)%4,(i+t+3*j)%6,0,0,0);
                sc64aux_poll();
            }
    for (unsigned i=0;ok && i<128;i++)
        for (unsigned j=0;ok && j<4;j++) {
            unsigned live=(i*53)%128+1;
            unsigned arm=(j+i/4)%4;
            ok=group_trial(0,(live-1)%4,(arm&2)?5:2,live,arm,3);
            sc64aux_poll();
        }
    for (unsigned t=0;ok && t<8;t++)
        for (unsigned j=0;ok && j<4;j++)
            for (unsigned i=0;ok && i<8;i++) {
                unsigned group=(j+t)%4;
                unsigned a=(i+t+3*group)%8;
                ok=group_trial(t,group,(a&4)?5:2,0,0,a|8);
                sc64aux_poll();
            }
    debugf("GQAX,DONE,1,%u,%u,%lu,%08lx\n",ok,n,(unsigned long)DONE,(unsigned long)*SP_STATUS);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
