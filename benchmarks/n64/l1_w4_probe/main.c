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
#if W4_CHAIN
#include "../heldout_x5_v6/x5v6_expf.h"
#endif

#if T64_PI_PWD != 0 && T64_PI_PWD != 3
#error The L1 panel requires the E3fix PI window
#endif

DEFINE_RSP_UCODE(rsp_l1w4);

#if (T64_W4_DIAG || T64_W4_GUARD) && (!W4_STREAM || !T64_W4_SPLIT)
#error Stream diagnostic requires the split fixture
#endif

enum { N=512, STRIPES=W4_STREAM?96:W4_QKV?32:16, ROWS=STRIPES*32, CASES=8, TRIALS=T64_W4_DIAG?9:3, COUNT_HZ=46875000 };
enum { KERNEL, RESIDENT, SHORT, LONG, CPU_LAST, PI_LAST, MODES };
#define PUBLISHED (SP_DMEM[0xf10 / 4])

typedef struct {
    struct { union { int16_t pair[64]; uint32_t word[32]; }; uint16_t rem[32]; } group[8];
    struct { int16_t high, low; } bias[8];
} operand;
_Static_assert(sizeof(operand)==1568, "activation DMA length");
static uint8_t body[STRIPES*8*1032] ALIGNED;
#if !W4_STREAM
static uint8_t pending[74304] ALIGNED;
#endif
static operand act ALIGNED;
enum { VERIFY_ROWS=ROWS+(W4_REFINE?1536:0) };
static uint16_t halves[2*VERIFY_ROWS] ALIGNED;
static float out[VERIFY_ROWS] ALIGNED;
static uint32_t args[8] ALIGNED;
static uint32_t cart;

static uint32_t hash32(const void *p, unsigned n) {
    const uint8_t *s=p;
    uint32_t h=2166136261u;
    for (unsigned i=0; i<n; ++i) h=(h^s[i])*16777619u;
    return h;
}

#if W4_FP
#if (W4_QKV || W4_STREAM) && !T64_W4_CPU
#error Build the QKV comparison with T64_W4_CPU=1
#endif
#if T64_W4_CPU
#if W4_PATCH
#define W4_VERSION "11"
#elif W4_REFINE
#define W4_VERSION "10"
#elif W4_CHAIN
#define W4_VERSION "9"
#elif T64_W4_GUARD
#define W4_VERSION "8"
#elif T64_W4_DIAG
#define W4_VERSION "7"
#elif W4_STREAM && T64_W4_SPLIT
#define W4_VERSION "6"
#elif W4_STREAM
#define W4_VERSION "5"
#elif W4_QKV
#define W4_VERSION "4"
#else
#define W4_VERSION "3"
#endif
_Static_assert(sizeof(((operand *)0)->group[0])==192, "cache line layout");
#else
#define W4_VERSION "2"
#endif
static inline int round_code(float x) {
    float bits;
    int result;
    __asm__("round.w.s %0,%1":"=f"(bits):"f"(x));
    __asm__("mfc1 %0,%1":"=r"(result):"f"(bits));
    return result;
}

static inline uint32_t magnitude(float x) {
    union { float f; uint32_t u; } bits={.f=x};
    return bits.u & 0x7fffffffu;
}

#if T64_W4_CPU
/* All targets here are dedicated, cached and aligned. Each created line
 * is overwritten in full by this CPU before any read. Never apply this
 * to the RSP destination, command words, skipped residues or bias tail. */
static inline void create_four(void *p) {
    __asm__ volatile("cache 0xd,0(%0)\n\tcache 0xd,16(%0)\n\t"
                     "cache 0xd,32(%0)\n\tcache 0xd,48(%0)"
                     : : "r"(p) : "memory");
}

static inline uint64_t load_aligned(const void *p) {
    uint64_t v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p,8), sizeof(v));
    return v;
}

/* Positive finite binary32 values use 31 bits. Adding a sentinel to each
 * lane makes both subtractions independent. No borrow crosses bit 32. */
static inline uint64_t pair_max(uint64_t mx, uint64_t value) {
    const uint64_t flags=UINT64_C(0x8000000080000000);
    value &= ~flags;
    uint64_t cmp=((mx|flags)-value)&flags;
    uint64_t keep=cmp-(cmp>>31);
    return value ^ ((mx^value)&keep);
}

static uint32_t max64(const float *x) {
    uint64_t a=magnitude(1.e-8f), b=0;
    for (unsigned i=0; i<N; i+=4) {
        uint64_t x0=load_aligned(x+i), x1=load_aligned(x+i+2);
        a=pair_max(a,x0);
        b=pair_max(b,x1);
    }
    uint64_t v=pair_max(a,b);
    uint32_t hi=v>>32,lo=(uint32_t)v;
    return hi>lo?hi:lo;
}
#endif

static inline float factor_for(unsigned id) { return factor[id]; }

static inline __attribute__((always_inline)) float fold_groups(const float *x,bool fast,unsigned variant,unsigned groups) {
    // Positive FP32 bit patterns are ordered by unsigned magnitude.
    // The fixture generator accepts finite inputs only.
    uint32_t peak;
#if T64_W4_CPU
    if (variant==2) peak=max64(x);
    else
#else
    (void)variant;
#endif
    {
    uint32_t m[4]={magnitude(1.e-8f),0,0,0};
    for (unsigned i=0; i<groups*64; i+=4) {
        #pragma GCC unroll 4
        for (unsigned j=0; j<4; ++j) {
            uint32_t v=magnitude(x[i+j]);
            if (v>m[j]) m[j]=v;
        }
    }
    for (unsigned j=1; j<4; ++j) if (m[j]>m[0]) m[0]=m[j];
    peak=m[0];
    }
    union { uint32_t u; float f; } max={.u=peak};
    const float scale=max.f/8191.0f;
    const float inv=1.0f/scale;
    for (unsigned g=0; g<groups; ++g) {
        int sum=0;
#if T64_W4_CPU
        if (variant==1) {
            create_four(act.group[g].word);
            create_four(act.group[g].word+16);
            if (!fast) create_four(act.group[g].rem);
        }
#endif
        #pragma GCC unroll 4
        for (unsigned j=0; j<32; ++j) {
            int l=round_code(*x++ * inv), r=round_code(*x++ * inv);
            int q=r>>4;
            if (fast) {
                q=(r+7+(q&1))>>4;
                r=q*16;
            } else {
                act.group[g].rem[j]=(uint16_t)((r&15)<<12);
            }
            sum+=l+r;
            act.group[g].word[j]=((uint32_t)l<<16)|(uint16_t)(q-l);
        }
        act.bias[g].high=(int16_t)((-sum)>>4);
        act.bias[g].low=(int16_t)((-sum)&15);
    }
    data_cache_hit_writeback(&act,sizeof(act));
    return scale*(1.0f/64.0f);
}

static inline float fold_input(const float *x,bool fast,unsigned variant) {
    return fold_groups(x,fast,variant,8);
}

static float prepare(unsigned id, bool fast, unsigned variant) {
    if (fast) return fold_input(raw[id],true,variant);
    return fold_input(raw[id],false,variant);
}
#else
#if T64_W4_CPU
#error CPU comparison requires real FP32 inputs
#endif
#define W4_VERSION "1"
static inline float factor_for(unsigned id) { (void)id; return 1.0f/(8191.0f*64.0f); }
static float prepare(unsigned id, bool fast, unsigned variant) {
    (void)variant;
    const int16_t *x=acts[id];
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
    return factor_for(id);
}
#endif

#if W4_CHAIN
/* A live SwiGLU and mixture. The input to gate/up and the two route scores
 * are fixed, matched operands. Never read the recorded down input here. */
static float products[2][N] ALIGNED, mixed[N] ALIGNED;

static inline float run_product(unsigned e, bool fast) {
    const float *gate=out+2*e*N;
    const float *up=gate+N;
    float *x=products[e];
    for (unsigned k=0; k<N; k+=16) {
        create_four(x+k);
        #pragma GCC unroll 4
        for (unsigned j=0; j<16; ++j) {
            float g=gate[k+j];
            x[k+j]=(g/(1.f+x5v6_expf(-g)))*up[k+j];
        }
    }
    return fast?fold_input(x,true,1):fold_input(x,false,1);
}

static inline void combine(unsigned id) {
    float a=mixture[2*id], b=mixture[2*id+1];
    for (unsigned k=0; k<N; k+=16) {
        create_four(mixed+k);
        #pragma GCC unroll 4
        for (unsigned j=0; j<16; ++j)
            mixed[k+j]=out[4*N+k+j]*a+out[5*N+k+j]*b;
    }
    __asm__ volatile("" ::: "memory");
}

static bool check_mix(unsigned fast,unsigned id,unsigned kind) {
    for (unsigned e=0; e<2; ++e) {
        const float *ref=fast?fold_raw+(e*CASES+id)*N:raw[(4+e)*CASES+id];
        if (memcmp(products[e],ref,sizeof(products[e]))) return false;
    }
    const float *expected=mix_ref;
#if W4_PATCH
    if (kind) expected=patched_mix;
#else
    (void)kind;
#endif
    return !memcmp(mixed,expected+(fast*CASES+id)*N,sizeof(mixed));
}
#endif

static inline int32_t join(unsigned i) {
    unsigned start=(i&~7u)*2+(i&7u);
    return (int32_t)(((uint32_t)halves[start+8]<<16)|halves[start]);
}

#if W4_PATCH
/* C13 down uses the two *effective* activation codes from the RSP
 * operand. For an odd column the stored difference is q - left and
 * the low nibble is absent in the folded variant. Never read its stale
 * remainder. The RSP output stays intact for independent verification. */
static inline int odd_code(bool fast) {
    const unsigned j=(87-64)/2;
    int high=(int)act.group[1].pair[2*j]+act.group[1].pair[2*j+1];
    return 16*high+(fast?0:(act.group[1].rem[j]>>12));
}

static inline int32_t corrected(int32_t y,int a,int b,int p,int q) {
    const int d=(a*p+b*q+(1<<(CORR_SHIFT-1)))>>CORR_SHIFT;
    /* Both terms and their sum are range-checked by the fixture oracle. */
    return y+d;
}

static void consume_corrected(unsigned stripe,float scale,unsigned kind,bool fast) {
    unsigned first=stripe*32;
    int a=act.group[0].pair[44], b=odd_code(fast);
    data_cache_hit_invalidate(halves+first*2,128);
    create_four(out+first);
    create_four(out+first+16);
    const uint64_t mask=UINT64_C(0x0000ffff0000ffff);
    for (unsigned i=first; i<first+32; i+=4) {
        const uint16_t *p=halves+2*(i&~7u)+(i&7u);
        uint64_t lo=load_aligned(p), hi=load_aligned(p+8);
        uint64_t even=(hi&~mask)|((lo>>16)&mask);
        uint64_t odd=((hi&mask)<<16)|(lo&mask);
        int32_t y[4]={(int32_t)(even>>32),(int32_t)(odd>>32),(int32_t)even,(int32_t)odd};
        const int8_t *codes=correction+2*(i-4*N);
        if (kind==1) {
            #pragma GCC unroll 4
            for (unsigned j=0; j<4; ++j)
                out[i+j]=(float)corrected(y[j],a,b,codes[j*2],codes[j*2+1])*scale;
        } else {
            const uint64_t r=load_aligned(codes);
            #pragma GCC unroll 4
            for (unsigned j=0; j<4; ++j)
                out[i+j]=(float)corrected(y[j],a,b,(int8_t)(r>>(56-16*j)),(int8_t)(r>>(48-16*j)))*scale;
        }
    }
}
#endif

static void consume(unsigned stripe,float scale,unsigned variant) {
    unsigned first=stripe*32;
    data_cache_hit_invalidate(halves+first*2,128);
#if T64_W4_CPU
    if (variant==1) {
        create_four(out+first);
        create_four(out+first+16);
    }
    if (W4_STREAM || W4_QKV || variant==2) {
        const uint64_t mask=UINT64_C(0x0000ffff0000ffff);
        for (unsigned i=first; i<first+32; i+=4) {
            const uint16_t *p=halves+2*(i&~7u)+(i&7u);
            uint64_t lo=load_aligned(p), hi=load_aligned(p+8);
            uint64_t even=(hi&~mask)|((lo>>16)&mask);
            uint64_t odd=((hi&mask)<<16)|(lo&mask);
            out[i+0]=(float)(int32_t)(even>>32)*scale;
            out[i+1]=(float)(int32_t)(odd>>32)*scale;
            out[i+2]=(float)(int32_t)even*scale;
            out[i+3]=(float)(int32_t)odd*scale;
        }
        return;
    }
#else
    (void)variant;
#endif
    for (unsigned i=first; i<first+32; ++i)
        out[i]=(float)join(i)*scale;
}

#if W4_REFINE
/* The refiner uses the resident 512→128→512 matrices twice. Keep its
 * two passes disjoint for checking. No new overlay. Only the completed
 * first gate may precede u2, as a partial gate still owns the RSP guard.
 * The expert controls may fold odd inputs, the refiner always stays exact. */
static uint8_t wide_weights[99072] ALIGNED;
static float wide_value[2][N] ALIGNED, wide_act[128] ALIGNED;

static bool resident_op(unsigned op, unsigned dst, float gain) {
    unsigned stripes=op==2?16:4;
    args[0]=PhysicalAddr(&act);
    args[1]=PhysicalAddr(wide_weights+op*33024);
    args[2]=PhysicalAddr(halves+2*dst);
    args[3]=stripes; args[4]=0; args[5]=0; args[6]=0; args[7]=op==2?2:8;
    data_cache_hit_writeback(args,sizeof(args));
    rsp_load_data(args,sizeof(args),0xf00);
    uint32_t start=TICKS_READ();
    rsp_run_async();
    for (unsigned i=0; i<stripes; ++i) {
        while (PUBLISHED<=i) {
            if ((*SP_STATUS&SP_STATUS_HALTED) || TICKS_READ()-start>COUNT_HZ) {
                if (PUBLISHED<=i) return false;
                break;
            }
        }
        consume(dst/32+i,gain,1);
    }
    while (!(*SP_STATUS&SP_STATUS_HALTED)) if (TICKS_READ()-start>COUNT_HZ) return false;
    return PUBLISHED==stripes;
}

static bool refine(unsigned index, unsigned id) {
    unsigned base=ROWS+index*768;
    const float *src=index?wide_value[0]:wide_z+id*N;
    float gain=fold_input(src,false,1);
    if (!resident_op(0,base,gain) || !resident_op(1,base+128,gain)) return false;
    const float *gate=out+base, *up=gate+128;
    for (unsigned i=0; i<128; ++i)
        wide_act[i]=(gate[i]/(1.f+x5v6_expf(-gate[i])))*up[i];
    float step=fold_groups(wide_act,false,1,2);
    if (!resident_op(2,base+256,step)) return false;
    float sum=0.f;
    float *dest=wide_value[index];
    const float *down=out+base+256;
    for (unsigned i=0; i<N; ++i) {
        float v=src[i]+down[i];
        dest[i]=v;
        sum+=v*v;
    }
    float denom=sum*(1.f/512.f)+1.e-5f, root;
    __asm__("sqrt.s %0,%1":"=f"(root):"f"(denom));
    const float inv=1.f/root;
    for (unsigned i=0; i<N; ++i) dest[i]*=inv;
    return true;
}

static bool checked_refinements(unsigned id) {
    for (unsigned i=0; i<1536; ++i) {
        int32_t want=wide_gold[1536*id+i];
        if (join(ROWS+i)!=want) {
            debugf("ERROR,W4,refine integer,id=%u,i=%u,want=%ld,got=%ld\n",
                   id,i,(long)want,(long)join(ROWS+i));
            return false;
        }
    }
    return !memcmp(wide_value[0],raw[id],N*4) && !memcmp(wide_value[1],raw[CASES+id],N*4);
}
#endif

#if W4_STREAM
/* A real ordered pair, with all six projection inputs recorded upstream.
 * PI producer -> RDRAM ring -> RSP -> CPU. Slot i % banks is released
 * only after HALT. No pre-read from body, which is a boot-only PI oracle.
 * ready is a count, not an index. Only one PI request can be in flight.
 * All addresses and lengths are multiples of 64. No partial-line writes. */
#define W_PI (*(volatile uint32_t *)0xa4600010u)
enum { MAX_PANELS=18, STRIPE_BYTES=8*1032 };
static uint8_t ring[3*67584] __attribute__((aligned(2048)));
typedef struct { uint8_t *dst; unsigned stripe, count; } fragment;
typedef struct {
    fragment parts[MAX_PANELS];
    unsigned issued, ready, n, banks, active_issue;
    uint32_t status;
} stream_queue;

#if T64_W4_DIAG || T64_W4_GUARD
/* Preserve the failing bank before reuse. Rerun from both the same
 * destination and the immutable boot copy with the current RSP operand.
 * No failure may be recovered into a passing measurement. */
static uint16_t again[2*N] ALIGNED;
static bool replay(const void *src,const fragment *p,int32_t *value,unsigned lane,bool fast) {
    memset(again,0x5a,sizeof(again));
    data_cache_hit_writeback_invalidate(again,sizeof(again));
    args[0]=PhysicalAddr(&act);
    args[1]=PhysicalAddr(src);
    args[2]=PhysicalAddr(again);
    args[3]=p->count; args[4]=0; args[5]=fast;
#if W4_REFINE
    args[7]=8;
#endif
    data_cache_hit_writeback(args,sizeof(args));
    rsp_load_data(args,sizeof(args),0xf00);
    uint32_t t=TICKS_READ();
    rsp_run_async();
    while (!(*SP_STATUS&SP_STATUS_HALTED)) if (TICKS_READ()-t>COUNT_HZ) return false;
    if (PUBLISHED!=p->count) return false;
    data_cache_hit_invalidate(again,sizeof(again));
    unsigned k=lane-32*p->stripe;
    k=(k&~7u)*2+(k&7u);
    *value=(int32_t)(((uint32_t)again[k+8]<<16)|again[k]);
    return true;
}

static void trace(const fragment *p,const int32_t *target,unsigned trial,
                  unsigned mode,unsigned id,bool fast,unsigned fail,uint32_t prior) {
    dma_wait();
    uint32_t pi=W_PI;
    uint32_t restore=t64_pi_set(prior);
    const unsigned off=p->stripe*STRIPE_BYTES, n=p->count*STRIPE_BYTES;
    const unsigned low=32*p->stripe,high=low+32*p->count;
    unsigned wrong=0;
    for (unsigned j=low; j<high; ++j) wrong+=join(j)!=target[j];
    int32_t got=join(fail);
    data_cache_hit_invalidate(halves+2*low,(high-low)*4);
    int32_t uncached=join(fail);
    data_cache_hit_invalidate(p->dst,n);
    unsigned first=n,diff=0,last=0;
    for (unsigned j=0; j<n; ++j) {
        if (p->dst[j] != body[off+j]) {
            if (!diff) first=j;
            ++diff;
            last=j;
        }
    }
    int32_t same=0,ref=0;
    bool a=replay(p->dst,p,&same,fail,fast);
    bool b=a && replay(body+off,p,&ref,fail,fast);
    debugf("WFOUR,FAULT,trial=%u,mode=%u,id=%u,fast=%u,stripe=%u,count=%u,lane=%u,wrong=%u,want=%ld,got=%ld,reread=%ld\n",
           trial,mode,id,fast,p->stripe,p->count,fail,wrong,(long)target[fail],(long)got,(long)uncached);
    debugf("WFOUR,BYTES,offset=%u,n=%u,diff=%u,first=%u,last=%u,boot=%08lx,ring=%08lx,ref=%08lx,pi=%lx,restore=%08lx\n",
           off,n,diff,first,last,(unsigned long)hash32(body,sizeof(body)),
           (unsigned long)hash32(p->dst,n),(unsigned long)hash32(body+off,n),
           (unsigned long)pi,(unsigned long)restore);
    for (unsigned j=first,k=0; j<n && k<12; ++j) {
        if (p->dst[j]==body[off+j]) continue;
        debugf("WFOUR,BYTE,%u,%02x,%02x\n",off+j,body[off+j],p->dst[j]);
        ++k;
    }
    debugf("WFOUR,REPLAY,ok=%u,bank=%ld,reference=%ld,operand=%08lx\n",
           a && b,(long)same,(long)ref,(unsigned long)hash32(&act,sizeof(act)));
    debugf("ERROR,W4,bank quarantined\n");
}
#endif

#if T64_W4_GUARD
static inline bool protected_bytes(unsigned last) {
    const uint8_t *s=signature[last];
    uint32_t diff=0;
    for (unsigned k=0; k<4; ++k) {
        uint32_t ref=((uint32_t)s[2*k]<<16)|s[2*k+1];
        uint32_t got=(SP_DMEM[0xee0/4+k]>>7)&0x00ff00ff;
        diff |= got^ref;
    }
    return !diff;
}

/* Known-good command, then isolated data- and scale-byte substitutions
 * in a disposable RDRAM copy. No change to cart, boot oracle or timings. */
static unsigned prove_guard(void) {
    const fragment p={ring,0,1};
    unsigned passed=0;
    int32_t v=0;
    prepare(0,false,1);
    for (unsigned i=0; i<3; ++i) {
        memcpy(ring,body,STRIPE_BYTES);
        if (i) ring[i==1?17:STRIPE_BYTES-1]^=i==1?0x80:1;
        data_cache_hit_writeback(ring,STRIPE_BYTES);
        args[6]=0;
        if (!replay(ring,&p,&v,0,false)) return 0;
        if (protected_bytes(0)==(i==0) && (i || v==gold[0][0])) passed|=1u<<i;
    }
    return passed;
}
#endif

static inline void issue(stream_queue *q) {
    const fragment *p=&q->parts[q->issued++];
    dma_read_raw_async(p->dst,cart+p->stripe*STRIPE_BYTES,p->count*STRIPE_BYTES);
}

/* Called only when there is room to issue or demand for the head. */
static inline void advance(stream_queue *q,unsigned cur,bool active) {
    if (q->issued!=q->ready) {
        uint32_t s=W_PI;
        q->status |= s;
        if (s&3u) return;
        q->ready=q->issued;
    }
    if (q->issued<q->n && q->issued<cur+q->banks) {
        issue(q);
        q->active_issue+=active;
    }
}

static bool measure(unsigned fast,unsigned mode,unsigned id,unsigned trial) {
#if W4_PATCH
    const unsigned width=12,banks=2;
#elif W4_REFINE
    const unsigned width=12,banks=2;
    const unsigned order=mode%3;
    uint32_t micro[2]={0,0};
#elif T64_W4_SPLIT
    /* Paired controls on one image. A 12/3/1 stripe taper moves most
     * bytes earlier. Try the last matrix alone and then all six. */
    const unsigned width=mode<2?7:mode==5?8:12;
    const unsigned banks=mode==1?3:2;
#else
    const unsigned width=mode+7; /* stripes, 56..96 DMA tiles */
    const unsigned banks=width<9?3:2;
#endif
    const unsigned stride=(width*STRIPE_BYTES+2047u)&~2047u;
    stream_queue q={.banks=banks};
    if (stride*banks>sizeof(ring)) return false;
    for (unsigned m=0; m<6; ++m) {
        for (unsigned s=0; s<16;) {
            if (q.n>=MAX_PANELS) return false;
            unsigned n=width<16-s?width:16-s;
#if W4_REFINE || W4_PATCH
            if (s==12 && mode>=3 && m==5) n=3;
#elif T64_W4_SPLIT
            if (s==12 && (mode==4 || (mode==3 && m==5))) n=3;
            if (s==8 && mode==5) n=6;
#endif
            q.parts[q.n]=(fragment){ring+(q.n%banks)*stride,m*16+s,n};
            ++q.n;
            s+=n;
        }
    }
    memset(halves,0xa5,sizeof(halves));
    data_cache_hit_writeback_invalidate(halves,sizeof(halves));
    memset(ring,0x5a,stride*banks);
    data_cache_hit_writeback_invalidate(ring,stride*banks);
    dma_wait();
    /* Record a pre-existing boot/DFS/USB latch. Only the initial idle
     * boundary can clear it. No reset between cases or after a fault. */
    static uint32_t initial;
    static bool cold=true;
    if (cold) {
        cold=false;
        initial=W_PI;
        if (initial&3u) return false;
        if (initial&4u) {
            W_PI=3u;
            __asm__ volatile("sync" ::: "memory");
            dma_wait();
        }
    }
    if (W_PI&7u) return false;
    const uint32_t prior=t64_pi_read(), phase=t64_pi_set(T64_PI_WINDOW);
    if (phase!=T64_PI_WINDOW) { t64_pi_set(prior); return false; }
    unsigned bad=~0u;
    uint32_t fault=0;
    if (!trial && !id && !fast) {
        /* Check every actual destination and transfer boundary against
         * the already hashed boot reference once per distinct shape. */
        for (unsigned i=0; i<q.n; ++i) {
            const fragment *p=&q.parts[i];
            const unsigned len=p->count*STRIPE_BYTES, off=p->stripe*STRIPE_BYTES;
            dma_read_raw_async(p->dst,cart+off,len);
            dma_wait();
            fault=W_PI;
            if ((fault&4u) || memcmp(p->dst,body+off,len)) { bad=i; goto fail; }
            data_cache_hit_invalidate(p->dst,len);
        }
        memset(ring,0x5a,stride*banks);
        data_cache_hit_writeback_invalidate(ring,stride*banks);
    }

    float scale[6];
    uint32_t pack=0,setup=0,active=0,cpu=0,wait=0,first=0;
    const uint32_t begin=TICKS_READ();
    issue(&q);
    for (unsigned i=0; i<q.n; ++i) {
        const fragment *p=&q.parts[i];
        const unsigned m=p->stripe/16;
        advance(&q,i,false);
#if W4_REFINE
        if (i==0 && order) {
            uint32_t t=TICKS_READ();
            if (!refine(0,id)) goto fail;
            micro[0]=TICKS_READ()-t;
        }
        if ((i==0 && order==1) || (p->stripe==16 && order==2)) {
            uint32_t t=TICKS_READ();
            if (!refine(1,id)) goto fail;
            micro[1]=TICKS_READ()-t;
        }
#endif
        if (!(p->stripe%16)) {
            uint32_t t=TICKS_READ();
#if W4_CHAIN
            if (m>=4) scale[m]=run_product(m-4,fast);
#if W4_REFINE
            else if (order) scale[m]=fold_input(wide_value[m%2],fast,1);
#endif
            else
#endif
                scale[m]=prepare(m*CASES+id,fast,1);
            pack+=TICKS_READ()-t;
        }
        if (q.ready<=i) {
            uint32_t t=TICKS_READ();
            do {
                advance(&q,i,false);
                if (TICKS_READ()-begin>COUNT_HZ) goto fail;
            } while (q.ready<=i);
            wait+=TICKS_READ()-t;
        }
        const uint32_t t0=TICKS_READ();
        args[0]=PhysicalAddr(&act);
        args[1]=PhysicalAddr(p->dst);
        args[2]=PhysicalAddr(halves+p->stripe*64);
        args[3]=p->count; args[4]=0; args[5]=fast;
#if T64_W4_GUARD
        args[6]=p->stripe%16;
#endif
#if W4_REFINE
        args[7]=8;
#endif
        data_cache_hit_writeback(args,sizeof(args));
        rsp_load_data(args,sizeof(args),0xf00);
        const uint32_t run=TICKS_READ();
        setup+=run-t0;
        rsp_run_async();
        for (unsigned j=0; j<p->count; ++j) {
            while (PUBLISHED<=j) {
                if (q.issued<i+banks && q.issued<q.n) advance(&q,i,true);
                if ((*SP_STATUS&SP_STATUS_HALTED) || TICKS_READ()-begin>COUNT_HZ) {
                    if (PUBLISHED<=j) goto fail;
                    break;
                }
            }
            if (!i && !j) first=TICKS_READ()-run;
            uint32_t t=TICKS_READ();
#if W4_PATCH
            if (m==4 && mode%3) consume_corrected(p->stripe+j,scale[m],mode%3,fast);
            else
#endif
                consume(p->stripe+j,scale[m],1);
            cpu+=TICKS_READ()-t;
        }
        while (!(*SP_STATUS&SP_STATUS_HALTED)) if (TICKS_READ()-begin>COUNT_HZ) goto fail;
        active+=TICKS_READ()-run;
        if (PUBLISHED!=p->count) goto fail;
#if T64_W4_GUARD
        if (!protected_bytes(p->stripe+p->count-1)) {
            const int32_t *target=gold[fast*CASES+id];
            unsigned lane=p->stripe*32;
            for (unsigned j=lane; j<(p->stripe+p->count)*32; ++j)
                if (join(j)!=target[j]) { lane=j; break; }
            trace(p,target,trial,mode,id,fast,lane,prior);
            return false;
        }
#elif T64_W4_DIAG
        const int32_t *ref=gold[fast*CASES+id];
        for (unsigned j=p->stripe*32; j<(p->stripe+p->count)*32; ++j) {
            if (join(j)!=ref[j] || out[j]!=(float)ref[j]*factor_for(m*CASES+id)) {
                trace(p,ref,trial,mode,id,fast,j,prior);
                return false;
            }
        }
#endif
    }
#if W4_CHAIN
    const uint32_t mix_start=TICKS_READ();
    combine(id);
    const uint32_t mix_ticks=TICKS_READ()-mix_start;
#endif
    const uint32_t total=TICKS_READ()-begin;
    dma_wait();
    q.status |= W_PI;
    const uint32_t restore=t64_pi_set(prior);
    if (restore!=prior || (q.status&4u) || q.ready!=q.n || q.issued!=q.n) return false;
#if W4_CHAIN
#if W4_REFINE
    if (order && (!micro[0] || !micro[1] || !checked_refinements(id))) {
        debugf("ERROR,W4,refine mismatch,trial=%u,mode=%u,fast=%u,id=%u\n",trial,mode,fast,id);
        return false;
    }
    debugf("WFOUR,F128,%u,%u,%u,%u,%lu,%lu\n",trial,mode,fast,id,
           (unsigned long)micro[0],(unsigned long)micro[1]);
#endif
    if (!check_mix(fast,id,mode%3)) {
        debugf("ERROR,W4,chain mismatch,trial=%u,mode=%u,fast=%u,id=%u\n",trial,mode,fast,id);
        return false;
    }
#endif
    for (unsigned j=0; j<ROWS; ++j) {
        int32_t target=gold[fast*CASES+id][j];
        float ref=factor_for((j/N)*CASES+id);
#if W4_CHAIN
        if (fast && j>=4*N) ref=fold_factor[(j/N-4)*CASES+id];
#endif
        int32_t final=target;
#if W4_PATCH
        if (mode%3 && j/N==4)
            final=patched_q6[(fast*CASES+id)*N+(j%N)];
#endif
        if (scale[j/N]!=ref || join(j)!=target || out[j]!=(float)final*ref) {
            debugf("ERROR,W4,trial=%u,mode=%u,fast=%u,id=%u,lane=%u,want=%ld,got=%ld\n",
                   trial,mode,fast,id,j,(long)target,(long)join(j));
            return false;
        }
    }
#if W4_CHAIN
    debugf("WFOUR,MIX,%u,%u,%u,%u,%lu,%08lx\n",trial,mode,fast,id,
           (unsigned long)mix_ticks,(unsigned long)hash32(mixed,sizeof(mixed)));
#endif
    debugf("WFOUR,R,%u,%u,%u,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%u,%u,%08lx,%08lx,%08lx,%08lx,%u,%u,%u,%lu,%08lx,%08lx\n",
        trial,mode,fast,id,(unsigned long)pack,(unsigned long)setup,(unsigned long)first,
        (unsigned long)active,(unsigned long)cpu,(unsigned long)(total-wait),
        (unsigned long)wait,(unsigned long)total,(unsigned)sizeof(body),0u,
        (unsigned long)prior,(unsigned long)phase,(unsigned long)restore,
        (unsigned long)hash32(halves,ROWS*4),width*8,banks,q.n,
        (unsigned long)q.active_issue,(unsigned long)q.status,(unsigned long)initial);
    return true;
fail:
    dma_wait();
    t64_pi_set(prior);
    debugf("WFOUR,FAIL,%u,%u,%u,%u,%lx,%lx,%lx,%lx\n",bad,q.n,q.issued,q.ready,
           (unsigned long)fault,(unsigned long)W_PI,(unsigned long)*SP_STATUS,(unsigned long)PUBLISHED);
    return false;
}
#else
static bool measure(unsigned fast,unsigned mode,unsigned id,unsigned trial) {
    /* Latin rotation gives each (input, math, schedule) all three paths. */
    const unsigned variant=T64_W4_CPU?(trial+mode+id)%3:0;
    const bool early=W4_FP && mode>=CPU_LAST;
#if !W4_QKV
    const bool last=!W4_FP && mode==CPU_LAST;
    const bool delay=!W4_FP && mode==PI_LAST;
#endif
    const unsigned len=(mode==LONG || (early && mode==PI_LAST))?74304:mode>=SHORT?16512:0;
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
#if W4_QKV
    /* Compare the same trained Q, K and V on every path. Input, weights,
     * arithmetic and output order stay fixed. Only ownership duration
     * and number of RSP launches change. RSP output count resets on load. */
    float scale=0;
    if (mode==KERNEL) scale=prepare(id,fast,1);
    uint32_t begin=TICKS_READ(), pi=0, cpu=0, first=0, active=0, pack=0, setup=0;
    if (early) { pi=TICKS_READ(); dma_read_async(pending,cart,len); }
    for (unsigned base=0; base<STRIPES;) {
        const unsigned count=variant==2?STRIPES:(base?8:16);
        const uint32_t p0=base?TICKS_READ():begin;
        if (mode!=KERNEL && (base==0 || variant==0)) scale=prepare(id,fast,1);
        const uint32_t prepared=TICKS_READ();
        pack+=prepared-p0;
        args[0]=PhysicalAddr(&act);
        args[1]=PhysicalAddr(body+base*8*1032);
        args[2]=PhysicalAddr(halves+base*64);
        args[3]=count; args[4]=0; args[5]=fast;
        data_cache_hit_writeback(args,sizeof(args));
        rsp_load_data(args,sizeof(args),0xf00);
        setup+=TICKS_READ()-prepared;
        if (len && !early && !base) { pi=TICKS_READ(); dma_read_async(pending,cart,len); }
        const uint32_t run=TICKS_READ();
        rsp_run_async();
        for (unsigned s=0; s<count; ++s) {
            while (PUBLISHED<=s) {
                if ((*SP_STATUS&SP_STATUS_HALTED) || TICKS_READ()-run>COUNT_HZ) {
                    if (PUBLISHED<=s) goto fail;
                    break;
                }
            }
            if (!base && !s) first=TICKS_READ()-run;
            if (mode!=KERNEL) {
                uint32_t t=TICKS_READ();
                consume(base+s,scale,1);
                cpu+=TICKS_READ()-t;
            }
        }
        while (!(*SP_STATUS&SP_STATUS_HALTED)) if (TICKS_READ()-run>COUNT_HZ) goto fail;
        active+=TICKS_READ()-run;
        base+=count;
    }
#else
    float scale=0;
    if (mode==KERNEL) scale=prepare(id,fast,variant);
    uint32_t begin=TICKS_READ(), pi=0, cpu=0, seen=0;
    if (early) { pi=TICKS_READ(); dma_read_async(pending,cart,len); }
    if (mode!=KERNEL) scale=prepare(id,fast,variant);
    uint32_t prepared=TICKS_READ();
    args[0]=PhysicalAddr(&act);
    args[1]=PhysicalAddr(body);
    args[2]=PhysicalAddr(halves);
    args[3]=STRIPES; args[4]=0; args[5]=fast;
    data_cache_hit_writeback(args,sizeof(args));
    rsp_load_data(args,sizeof(args),0xf00);
    uint32_t launch=TICKS_READ();
    if (len && !early && !delay) { pi=TICKS_READ(); dma_read_async(pending,cart,len); }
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
        if (mode!=KERNEL && !last) {
            uint32_t a=TICKS_READ();
            consume(s,scale,variant);
            cpu+=TICKS_READ()-a;
        }
    }
    while (!(*SP_STATUS&SP_STATUS_HALTED)) if (TICKS_READ()-run>COUNT_HZ) goto fail;
    uint32_t stopped=TICKS_READ();
    if (last) {
        uint32_t a=TICKS_READ();
        for (unsigned s=0; s<STRIPES; ++s) consume(s,scale,variant);
        cpu=TICKS_READ()-a;
    }
    if (delay) { pi=TICKS_READ(); dma_read_async(pending,cart,len); }
    const uint32_t pack=prepared-begin, setup=launch-prepared, first=seen-run, active=stopped-run;
#endif
    uint32_t ready=TICKS_READ();
    if (len) dma_wait();
    uint32_t end=TICKS_READ();
    if (len) {
        restore=t64_pi_set(prior);
        if (prior!=restore || hash32(pending,len)!=(len==16512?SHORT_FNV:PARTIAL_FNV)) return false;
    }
    if (mode==KERNEL) data_cache_hit_invalidate(halves,sizeof(halves));
    for (unsigned j=0; j<ROWS; ++j) {
        int32_t target=gold[fast*CASES+id][j];
        if (scale!=factor_for(id) || join(j)!=target || (mode!=KERNEL && out[j]!=(float)target*factor_for(id))) {
            debugf("ERROR,W4,trial=%u,mode=%u,fast=%u,id=%u,lane=%u,want=%ld,got=%ld\n",
                trial,mode,fast,id,j,(long)target,(long)join(j));
            return false;
        }
    }
    debugf("WFOUR,R,%u,%u,%u,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%u,%lu,%08lx,%08lx,%08lx,%08lx\n",
           trial,mode,fast,id,(unsigned long)pack,(unsigned long)setup,
           (unsigned long)first,(unsigned long)active,(unsigned long)cpu,
           (unsigned long)(ready-begin),(unsigned long)(end-ready),(unsigned long)(end-begin),len,
           (unsigned long)(len?pi-begin:0),(unsigned long)prior,(unsigned long)phase,
           (unsigned long)restore,(unsigned long)hash32(halves,sizeof(halves)));
    return true;
fail:
    if (len) { dma_wait(); t64_pi_set(prior); }
    return false;
}

#endif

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
#if W4_REFINE
        uint32_t wide=dfs_rom_addr("wide.bin")&0x1fffffffu;
        ok=ok && wide>=0x10000000u && dfs_rom_size("wide.bin")==sizeof(wide_weights);
        if (ok) dma_read(wide_weights,wide,sizeof(wide_weights));
        dma_wait();
        ok=ok && hash32(wide_weights,sizeof(wide_weights))==WIDE_FNV;
#endif
        if (ok) dma_read(body,cart,sizeof(body));
        dma_wait();
        ok=t64_pi_set(boot)==boot && ok && hash32(body,sizeof(body))==PANEL_FNV;
        rsp_load(&rsp_l1w4);
    }
    debugf("WFOUR,START," W4_VERSION "," T64_PI_REQUIRED ",%s,%08lx,%u,%u,%u,%u\n",
        SOURCE_SHA,(unsigned long)PANEL_FNV,(unsigned)sizeof(body),TRIALS,CASES,ok);
#if T64_W4_GUARD
    unsigned proof=ok?prove_guard():0;
    debugf("WFOUR,GUARD,%u\n",proof);
    ok=ok && proof==7;
#if W4_CHAIN
    debugf("WFOUR,CHAIN,%s\n",CHAIN_SHA);
#if W4_PATCH
    debugf("WFOUR,CORR,%s,%s,%u\n",CORR_SHA,CORR_ORACLE_SHA,CORR_SHIFT);
#endif
#if W4_REFINE
    debugf("WFOUR,WIDE,%s,%08lx\n",WIDE_SHA,(unsigned long)WIDE_FNV);
#endif
#endif
#endif
    unsigned rows=0;
    for (unsigned t=0; ok && t<TRIALS; ++t)
        for (unsigned k=0; ok && k<MODES; ++k)
            for (unsigned j=0; ok && j<CASES; ++j)
                for (unsigned z=0; ok && z<2; ++z) {
                    ok=measure((j+t+z)&1,(k+2*t)%MODES,(j+t)%CASES,t);
                    rows+=ok;
                    sc64aux_poll();
                }
    debugf("WFOUR,DONE," W4_VERSION ",%u,%u,%lu,%08lx\n",ok,rows,(unsigned long)PUBLISHED,(unsigned long)*SP_STATUS);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
