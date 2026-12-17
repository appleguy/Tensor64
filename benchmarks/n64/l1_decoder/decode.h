/* R1 V3 synchronous reference. One sequence per arena. Native float is IEEE
 * binary32, round-to-nearest even, no reassociation, no contraction. The same
 * byte-addressed descriptors and resident views serve CPU and RSP consumers.
 * Include after providing platform memory, DMA and fault functions. */
#ifndef L1_PIPELINE
#define L1_PIPELINE 0
#endif
#ifndef L1_REUSE
#define L1_REUSE 0
#endif
#ifndef T64_L1_DECODE_H
#define T64_L1_DECODE_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#if L1_GQA_RSP && defined(L1_RSP_ONLY)
#include "../l1_gqa_probe/l1_bridge.h"
#else
#include "../heldout_x5_v6/x5v6_expf.h"
#endif
typedef struct {
    uint32_t cart, ram;
    uint16_t rows, cols, planes;
} l1_tensor;
#include "model.h"

#define REQUIRE(c) do {if (!(c)) l1_fail(__LINE__);} while (0)
#if L1_SPLIT_TIME
/* Guest Count ticks. STRIPES encloses SP and PREPARE. All other windows
 * are disjoint. No profiling counters or register reads in normal builds. */
enum {NORM,RESIDUAL,ROUTER,ACTIVATE,QUANTIZE,STRIPES,PREPARE,ROPE,KV_APPEND,STORY,NBUCKET};
static uint32_t l1_prof[NBUCKET];
#define L1_BEGIN(k) uint32_t start_##k=TICKS_READ()
#define L1_END(k) (l1_prof[k]+=TICKS_READ()-start_##k)
#else
#define L1_BEGIN(k) ((void)0)
#define L1_END(k) ((void)0)
#endif
#ifndef L1_OBSERVE
#define L1_OBSERVE(id, plane, x, cols, y, rows) ((void)0)
#endif
#ifndef L1_MARK
#define L1_MARK(op, site) ((void)0)
#endif

typedef struct {
    int8_t k[128][64], v[128][64];
    uint16_t scale[128][2];
} l1_history;

typedef struct {
    /* Previous three input rows and the current one. */
    float raw[4][256];
    uint16_t ids[128];
    uint8_t routed[15][2];
    uint16_t pos;
    uint32_t pi_bytes, commands, projections, patches, queries, kv_writes;
    uint32_t mac, rows_read;
    _Alignas(16) int16_t a[1152], qcode[64], weights[128];
    float x[512], z[512], y[512], g[1152], u[1152], first[512], second[512];
    float q[512], k[256], v[256], att[512];
    float feature[256], h[512], key[512], value[512];
    float e[2][512], ad[64], change[512], logits[2048], route[29];
    float score[128], values[128], aux[128];
} l1_work;
_Static_assert(sizeof(l1_history)*18*4==L1_KV_BYTES,"KV reservation");
_Static_assert(sizeof(l1_work)<=L1_SCRATCH_BYTES,"scratch reservation");
_Static_assert(L1_BANK0_BYTES==96*1032 && L1_BANK0_BYTES==L1_BANK1_BYTES,"PI banks");
_Static_assert(sizeof(float)==4 && ((-1)>>1)==-1,"requires binary32 and signed shifts");

static inline uint16_t l1_be16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0]<<8 | p[1]);
}
static inline float l1_bits(uint32_t bits) {
    float f;
    memcpy(&f,&bits,sizeof(f));
    return f;
}
static inline float l1_be32f(const uint8_t *p) {
    return l1_bits(((uint32_t)l1_be16(p)<<16) | l1_be16(p+2));
}
static inline float l1_half(uint16_t v) {
    unsigned mag=v&32767u;
    if (mag<1024u) return (v&32768u ? -(float)mag : (float)mag)*0x1p-24f;
    REQUIRE(mag<31744u);
    return l1_bits(((uint32_t)(v&32768u)<<16) | ((mag<<13)+0x38000000u));
}
/* Positive finite KV only. Clamp the half-rounded scale to min normal. */
static inline uint16_t l1_kv_scale(float peak) {
    if (peak==0) return 0x3c00;
    float scale=peak/127.0f;
    if (scale<=0x1p-14f) return 0x0400;
    uint32_t u;
    memcpy(&u,&scale,4);
    u=(u+4095u+((u>>13)&1u)-0x38000000u)>>13;
    REQUIRE(u<0x7c00);
    return (uint16_t)u;
}

static inline float l1_peak(const float *x, unsigned n) {
    float a=0;
    for (unsigned i=0;i<n;i++) {
        float b=x5v6_absf(x[i]);
        if (b>a) a=b;
    }
    return a;
}
static inline int l1_round(float v,int limit) {
    int i=x5v6_roundf(v);
    return i>limit ? limit : i< -limit ? -limit : i;
}
static inline float l1_sigmoid(float v) {
    return 1.0f/(1.0f+x5v6_expf(-v));
}
static inline void l1_norm(const float *x, float *out, const uint8_t *gain) {
    L1_BEGIN(NORM);
    float s=0;
    for (unsigned i=0;i<512;i++) s+=x[i]*x[i];
    float inv=1.0f/sqrtf(s*(1.0f/512.0f)+1.0e-5f);
    for (unsigned i=0;i<512;i++) {
        float t=x[i]*inv;
        out[i]=gain ? t*l1_be32f(gain+4*i) : t;
    }
    L1_END(NORM);
}
static inline void l1_residual(float *x,const float *d) {
    L1_BEGIN(RESIDUAL);
    for (unsigned i=0;i<512;i++) x[i]+=d[i];
    L1_END(RESIDUAL);
}
static inline uint32_t l1_bus(unsigned src, unsigned n) {
    REQUIRE(src<L1_CART_BYTES && n>0 && n<=L1_CART_BYTES-src && !((src|n)&7));
    if (src<L1_PIVOT) {
        REQUIRE(src+n<=L1_PIVOT);
        return L1_BASE0+src;
    }
    return L1_BASE1+(src-L1_PIVOT);
}
static inline const uint8_t *l1_at(unsigned id) {
    REQUIRE(tensors[id].ram!=0);
    return l1_ram(tensors[id].ram);
}
static inline const uint8_t *l1_gain(unsigned id, unsigned row) {
    return l1_at(id)+2048*row;
}
static void l1_boot_cold(void) {
    for (unsigned i=0;i<33;i++)
        l1_dma(l1_bus(cold[i][0],cold[i][2]),cold[i][1],cold[i][2]);
}

/* W4 has offset-binary nibbles. A quad of columns uses two 8-byte
 * lane vectors. Four BE multipliers per stripe already include 2^exp. */
static inline int l1_code(const uint8_t *tile,unsigned r,unsigned c) {
    unsigned v=tile[256*(r>>3)+(c>>1)*8+(r&7)];
    return (int)((v>>((c&1)*4))&15)-8;
}
static inline int l1_scale(const uint8_t *tile,unsigned r) {
    return l1_be16(tile+1024+2*(r>>3));
}
static void l1_embed(unsigned id,float *out) {
    const uint8_t *stripe=l1_at(M_EMBEDDING)+(id>>5)*8256;
    unsigned r=id&31;
    for (unsigned g=0;g<8;g++) {
        const uint8_t *p=stripe+g*1032;
        float s=(float)l1_scale(p,r)*0x1p-15f;
        for (unsigned c=0;c<64;c++) out[64*g+c]=(float)l1_code(p,r,c)*s;
    }
}
static inline int32_t l1_fix(int32_t y,const int16_t *a,unsigned row) {
    const int8_t *p=(const int8_t *)l1_ram(L1_CORRECTION+2*row);
    int d=(a[L1_A]*p[0]+a[L1_B]*p[1]+(1<<(L1_SHIFT-1)))>>L1_SHIFT;
    int64_t result=(int64_t)y+d;
    REQUIRE(result>=INT32_MIN && result<=INT32_MAX);
    return (int32_t)result;
}
#ifdef L1_RSP_ONLY
#include "rsp_backend.h"
#else
static void l1_stripes(const uint8_t *p,unsigned groups,unsigned count,
                       unsigned start,const int16_t *act,float factor,float *out,int patch,int prepared) {
    (void)prepared;
    for (unsigned s=0;s<count;s++,p+=1032*groups) {
        int32_t y[32]={0};
        for (unsigned g=0;g<groups;g++) {
            const uint8_t *tile=p+1032*g;
            const int16_t *a=act+64*g;
            for (unsigned lane=0;lane<32;lane+=8) {
                int32_t dot[8]={0};
                for (unsigned c=0;c<64;c+=2) {
                    const uint8_t *z=tile+32*lane+4*c;
                    for (unsigned k=0;k<8;k++)
                        dot[k]+=((z[k]&15)-8)*a[c]+((z[k]>>4)-8)*a[c+1];
                }
                int scale=l1_scale(tile,lane);
                for (unsigned k=0;k<8;k++) {
                    int64_t v=y[lane+k]+(((int64_t)dot[k]*scale)>>9);
                    REQUIRE(v>=INT32_MIN && v<=INT32_MAX);
                    y[lane+k]=(int32_t)v;
                }
            }
        }
        for (unsigned j=0;j<32;j++) {
            unsigned i=(start+s)*32+j;
            int v=patch?l1_fix(y[j],act,i):y[j];
            out[i]=(float)v*factor;
        }
    }
}
#endif

/* One geometry for both producer and independent consumer indexing.
 * The shared stripe unit is 32 output rows (1032 bytes per W4 group).
 * The second down still uses three calls, keeping traffic identical. */
#ifndef L1_BALANCE
#define L1_BALANCE 0
#endif
static inline unsigned l1_slice(unsigned groups,unsigned planes,unsigned total,unsigned s,int split) {
    unsigned cap=96/groups;
#if L1_BALANCE
    if (planes==29) {
        REQUIRE(groups==8 && total==16);
        if (split && s==8) return 5;
        return total-s<8?total-s:8;
    }
#else
    (void)planes;
#endif
    if (split && s==12) return 3;
    return total-s<cap?total-s:cap;
}
#if L1_PIPELINE
#include "stream.h"
#endif

/* A PI command never straddles the SC64 USB hole. The producer uses the same stride. */
/* A positive prior scale is a one-use promise from the immediately preceding
 * projection. Its input and width must be identical, and both the int16
 * activation and the RDRAM operand must still be intact. No cache by pointer
 * across calls. group-18 uses three different operand images per stripe. */
static float l1_project_next(l1_work *w,unsigned id,unsigned plane,const float *x,
                             float *out,int split,float prior) {
    const l1_tensor *m=tensors+id;
    unsigned groups=m->cols>>6, total=m->rows>>5;
    REQUIRE(plane<m->planes && groups && groups<=18 && total && total<=64);
    float scale=prior;
    int reuse=L1_REUSE && prior>0.0f;
    if (!reuse) {
        L1_BEGIN(QUANTIZE);
        float peak=l1_peak(x,m->cols);
        scale=(peak>1e-8f?peak:1e-8f)/8191.0f;
        float inv=1.0f/scale;
        for (unsigned i=0;i<m->cols;i++) w->a[i]=(int16_t)l1_round(x[i]*inv,8191);
        L1_END(QUANTIZE);
    }
    int patch=id==M_CORE_2_DOWN && plane==13;
    unsigned src=m->cart+plane*total*groups*1032;
    w->mac+=m->rows*m->cols;
    w->patches+=patch;
    w->projections++;
    for (unsigned s=0;s<total;) {
        unsigned count=total-s;
        const uint8_t *block;
        if (m->ram) block=l1_at(id)+s*groups*1032;
        else {
            count=l1_slice(groups,m->planes,total,s,split);
            unsigned n=count*groups*1032;
            unsigned dst=(w->commands&1)?L1_BANK1:L1_BANK0;
#if L1_PIPELINE
            l1_consume(w,src+s*groups*1032,n);
#else
            l1_dma(l1_bus(src+s*groups*1032,n),dst,n);
#endif
            block=l1_ram(dst);
            w->pi_bytes+=n;
            w->commands++;
        }
        L1_BEGIN(STRIPES);
        l1_stripes(block,groups,count,s,w->a,scale*0x1p-6f,out,patch,
                   L1_REUSE && groups<=8 && (reuse || s!=0));
        L1_END(STRIPES);
#if defined(L1_TRACE_PI)
        if (!m->ram) {
            l1_probe_slice(w->commands-1,src+s*groups*1032,block,groups,count,s,
                           w->a,scale*0x1p-6f,out,patch,x,m->cols);
        }
#endif
        s+=count;
    }
    L1_OBSERVE(id,plane,x,m->cols,out,m->rows);
    return scale;
}
static inline float l1_share_scale(unsigned prev,unsigned next,float scale) {
    return L1_REUSE && tensors[prev].cols<=512 && tensors[prev].cols==tensors[next].cols
        ? scale : 0.0f;
}
static inline void l1_project(l1_work *w,unsigned id,unsigned plane,const float *x,float *out,int split) {
    (void)l1_project_next(w,id,plane,x,out,split,0.0f);
}
static inline void l1_linear(l1_work *w,unsigned id,const float *x,float *out) {
    l1_project(w,id,0,x,out,0);
}
static void l1_feed(l1_work *w,unsigned block,unsigned plane,const float *g,const float *u,
                    float *out,int split) {
    const uint8_t *ids=feed_id[block];
    float scale=l1_project_next(w,ids[0],plane,g,w->g,0,0.0f);
    l1_project_next(w,ids[1],plane,u,w->u,0,
                    g==u ? l1_share_scale(ids[0],ids[1],scale) : 0.0f);
    L1_BEGIN(ACTIVATE);
    for (unsigned i=0;i<tensors[ids[0]].rows;i++)
        w->g[i]=(w->g[i]/(1.0f+x5v6_expf(-w->g[i])))*w->u[i];
    L1_END(ACTIVATE);
    l1_project(w,ids[2],plane,w->g,out,split);
}

static void l1_rope(float *x,unsigned heads,unsigned t) {
    L1_BEGIN(ROPE);
    const float *ca=rope_cosine+t*32,*sa=rope_sine+t*32;
    for (unsigned h=0;h<heads;h++,x+=64)
        for (unsigned i=0;i<32;i++) {
            float a=x[i],b=x[i+32];
            x[i]=a*ca[i]-b*sa[i];
            x[i+32]=b*ca[i]+a*sa[i];
        }
    L1_END(ROPE);
}
static void l1_encode_kv(const float *x,int8_t *out,uint16_t *scale) {
    *scale=l1_kv_scale(l1_peak(x,64));
    float inv=1.0f/l1_half(*scale);
    for (unsigned i=0;i<64;i++) out[i]=(int8_t)l1_round(x[i]*inv,127);
}
#if L1_GQA_RSP && defined(L1_RSP_ONLY)
#include "attention.h"
#else
static void l1_head_read(l1_work *w,const float *q,const l1_history *hist,float *out) {
    unsigned n=w->pos+1;
    float peak=l1_peak(q,64);
    float qs=(peak>1e-8f?peak:1e-8f)/8191.0f;
    /* Quantized Q uses division. Multiplication by a rounded reciprocal
     * belongs only to the linear and KV paths. */
    for (unsigned i=0;i<64;i++) w->qcode[i]=(int16_t)l1_round(q[i]/qs,8191);
    float mx=0;
    for (unsigned t=0;t<n;t++) {
        int dot=0;
        for (unsigned i=0;i<64;i++) dot+=w->qcode[i]*hist->k[t][i];
        float v=((float)dot*qs)*l1_half(hist->scale[t][0])*0.125f;
        if (!t || v>mx) mx=v;
        w->score[t]=v;
        w->values[t]=l1_half(hist->scale[t][1]);
    }
    float ws=x5v6_softmax_codes(w->score,w->aux,n,mx,w->values,w->weights);
    int32_t v[64]={0};
    for (unsigned t=0;t<n;t++)
        for (unsigned i=0;i<64;i++) v[i]+=w->weights[t]*hist->v[t][i];
    for (unsigned i=0;i<64;i++) out[i]=(float)v[i]*ws;
}
#endif
static void l1_attention(l1_work *w,unsigned block,unsigned history,int reread) {
    const uint8_t *ids=attention_id[block];
    l1_history *bank=(l1_history *)(void *)l1_ram(L1_KV)+4*history;
    unsigned t=w->pos;
    const uint8_t *gain=reread<0 ? l1_gain(M_ATTENTION_GAIN,history) : l1_gain(M_REREAD_GAIN,(unsigned)reread);
    l1_norm(w->x,w->z,gain);
    float scale=l1_project_next(w,ids[0],0,w->z,w->q,0,0.0f);
    l1_rope(w->q,8,t);
    if (reread<0) {
        scale=l1_project_next(w,ids[1],0,w->z,w->k,0,l1_share_scale(ids[0],ids[1],scale));
        l1_project_next(w,ids[2],0,w->z,w->v,0,l1_share_scale(ids[1],ids[2],scale));
        l1_rope(w->k,4,t);
        L1_BEGIN(KV_APPEND);
        for (unsigned h=0;h<4;h++) {
#if L1_GQA_RSP && defined(L1_RSP_ONLY)
            l1_append(bank+h,t,w->k+64*h,w->v+64*h);
#else
            l1_encode_kv(w->k+64*h,bank[h].k[t],&bank[h].scale[t][0]);
            l1_encode_kv(w->v+64*h,bank[h].v[t],&bank[h].scale[t][1]);
#endif
        }
        L1_END(KV_APPEND);
        w->kv_writes++;
    }
#if L1_GQA_RSP && defined(L1_RSP_ONLY)
    l1_gqa(w,bank);
#else
    for (unsigned h=0;h<8;h++) l1_head_read(w,w->q+64*h,bank+h/2,w->att+64*h);
#endif
    w->queries++;
    l1_linear(w,ids[3],w->att,w->y);
    l1_residual(w->x,w->y);
}
static void l1_dense(l1_work *w,unsigned block,unsigned history) {
    L1_MARK(0,history);
    l1_attention(w,block,history,-1);
    l1_norm(w->x,w->z,l1_gain(M_FFN_GAIN,history));
    l1_feed(w,block,0,w->z,w->z,w->y,0);
    l1_residual(w->x,w->y);
}

#ifndef L1_NO_FIXTURE
/* Assert row identity before touching a halfword. A physical SD backend
 * can substitute a row loader. This fixture never measures SD latency. */
static const uint8_t *l1_row(unsigned pos,unsigned bank,uint32_t key) {
    unsigned r=pos*8+bank;
    REQUIRE(key==fixture_keys[r]);
    return fixture+r*64;
}
#else
/* Deploy build: no fixture rows. The zero row keeps geometry and ledgers
 * identical; real Engram rows arrive with the SD tier (step 3c). */
#include "l1_sd_engram.h"
static const uint8_t l1_deploy_row[64]={0};
/* One scratch row at a time: l1_engram consumes the returned row before the
 * next l1_row call, so nothing retains the pointer. */
static uint8_t l1_sd_row_buf[L1_SD_ENGRAM_ROW_BYTES];
static const uint8_t *l1_row(unsigned pos,unsigned bank,uint32_t key) {
    (void)pos;(void)bank;
    /* Before the SD backend is up, or on a failed row read, serve the zero row:
     * the ledger stays identical and a deploy read never calls l1_fail. */
    if (l1_sd_engram_is_booted() && l1_sd_engram_row(key,l1_sd_row_buf))
        return l1_sd_row_buf;
    return l1_deploy_row;
}
#endif
static void l1_engram(l1_work *w) {
    unsigned pos=w->pos,off=0;
    float *raw=w->raw[pos&3];
    for (unsigned b=0;b<8;b++) {
        unsigned n=hash_orders[b];
        unsigned base=32*b;
        if (pos+1<n) {
            memset(raw+base,0,32*sizeof(float));
            memset(w->feature+base,0,32*sizeof(float));
        } else {
            uint32_t key;
            if (!b) key=w->ids[pos-1]*2048u+w->ids[pos];
            else {
                uint32_t h=hash_salts[b-1];
                for (unsigned i=pos+1-n;i<=pos;i++) h=(h^w->ids[i])*16777619u;
                key=off+(h&(hash_sizes[b]-1));
            }
            REQUIRE(key>=off && key<off+hash_sizes[b]);
            const uint8_t *p=l1_row(pos,b,key);
            w->rows_read++;
            for (unsigned i=0;i<32;i++) {
                raw[base+i]=l1_half(l1_be16(p+2*i));
                w->feature[base+i]=raw[base+i];
            }
        }
        off+=hash_sizes[b];
    }
    for (unsigned d=0;d<4 && d<=pos;d++) {
        const uint8_t *f=l1_at(M_ENGRAM_FILTER)+d*1024;
        const float *old=w->raw[(pos-d)&3];
        for (unsigned i=0;i<256;i++) w->feature[i]+=old[i]*l1_be32f(f+4*i);
    }
    l1_linear(w,M_ENGRAM_KEY,w->feature,w->key);
    l1_linear(w,M_ENGRAM_VALUE,w->feature,w->value);
    l1_norm(w->x,w->h,NULL);
    l1_norm(w->key,w->key,NULL);
    float sum=0;
    for (unsigned i=0;i<512;i++) sum+=w->h[i]*w->key[i];
    float gate=l1_sigmoid(sum/0x1.6a09e6p+4f);
    for (unsigned i=0;i<512;i++) w->x[i]+=gate*w->value[i];
}

#ifndef L1_ROUTER_LUT
#define L1_ROUTER_LUT 0
#endif
#if L1_ROUTER_LUT
#include "router_lut.h"
#endif

static void l1_router(l1_work *w,unsigned site,unsigned id,float *mix) {
    const uint8_t *p=l1_at(id);
    const uint8_t *offset=l1_at(M_ROUTE_OFFSET)+site*29*4;
    uint8_t *sel=w->routed[site];
    float best=-INFINITY,second=-INFINITY;
    sel[0]=sel[1]=255;
#if L1_ROUTER_LUT
    l1_route_dots(w->route,w->z,p);
#else
    for (unsigned i=0;i<29;i++) {
        float scale=l1_half(l1_be16(p+29*512+2*i)),s=0;
        const int8_t *row=(const int8_t *)(p+512*i);
        for (unsigned c=0;c<512;c++) s+=w->z[c]*((float)row[c]*scale);
        w->route[i]=s;
    }
#endif
    L1_OBSERVE(id,0,w->z,512,w->route,29);
    w->mac+=512*29;
    w->projections++;
    for (unsigned i=0;i<29;i++) {
        float a=w->route[i]=l1_sigmoid(w->route[i]);
        float rank=a+l1_be32f(offset+4*i);
        if (rank>best) {
            second=best; sel[1]=sel[0]; best=rank; sel[0]=i;
        } else if (rank>second) {
            second=rank; sel[1]=i;
        }
    }
    REQUIRE(sel[0]<29 && sel[1]<29 && sel[0]!=sel[1]);
    float a=w->route[sel[0]],b=w->route[sel[1]],d=a+b;
    if (d<1e-9f) d=1e-9f;
    mix[0]=a/d;
    mix[1]=b/d;
}

static void l1_core(l1_work *w,unsigned site) {
    unsigned letter=site%5,pass=site/5,history=2+site;
    const uint8_t *ids=core_id[letter];
    L1_MARK(1,site);
    l1_attention(w,3+letter,history,-1);
    if (letter==4) l1_attention(w,3+letter,history,(int)pass);
    l1_norm(w->x,w->z,l1_gain(M_FFN_GAIN,history));
    float mix[2];
    L1_BEGIN(ROUTER);
    l1_router(w,site,ids[0],mix);
    L1_END(ROUTER);
#if L1_PIPELINE
    l1_routed_plan(w,site);
#endif
    l1_feed(w,3,0,w->z,w->z,w->first,0);
    l1_residual(w->first,w->z);
    l1_norm(w->first,w->first,NULL);
    l1_feed(w,3,0,w->first,w->first,w->second,0);
    l1_residual(w->second,w->first);
    l1_norm(w->second,w->second,NULL);
    for (unsigned j=0;j<2;j++)
        l1_feed(w,4+letter,w->routed[site][j],w->first,w->second,w->e[j],j);
    for (unsigned i=0;i<512;i++)
        w->change[i]=w->e[0][i]*mix[0]+w->e[1][i]*mix[1];
    if (pass) {
        l1_linear(w,ids[2*pass-1],w->z,w->ad);
        l1_linear(w,ids[2*pass],w->ad,w->y);
        l1_residual(w->change,w->y);
    }
    l1_residual(w->x,w->change);
}
static l1_work *l1_reset(void) {
    l1_work *w=(l1_work *)(void *)l1_ram(L1_SCRATCH);
    /* KV is overwritten at the current position before use. Do not
     * read stale rows even for odd-length prefixes or after a reset. */
    w->pos=0;
    return w;
}
static void l1_decode(l1_work *w,unsigned token) {
    REQUIRE(token<2048 && w->pos<128);
    w->queries=w->kv_writes=w->mac=w->patches=w->commands=w->pi_bytes=w->rows_read=w->projections=0;
    w->ids[w->pos]=(uint16_t)token;
#if L1_PIPELINE
    l1_fixed_plan(w,1);
#endif
    l1_embed(token,w->x);
    l1_dense(w,0,0);
    l1_engram(w);
    l1_dense(w,1,1);
    for (unsigned i=0;i<15;i++) l1_core(w,i);
#if L1_PIPELINE
    l1_fixed_plan(w,2);
#endif
    l1_dense(w,2,17);
#if L1_PIPELINE
    REQUIRE(queue_state.next==queue_state.count);
#endif
    L1_MARK(2,0);
    l1_norm(w->x,w->z,l1_gain(M_FINAL_GAIN,0));
    l1_linear(w,M_EMBEDDING,w->z,w->logits);
    REQUIRE(w->queries==21 && w->kv_writes==18 && w->projections==305 && w->mac==52717056);
    REQUIRE(w->commands==219 && w->pi_bytes==13737984);
    w->pos++;
}
#endif
