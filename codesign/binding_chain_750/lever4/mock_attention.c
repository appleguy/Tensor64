/* Host RSP-queue simulator: functional exactness across attention schedules.
 * Not a physical timing or N64 floating-point conformance test. */
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include <limits.h>
#define E_NH 8
#define E_HD 64
#define E_CTX 256
#define E_LAYERS 1
#define kv_overlay 1
#define e_expf expf

typedef struct {
    unsigned pos;
    int16_t qcodes[E_NH*E_HD], wcodes[E_NH*E_CTX] __attribute__((aligned(64)));
    float qscale[E_NH],wscale[E_NH],ks[E_LAYERS][2][E_CTX],vs[E_LAYERS][2][E_CTX];
    int8_t kc[E_LAYERS][2][E_CTX*E_HD],vc[E_LAYERS][2][E_CTX*E_HD];
    int32_t kdots[E_NH*E_CTX], vdots[E_NH*E_HD];
} e_state;
static e_state st;
static uint16_t raw[E_NH*E_CTX*2] __attribute__((aligned(64)));
static uint16_t g3_val_second[E_NH*E_HD*2] __attribute__((aligned(64)));
typedef unsigned rspq_syncpoint_t;
typedef struct {unsigned op, count; const void *bank,*act; void *dst;} job;
static job queue[256];
static unsigned queued, completed, key_jobs, val_jobs;
static uint8_t flushed[E_NH];
static void fail(const char *where) {fprintf(stderr,"FAIL: %s\n",where);exit(2);}
static uintptr_t w7_phys24(const void *p) {return (uintptr_t)p;}
static void rspq_write(unsigned overlay, unsigned op, uintptr_t bank,uintptr_t act,uintptr_t dst,unsigned count) {
    if(overlay!=kv_overlay||queued>=256||count!=128||op>1)fail("invalid RSP command");
    queue[queued++]=(job){op,count,(void*)bank,(void*)act,(void*)dst};
    if(op)val_jobs++;else key_jobs++;
}
static void rspq_flush(void) {}
static rspq_syncpoint_t w7_sp_new(void) {return queued;}
static void pack_dots(uint16_t *p,int i,int32_t value) {
    uint32_t x=(uint32_t)value;
    p[i*2]=(uint16_t)(x>>16);p[i*2+1]=(uint16_t)x;
}
static void unpack_dots(const uint16_t *src,unsigned n,int32_t *dst) {
    for(unsigned i=0;i<n;i++)dst[i]=(int32_t)(((uint32_t)src[2*i]<<16)|src[2*i+1]);
}
static void run_job(job j) {
    if(j.op==0) {
        const int8_t *bank=j.bank;
        const int16_t *q=j.act;
        uint16_t *dst=j.dst;
        for(unsigned t=0;t<128;t++){
            int32_t dot=0;
            for(unsigned d=0;d<E_HD;d++)dot+=(int32_t)bank[(t/8)*E_HD*8+d*8+(t%8)]*q[d];
            pack_dots(dst,t,dot);
        }
    } else {
        const int8_t *bank=j.bank;
        const int16_t *w=j.act;
        uint16_t *dst=j.dst;
        ptrdiff_t offset=w-st.wcodes;
        if(offset<0 || offset>=E_NH*E_CTX || !flushed[offset/E_CTX])fail("value read before writeback");
        for(unsigned d=0;d<E_HD;d++){
            int32_t dot=0;
            for(unsigned t=0;t<128;t++)dot+=(int32_t)bank[t*E_HD+d]*w[t];
            pack_dots(dst,d,dot);
        }
    }
}
static bool mock_wait(rspq_syncpoint_t sp,uint64_t *unused) {
    (void)unused;
    if(sp>queued || sp<completed)fail("invalid RSP fence");
    while(completed<sp)run_job(queue[completed++]);
    return true;
}
#define G3_ATTN_SP_WAIT mock_wait
static void kernel_cache_inv(void *p,size_t n) {
    uintptr_t x=(uintptr_t)p;
    if((x&63)||n%64)fail("unaligned cache invalidate");
#ifdef PRECISE
    if(x>=(uintptr_t)raw && x<(uintptr_t)(raw+E_NH*E_CTX*2) && n!=E_CTX*4u)
        fail("head cache ownership violation");
#endif
}
static void kernel_cache_wb(void *p,size_t n) {
    int16_t *w=p;
    ptrdiff_t offset=w-st.wcodes;
    if(offset<0 || offset>=E_NH*E_CTX || offset%E_CTX || n!=E_CTX*sizeof(int16_t))
        fail("wrong wcode cache writeback");
    flushed[offset/E_CTX]=1;
}
#include "g3_attention_pipeline.h"
static uint64_t digest(uint64_t acc,const void *buf,size_t n) {
    const uint8_t *b=buf;
    for(size_t i=0;i<n;i++){acc^=b[i];acc*=UINT64_C(1099511628211);}
    return acc;
}
int main(void) {
    const unsigned samples[]={0,1,63,127,191,254,255};
    uint64_t hash=UINT64_C(14695981039346656037);
    for(unsigned sample=0;sample<sizeof samples/sizeof samples[0];sample++) {
        memset(&st,0,sizeof st);memset(raw,0,sizeof raw);
        memset(g3_val_first,0,sizeof g3_val_first);
        memset(g3_val_second,0,sizeof g3_val_second);
        memset(flushed,0,sizeof flushed);
        queued=completed=key_jobs=val_jobs=0;
        st.pos=samples[sample];
        for(unsigned h=0;h<E_NH;h++) {
            st.qscale[h]=0.00010f+(float)h*0.000007f;
            for(unsigned d=0;d<E_HD;d++)
                st.qcodes[h*E_HD+d]=(int16_t)((((h+3)*17+d*13+sample*5)%49)-24);
        }
        for(unsigned k=0;k<2;k++)for(unsigned t=0;t<E_CTX;t++) {
            st.ks[0][k][t]=0.97f+(float)((t+k+sample)%11)*0.006f;
            st.vs[0][k][t]=0.94f+(float)((t+3*k+sample)%7)*0.004f;
        }
        for(unsigned k=0;k<2;k++)for(unsigned i=0;i<E_CTX*E_HD;i++) {
            st.kc[0][k][i]=(int8_t)(((i*7+3*k+sample)%17)-8);
            st.vc[0][k][i]=(int8_t)(((i*11+5*k+sample)%17)-8);
        }
        if(!g3_attention_pipeline(NULL,&st,0))fail("pipeline failed");
        if(key_jobs!=E_NH*2||val_jobs!=E_NH*2||queued!=completed)
            fail("missing RSP jobs or final RSP fence");
        hash=digest(hash,st.kdots,sizeof st.kdots);
        hash=digest(hash,st.vdots,sizeof st.vdots);
        hash=digest(hash,st.wcodes,sizeof st.wcodes);
        hash=digest(hash,st.wscale,sizeof st.wscale);
    }
    printf("%016llx\n",(unsigned long long)hash);
    return 0;
}
