/* SOL7-A shape v7 comparable timing ROM, not a production kernel API.
 * Independent random reference checked before and after timed calls.
 * Per-call timer includes metadata build, metadata cache writeback, output
 * invalidation and checked planar unpack; OFFLINE weight repack excluded.
 * RSP-only timer spans rspq_write..rspq_wait (including rspq_flush).
 */
#include <libdragon.h>
#include <malloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"
#include "sol7_layout.h"
#include "sol7a_full_pack.h"
DEFINE_RSP_UCODE(rsp_sol7a_full_matrix);
static uint32_t state=0x6a09e667u;
static uint32_t rng(void) {state=state*1664525u+1013904223u;return state;}
static int64_t floor512(int64_t v){return v>=0?v/512:-1-((-1-v)/512);}
static int weight(const uint8_t *src,unsigned rows,unsigned r,unsigned c){
    size_t o=((size_t)(c/64)*(rows/8)+r/8)*256
          + ((c%64)/4)*16+(r%8)*2;
    uint16_t w=((uint16_t)src[o]<<8)|src[o+1];
    return (int)((w>>(4*(c%4)))&15u)-8;
}
static int cmp32(const void *a,const void*b) {
    uint32_t x=*(const uint32_t*)a,y=*(const uint32_t*)b;
    return (x>y)-(x<y);
}
static uint32_t crc32(const void*raw,size_t n) {
    const uint8_t*p=raw;uint32_t c=~0u;
    while(n--){c^=*p++;for(int k=0;k<8;k++)c=(c>>1)^(0xedb88320u&-(c&1));}
    return ~c;
}
enum {NSHAPES=5, MAXREPS=32};
static const unsigned dims[NSHAPES][2]={
 {512,512},{128,512},{1024,512},{512,1024},{8192,128}
};
static bool run_shape(uint32_t ovl,unsigned si) {
    unsigned rows=dims[si][0],cols=dims[si][1],K=cols/64;
    size_t weight_bytes=(size_t)rows*cols/2;
    size_t meta_bytes=sol7a_full_meta_bytes(rows,cols);
    size_t scale_count=(size_t)(rows/8)*K;
    uint8_t *canon=memalign(64,weight_bytes);
    uint8_t *pair=memalign(64,weight_bytes);
    uint8_t *packed=memalign(64,weight_bytes);
    uint8_t *metadata=memalign(64,meta_bytes);
    uint8_t *result=memalign(64,(size_t)rows*6);
    int16_t *act=memalign(64,cols*2);
    uint16_t *scale=memalign(64,scale_count*2);
    int32_t *sums=memalign(64,K*4);
    int32_t *out=memalign(64,rows*4);
    int32_t *ref=memalign(64,rows*4);
    if(!canon||!pair||!packed||!metadata||!result||!act||!scale||
       !sums||!out||!ref)return false;
    state=0x6a09e667u^(si*0x9e3779b9u);
    for(size_t j=0;j<weight_bytes;j++)canon[j]=(uint8_t)rng();
    /* Exactly match SOL5 v7 random generator call order: canonical codes,
     * canonical BE Q15 scales (group major), then activations, then sums.
     * The corner scales and extremal activation pair match v7 too.
     */
    for(unsigned g=0;g<K;g++)
        for(unsigned b=0;b<rows/8;b++)
            scale[(size_t)g*(rows/8)+b]=(uint16_t)(1+rng()%32767);
    scale[0]=1;scale[scale_count-1]=32767;
    for(unsigned j=0;j<cols;j++)act[j]=(int16_t)((int)(rng()%16383)-8191);
    act[0]=-8191;act[1]=8191;
    for(unsigned g=0;g<K;g++){
        int32_t x=0;for(unsigned j=0;j<64;j++)x+=act[g*64+j];
        sums[g]=x;
    }
    if(!sol7_repack(pair,canon,rows,cols) ||
       !sol7a_full_pack_weights(packed,pair,rows,cols))return false;
    /* Pre-existing weight bytes are an offline medium-layout transformation.
     * Weight cache writeback mirrors SOL5: before entering timed repetitions.
     */
    data_cache_hit_writeback(packed,weight_bytes);
    for(unsigned r=0;r<rows;r++) {
        int64_t val=0;
        for(unsigned g=0;g<K;g++){
            int64_t dot=0;
            for(unsigned j=0;j<64;j++)
                dot+=(int64_t)weight(canon,rows,r,g*64+j)*act[g*64+j];
            val+=floor512(dot*scale[(size_t)g*(rows/8)+r/8]);
        }
        if(val<INT32_MIN||val>INT32_MAX)return false;
        ref[r]=(int32_t)val;
    }
    /* One probe determines a bounded repeat count for this shape. */
    uint32_t call_ticks[MAXREPS],rsp_ticks[MAXREPS];
    unsigned reps=0;
    uint32_t first_ticks=0;
    for(unsigned it=0;it<MAXREPS;it++){
        uint32_t c0=TICKS_READ();
        if(!sol7a_full_pack_metadata(metadata,act,scale,sums,rows,cols))
            return false;
        data_cache_hit_writeback(metadata,meta_bytes);
        data_cache_hit_writeback_invalidate(result,(size_t)rows*6);
        uint32_t r0=TICKS_READ();
        rspq_write(ovl,0,PhysicalAddr(packed),PhysicalAddr(metadata),
                   PhysicalAddr(result),rows/32,K);
        rspq_flush();
        rspq_wait();
        uint32_t rt=TICKS_READ()-r0;
        data_cache_hit_invalidate(result,(size_t)rows*6);
        if(!sol7a_full_decode_checked(out,result,rows))return false;
        uint32_t ct=TICKS_READ()-c0;
        for(unsigned r=0;r<rows;r++)if(out[r]!=ref[r]){
            debugf("T64SOL7,MISMATCH,rows=%u,cols=%u,row=%u,got=%ld,ref=%ld\n",
                rows,cols,r,(long)out[r],(long)ref[r]);return false;
        }
        call_ticks[reps]=ct;rsp_ticks[reps]=rt;reps++;
        if(!it)first_ticks=ct?ct:1;
        /* Aim roughly 250 ms per shape, 5+ observations, max 32.
         * Avoid overflow from multiplication using division.
         */
        unsigned target=(unsigned)((TICKS_PER_SECOND/4u)/first_ticks);
        if(target<5)target=5;
        if(target>MAXREPS)target=MAXREPS;
        if(reps>=target)break;
    }
    qsort(call_ticks,reps,sizeof(uint32_t),cmp32);
    qsort(rsp_ticks,reps,sizeof(uint32_t),cmp32);
    uint32_t med=call_ticks[reps/2],rmed=rsp_ticks[reps/2];
    double mac=(double)rows*cols;
    double mmac=med?mac*(TICKS_PER_SECOND/1000000.0)/(double)med:0.0;
    double rsp_mmac=rmed?mac*(TICKS_PER_SECOND/1000000.0)/(double)rmed:0.0;
    debugf("T64SOL7,SHAPE,rows=%u,cols=%u,reps=%u,call_ticks_med=%lu,rsp_ticks_med=%lu,mmac_call=%.3f,mmac_rsp=%.3f,crc32=%08lx,bitexact=1,metadata_in_call=1,repack_offline=1\n",
        rows,cols,reps,(unsigned long)med,(unsigned long)rmed,mmac,rsp_mmac,
        (unsigned long)crc32(out,rows*4));
    free(canon);free(pair);free(packed);free(metadata);free(result);
    free(act);free(scale);free(sums);free(out);free(ref);
    return true;
}
int main(void) {
    t64_crash_recovery_install(); /* mandatory first executable statement */
    t64_status_init("sol7a_timing_guest", "");
    debug_init_emulog();
    debug_init_usblog();
    sc64aux_init(NULL);
    rspq_init();
    uint32_t overlay=rspq_overlay_register(&rsp_sol7a_full_matrix);
    if(!overlay)abort();
    wait_ms(3500); /* give physical SC64 debug listener time to attach */
    debugf("T64SOL7,BEGIN,variant=sol7a,shapes=5\n");
    for(unsigned si=0;si<NSHAPES;si++){
        if(!run_shape(overlay,si)){
            debugf("T64SOL7,FAIL,shape=%u\n",si);abort();
        }
        sc64aux_poll();
    }
    debugf("T64SOL7,DONE,pass=1,shapes=5\n");
    rspq_wait();
    rspq_overlay_unregister(overlay);
    while(1){sc64aux_poll();wait_ms(100);}
}
