/* Full-matrix SOL7-A guest correctness harness, not a timing benchmark.
 * Every physical use requires sc64_session exclusive lock and owner rules.
 */
#include <libdragon.h>
#include <malloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"
#include "sol7_layout.h"
#include "sol7a_full_pack.h"
DEFINE_RSP_UCODE(rsp_sol7a_full_matrix);
static uint32_t rngstate=0xd93751abu;
static uint32_t rng(void){
    rngstate^=rngstate<<13;rngstate^=rngstate>>17;rngstate^=rngstate<<5;
    return rngstate;
}
static int64_t floor512(int64_t v){
    return v>=0 ? v/512 : -1-((-1-v)/512);
}
static int sol7_get_weight(const uint8_t *p,unsigned rows,unsigned row,unsigned col) {
    size_t group=col/64,tile=row/8;
    size_t offset=(group*(size_t)(rows/8)+tile)*256+((col%64)/4)*16+(row%8)*2;
    uint16_t val=((uint16_t)p[offset]<<8)|p[offset+1];
    return (int)((val>>(4*(col%4)))&15)-8;
}
static void *alalloc(size_t n) {return memalign(64,n ? n:64);}
static int one_shape(uint32_t ovl,unsigned rows,unsigned cols,unsigned mode){
    unsigned K=cols/64;
    size_t wtbytes=(size_t)rows*cols/2, meta_bytes=sol7a_full_meta_bytes(rows,cols);
    uint8_t *canonical=alalloc(wtbytes),*pair=alalloc(wtbytes);
    uint8_t *packed=alalloc(wtbytes),*metadata=alalloc(meta_bytes);
    uint8_t *result=alalloc((size_t)rows*6);
    int16_t *act=alalloc(cols*2);
    uint16_t *scale=alalloc((size_t)rows*cols/512*2);
    int32_t *sum=alalloc(K*4);
    if(!canonical||!pair||!packed||!metadata||!result||!act||!scale||!sum)
        return -1;
    for(size_t j=0;j<wtbytes;j++)
        canonical[j]=(uint8_t)(mode==0?0:mode==1?255:mode==2?0x5a:mode==4?(j/((size_t)rows*32)<10?255:0):mode==5?255:rng());
    for(unsigned j=0;j<cols;j++)
        act[j]=(int16_t)(mode==0?-8191:mode==1?8191:
                        mode==2?((j&1)?-8191:8191):mode==4?8191:mode==5?8191:(int)(rng()%16383)-8191);
    for(unsigned g=0;g<K;g++){
        int32_t x=0;for(unsigned j=0;j<64;j++)x+=act[g*64+j];
        sum[g]=x;
    }
    for(unsigned g=0;g<K;g++)
        for(unsigned row8=0;row8<rows/8;row8++)
            scale[g*(rows/8)+row8]=(uint16_t)(mode==0?(K>=16?16384:32767):mode==1?1:
                                                   mode==2?(row8&1?512:511):mode==4?32767:mode==5?32767:1+(rng()%32767));
    if(!sol7_repack(pair,canonical,rows,cols))return -2;
    if(!sol7a_full_pack_weights(packed,pair,rows,cols))return -3;
    if(!sol7a_full_pack_metadata(metadata,act,scale,sum,rows,cols))return -4;
    memset(result,0xa5,(size_t)rows*6);
    data_cache_hit_writeback(packed,wtbytes);
    data_cache_hit_writeback(metadata,meta_bytes);
    data_cache_hit_writeback_invalidate(result,(size_t)rows*6);
    debugf("T64BENCH,SOL7A_FULL_BEGIN,rows=%lu,cols=%lu,mode=%lu\n",
           (unsigned long)rows,(unsigned long)cols,(unsigned long)mode);
    rspq_write(ovl,0,PhysicalAddr(packed),PhysicalAddr(metadata),
               PhysicalAddr(result),rows/32,K);
    rspq_flush();
    rspq_wait();
    data_cache_hit_invalidate(result,(size_t)rows*6);
    for(unsigned row=0;row<rows;row++){
        int64_t expected=0;
        for(unsigned g=0;g<K;g++){
            int64_t dot=0;
            for(unsigned c=0;c<64;c++)
                dot+=(int64_t)sol7_get_weight(canonical,rows,row,g*64+c)*act[g*64+c];
            expected+=floor512(dot*scale[g*(rows/8)+row/8]);
        }
        int32_t got=0;
        bool valid=sol7a_full_read_output_checked(&got,result,row);
        bool should_fit=expected>=INT32_MIN&&expected<=INT32_MAX;
        if(valid!=should_fit || (valid && got!=expected)) {
            debugf("T64BENCH,SOL7A_FULL_FAIL,row=%lu,rows=%lu,cols=%lu,mode=%lu,got=%ld,want=%lld\n",
                 (unsigned long)row,(unsigned long)rows,(unsigned long)cols,
                 (unsigned long)mode,(long)got,(long long)expected);
            return -5;
        }
    }
    int32_t *decoded=alalloc((size_t)rows*4);
    if(!decoded)return -6;
    for(unsigned r=0;r<rows;r++)decoded[r]=0x13572468;
    bool decoded_ok=sol7a_full_decode_checked(decoded,result,rows);
    if(decoded_ok!=(mode!=5))return -7;
    if(!decoded_ok)for(unsigned r=0;r<rows;r++)
        if(decoded[r]!=0x13572468)return -8;
    free(decoded);
    debugf("T64BENCH,SOL7A_FULL_SHAPE_PASS,rows=%lu,cols=%lu,mode=%lu,results=%lu\n",
           (unsigned long)rows,(unsigned long)cols,(unsigned long)mode,(unsigned long)rows);
    free(canonical);free(pair);free(packed);free(metadata);
    free(result);free(act);free(scale);free(sum);
    return 0;
}
int main(void){
    t64_crash_recovery_install(); /* first executable statement */
    t64_status_init("sol7a_full_guest", "");
    debug_init_emulog();
    debug_init_usblog();
    sc64aux_init(NULL);
    if(get_memory_size()!=8*1024*1024){
        debugf("T64BENCH,SOL7A_FULL_FAIL,memory=missing_expansion\n");abort();
    }
    rspq_init();
    uint32_t ovl=rspq_overlay_register(&rsp_sol7a_full_matrix);
    if(!ovl)abort();
    wait_ms(3500); /* physical SC64 USB listener must attach before any case */
    static const unsigned shapes[][2]={{32,64},{512,512},{128,512},{1024,512},{512,1024},{8192,128}};
    unsigned runs=0;
    for(unsigned shape=0;shape<6;shape++)
      for(unsigned mode=0;mode<4;mode++){
        int err=one_shape(ovl,shapes[shape][0],shapes[shape][1],mode);
        if(err){
            debugf("T64BENCH,SOL7A_FULL_FATAL,shape=%lu,mode=%lu,error=%d\n",
                (unsigned long)shape,(unsigned long)mode,err);abort();
        }
        runs++;
        sc64aux_poll();
      }
    if(one_shape(ovl,512,1024,4)) { debugf("T64BENCH,SOL7A_FULL_FATAL,overflow_cancellation=1\n");abort(); }
    runs++;
    if(one_shape(ovl,512,1024,5)) {debugf("T64BENCH,SOL7A_FULL_FATAL,final_overflow_reject=1\n");abort();}
    runs++;
    debugf("T64BENCH,SOL7A_FULL_PASS,runs=%lu,shapes=6,mode=4,overflow_cancellation=1,final_overflow_reject=1\n",(unsigned long)runs);
    rspq_wait();rspq_overlay_unregister(ovl);
    while(1){sc64aux_poll();wait_ms(100);}
}
