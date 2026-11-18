/* Standalone SOL7-A RSPQ numerical canary, no physical access on build.
 * Every execution must be wrapped by sc64_session; no direct console access.
 */
#include <libdragon.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"
#include "sol7_layout.h"
#include "sol7a_tile_adapter.h"

DEFINE_RSP_UCODE(rsp_sol7a_affine_raw_tile);
static uint8_t canon[1024] __attribute__((aligned(16)));
static uint8_t repacked[1024] __attribute__((aligned(16)));
static uint8_t w_tile[256] __attribute__((aligned(16)));
static int16_t act[64] __attribute__((aligned(16)));
static int16_t meta[96] __attribute__((aligned(16)));
static uint8_t raw[32] __attribute__((aligned(16)));
static uint8_t expected[32] __attribute__((aligned(16)));

static int64_t acc[8];
static uint32_t seed=0x756af931;
static uint32_t rng(void){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
static int floor512(int64_t p){
    return (int)(p>=0?p/512:-1-((-1-p)/512));
}
static int int4_from_canon(unsigned r,unsigned c) {
    unsigned half=(((c%64)/4)*16+(r%8)*2);
    unsigned word=((unsigned)canon[half]<<8)|canon[half+1];
    return (int)((word>>(4*(c%4)))&15u)-8;
}
static int one_case(uint32_t ovl,int mode,uint16_t scale) {
    for(int c=0;c<64;c++) {
        int v=(mode==0?-8191:mode==1?8191:mode==2?0:
               mode==4?((c&1)?8191:-8191):
               mode==5?((c&1)?-8191:8191):
               mode==6?((c&3)==0?-8191:((c&3)==1?8191:-1)):
               mode==7?8191:(int)(rng()%16383)-8191);
        act[c]=(int16_t)v;
    }
    for(int i=0;i<1024;i++)
        canon[i]=(uint8_t)(mode==0?0:mode==1?255:mode==2?0x55:
                  mode==4?(i*29u+7u):mode==5?255:
                  mode==6?0xF0:mode==7?((i&1)?0x0f:0xf0):rng());
    if(!sol7_repack(repacked,canon,32,64)) return -1;
    memcpy(w_tile,repacked,256);
    if(!sol7_preprocess_act(act,meta,meta+32,meta+64))return -2;
    sol7a_raw_from_host_oracle(expected,w_tile,meta,meta+32,meta+64);
    memset(raw,0xA5,sizeof raw);
    data_cache_hit_writeback(w_tile,sizeof w_tile);
    data_cache_hit_writeback(meta,sizeof meta);
    data_cache_hit_writeback_invalidate(raw,sizeof raw);
    rspq_write(ovl,0,PhysicalAddr(w_tile),PhysicalAddr(meta),PhysicalAddr(raw));
    rspq_flush();
    debugf("T64BENCH,SOL7A_COMMAND_ENQUEUED,mode=%d,scale=%u\n",mode,(unsigned)scale);
    rspq_wait();
    debugf("T64BENCH,SOL7A_COMMAND_DONE,mode=%d,scale=%u\n",mode,(unsigned)scale);
    data_cache_hit_invalidate(raw,sizeof raw);
    if(memcmp(raw,expected,sizeof raw)!=0){
        for(int i=0;i<32;i++)if(raw[i]!=expected[i]){
            debugf("SOL7A FAIL raw mode=%d idx=%d got=%02x expected=%02x\n",
                   mode,i,(unsigned)raw[i],(unsigned)expected[i]);break;
        }
        return -3;
    }
    memset(acc,0,sizeof acc);
    int32_t sum=0;
    for(int c=0;c<64;c++)sum+=act[c];
    if(!sol7a_finish_tile(acc,raw,sum,scale)) return -4;
    for(int r=0;r<8;r++){
        int64_t dot=0;
        for(int c=0;c<64;c++)dot+=(int4_from_canon(r,c)*act[c]);
        if(acc[r]!=floor512(dot*scale)){
            debugf("SOL7A FAIL Q6 mode=%d row=%d got=%lld expected=%d\n",
                mode,r,(long long)acc[r],floor512(dot*scale));
            return -5;
        }
    }
    return 0;
}
int main(void) {
    t64_crash_recovery_install(); /* MUST be first executable statement. */
    t64_status_init("sol7a_guest", "");
    debug_init_emulog();
    debug_init_usblog();
    debugf("T64BENCH,SOL7A_START\n");
    sc64aux_init(NULL);
    debugf("T64BENCH,SOL7A_AUX_READY\n");
    rspq_init();
    debugf("T64BENCH,SOL7A_RSPQ_READY\n");
    wait_ms(3000); /* allow SC64 debug listener to attach before first canary */
    uint32_t ovl=rspq_overlay_register(&rsp_sol7a_affine_raw_tile);
    if(!ovl) abort();
    static const uint16_t scales[]={1,2,3,255,256,511,512,513,16383,16384,32767};
    unsigned cases=0;
    for(int mode=0;mode<8;mode++)
      for(unsigned i=0;i<sizeof(scales)/sizeof(scales[0]);i++) {
        int err=one_case(ovl,mode,scales[i]);
        if(err){
            debugf("T64BENCH,SOL7A_GUEST_FAIL,mode=%d,scale=%u,error=%d\n",mode,(unsigned)scales[i],err);
            abort();
        }
        cases++;
        sc64aux_poll();
      }
    debugf("T64BENCH,SOL7A_GUEST_PASS,cases=%u,raw_exact=1,q6_exact=1\n",cases);
    rspq_wait();
    rspq_overlay_unregister(ovl);
    while(1){sc64aux_poll();wait_ms(100);}
    return 0;
}
