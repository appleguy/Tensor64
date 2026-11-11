/* Ares/physical opt-in numerical gate for Neural Life's genuine RSP task.
 * Uses the exact CPU RSP tile oracle independently, 16 signed seeds/tiles.
 * Doesn't display graphics or touch Neural Life's accepted V16 ROM.
 */
#include <libdragon.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#if LIFE_RSP_VEC2
#include "rsp_fine_vec2.h"
#else
#include "rsp_fine.h"
#endif
#include "../../benchmarks/n64/crash_recovery.h"

#if LIFE_RSP_VEC2
static lf2_input_t stage __attribute__((aligned(16)));
static lf2_output_t result __attribute__((aligned(16)));
static lf2_output_t expected __attribute__((aligned(16)));
#else
static life_rsp_input_t stage __attribute__((aligned(16)));
static life_rsp_output_t result __attribute__((aligned(16)));
static life_rsp_output_t expected __attribute__((aligned(16)));
#endif
static uint8_t phase[LIFE_FINE_CELLS],energy[LIFE_FINE_CELLS],driver[1024];

int main(void){
    t64_crash_recovery_install();
    debug_init(DEBUG_FEATURE_LOG_USB | DEBUG_FEATURE_LOG_EMU);
    timer_init();
    uint32_t rng=0x1ce58f16u;
    for(int i=0;i<LIFE_FINE_CELLS;i++){
        rng=rng*1664525u+1013904223u;
        phase[i]=(uint8_t)(rng>>28);
        energy[i]=(uint8_t)(rng>>16);
    }
    for(int i=0;i<1024;i++) driver[i]=(uint8_t)((i*37+43)&255);
    rspq_init();
#if LIFE_RSP_VEC2
    lf2_init();
#else
    life_rsp_init();
#endif
    /* Give the SC64 upload+reboot debug listener time to attach before
       the brief numeric cases; emulator/physical use identical ROM bytes. */
    wait_ms(3000);
#if LIFE_RSP_VEC2
    debugf("LIFE_RSP,START,tile=64x8,halostride=72,halfword=1,input=2464,output=1024,cases=16\n");
#else
    debugf("LIFE_RSP,START,tile=64x8,halostride=80,input=1824,output=1024,cases=16\n");
#endif
    bool pass=true;
    for(int i=0;i<16;i++){
        int tile_x=(i&1)*64, tile_y=((i*7)%15)*8;
        uint32_t gen=29u+(uint32_t)i*7u;
#if LIFE_RSP_VEC2
        lf2_pack(&stage,phase,energy,driver,gen,tile_x,tile_y);
        lf2_oracle(&stage,&expected);
#else
        life_rsp_pack_tile(&stage,phase,energy,driver,gen,tile_x,tile_y);
        life_rsp_ref_tile(&stage,&expected);
#endif
        memset(&result,0xad,sizeof(result));
        uint32_t began=TICKS_READ();
#if LIFE_RSP_VEC2
        if(!lf2_submit(&stage,&result) || !lf2_wait(&result)){
#else
        if(!life_rsp_submit(&stage,&result) || !life_rsp_wait(&result)){
#endif
            debugf("LIFE_RSP,CASE,index=%d,result=TIMEOUT_OR_SUBMIT_ERROR\n",i);
            pass=false;break;
        }
        uint32_t ticks=(uint32_t)(TICKS_READ()-began);
        unsigned mismatches=0,first=0;
#if LIFE_RSP_VEC2
        for(int k=0;k<LF2_CELLS;k++){
            if(result.encoded[k]!=expected.encoded[k]){
#else
        for(int k=0;k<LIFE_RSP_CELLS;k++){
            if(result.phase[k]!=expected.phase[k] ||
               result.energy[k]!=expected.energy[k]){
#endif
                if(!mismatches)first=(unsigned)k;
                ++mismatches;
            }
        }
        debugf("LIFE_RSP,CASE,index=%d,x=%d,y=%d,errors=%u,first=%u,ticks=%lu\n",
           i,tile_x,tile_y,mismatches,first,(unsigned long)ticks);
        if(mismatches){pass=false;break;}
    }
    debugf("LIFE_RSP,%s\n",pass?"PASS":"FAIL");
#if LIFE_RSP_VEC2
    lf2_close();
#else
    life_rsp_close();
#endif
    for(;;){wait_ms(500);}
}
