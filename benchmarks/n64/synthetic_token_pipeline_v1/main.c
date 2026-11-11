/* Synthetic resource-envelope token: NOT a trained LM or full F2/F3 arithmetic.
 * Reuse the proven corrected production Q6 (INT4 weights) and existing PI/SP
 * ownership/timeout/restore helpers. Original main is unreachable and GC'd. */
#define main stp_unused_q6_reference_main
#include "../q6_integrated_probe/main.c"
#undef main
#include "cpu_contract.h"
#include <stp_plan.h>
#include <stp_expected.h>
#include <stp_build_id.h>
#include "../common/t64_status.h"
static stp_cpu cpu;
static qi_case events;
static uint32_t boot_state[45],end_state[45];
static uint32_t token_ticks,token_start,token_end,route_ticks,state_ticks,pi_wait_ticks,rsp_ticks;
static uint32_t pi_total,rsp_total,error_total,route_hash;
static uint8_t *const pinned_weights=(uint8_t *)(uintptr_t)0x80400000;
enum { STP_PINNED_ARENA=2457600, STP_BANKS=STP_PINNED_ARENA/8192 };

static bool stp_wait_pi(void){uint32_t t=now();bool ok=bounded_pi();pi_wait_ticks+=(uint32_t)(now()-t);return ok;}
static bool stp_pi(unsigned bank,unsigned slot){
    dma_read_raw_async(buffers[slot].data,QI_WEIGHT_CART+bank*8192,8192);pi_total++;return true;
}
static bool stp_compute(unsigned bank,const uint8_t *weights,uint32_t *digest){
    uint32_t t=now();submit(weights,bank,1,0);bool ok=wait_rsp();rsp_ticks+=(uint32_t)(now()-t);rsp_total++;
    if(!ok)return false;
    data_cache_hit_invalidate(outputs[bank],sizeof(outputs[bank]));
    uint8_t *p=outputs[bank]+16;
    for(unsigned row=0;row<32;row++){
        uint32_t value=t64mp_read_be16(p+row*2)|((uint32_t)t64mp_read_be16(p+64+row*2)<<16);
        t64mp_be32(canonical+row*4,value);
    }
    uint32_t h=qi_hash(canonical,128);
    if(h!=qi_golden[0][bank][0]||!guard(outputs[bank],16)||!guard(outputs[bank]+1040,16))return false;
    *digest=stp_mix(*digest,h);return true;
}
static void stp_state_line(const char *phase,const uint32_t *s){
    debugf("T64STP,STATE,phase=%s,words=",phase);
    for(unsigned i=0;i<45;i++)debugf("%s%08" PRIx32,i?":":"",s[i]);
    debugf("\n");
}
static bool stp_token(unsigned family,unsigned rep,unsigned mode,uint32_t *result){
    stp_init(&cpu,rep);prepare();memset(&events,0,sizeof(events));events.m=1;
    route_ticks=state_ticks=pi_wait_ticks=rsp_ticks=0;pi_total=rsp_total=0;route_hash=2166136261u;
    const unsigned layers=stp_layers[family],stream_total=stp_pi_tiles[family],compute_total=stp_rsp_tiles[family];
    uint32_t begin=now();token_start=begin;
    for(unsigned layer=0;layer<layers;layer++){
        uint32_t t=now();unsigned route=family?stp_route(&cpu,layer):0;
        route_hash=stp_mix(route_hash,route);route_ticks+=(uint32_t)(now()-t);
        unsigned np=stp_share(stream_total,layers,layer),nc=stp_share(compute_total,layers,layer);
        uint32_t layer_hash=2166136261u;
        if(mode==2){unsigned bank=(layer*3+route*5)&15u;stp_pi(bank,0);if(!stp_wait_pi())return false;}
        for(unsigned b=0;b<np;b++){
            unsigned bank=(b+layer*3+route*5)&15u,slot=b&1u;
            if(mode==2){
                if(b+1<np){unsigned nb=(b+1+layer*3+route*5)&15u;stp_pi(nb,slot^1u);}
            }else if(mode==1||mode==3){stp_pi(bank,slot);if(!stp_wait_pi())return false;}
            if(mode==1||mode==2){if(!stp_compute(bank,buffers[slot].data,&layer_hash))return false;}
            else layer_hash=stp_mix(layer_hash,qi_golden[0][bank][0]);
            if(mode==2&&b+1<np&&!stp_wait_pi())return false;
        }
        for(unsigned b=np;b<nc;b++){
            unsigned bank=(b+layer*3+route*5)&15u;
            if(mode==1||mode==2){
                unsigned arena_bank=(16*(layer%18)+bank)%STP_BANKS;
                if((arena_bank&15u)!=bank) return false;
                if(!stp_compute(bank,pinned_weights+arena_bank*8192,&layer_hash))return false;
            }else layer_hash=stp_mix(layer_hash,qi_golden[0][bank][0]);
        }
        t=now();stp_post(&cpu,layer,layer_hash);state_ticks+=(uint32_t)(now()-t);
        if((uint32_t)(now()-begin)>30u*46875000u)return false;
    }
    token_end=now();token_ticks=(uint32_t)(token_end-begin);*result=stp_result(&cpu);
    return *result==stp_expected[family][rep]&&
        pi_total==((mode==0)?0:stream_total)&&
        rsp_total==((mode==1||mode==2)?compute_total:0);
}
int main(void){
    t64_crash_recovery_install();
    t64_status_init("synthetic", STP_BUILD_ID);
    t64_status_data status = {.phase="LOAD", .tokens=STP_REPS*8};
    t64_status_update(&status);
    debug_init_usblog();sc64aux_init(NULL);__heap_top=(char*)0x80180000;
    capture.magic=QI_MAGIC;capture.version=QI_VERSION;capture.bytes=512;capture.complete=0;
    if(get_memory_size()<8*1024*1024||!begin_generation())goto finish;
    wait_ms(3000);debugf("T64STP,START,build=%s,token=%08" PRIx32 "%08" PRIx32 ",context=256,dim=384,mode=synthetic_envelope\n",STP_BUILD_ID,capture.token_hi,capture.token_lo);
    rspq_init();overlay=rspq_overlay_register(&rsp_multipos_q6);
    fixture(0,1);
    for(unsigned b=0;b<STP_BANKS;b++)memcpy(pinned_weights+b*8192,resident[b&15u],8192);
    data_cache_hit_writeback(pinned_weights,STP_PINNED_ARENA);
    state(boot_state);stp_state_line("boot",boot_state);
    if(boot_state[35]!=64||boot_state[36]!=18||boot_state[37]!=7||boot_state[38]!=3)goto finish;
    status.phase="DECODE"; t64_status_update(&status);
    if(!pi_dom1_set(5,4,15,0)){pi_dom1_set(boot_state[35],boot_state[36],boot_state[37],boot_state[38]);goto finish;}g_pi_fast=true;
    debugf("T64STP,CONFIG,pi=5:4:15:0,pinned_arena=%u,kv_bytes=%u,route_experts=4,cpu_attention=linear_integer,weight_bank_replay=16\n",STP_PINNED_ARENA,(unsigned)(sizeof(cpu.key)+sizeof(cpu.value)));
    for(unsigned rep=0;rep<STP_REPS;rep++)for(unsigned order=0;order<8;order++){
        unsigned id=(rep&1u)?7-order:order, family=id/4,mode=id%4;uint32_t result=0;
        bool ok=stp_token(family,rep,mode,&result);
        debugf("T64STP,ROW,rep=%u,family=%u,mode=%u,start=%" PRIu32 ",end=%" PRIu32 ",start_end_ticks=%" PRIu32 ",route_ticks=%" PRIu32 ",state_ticks=%" PRIu32 ",pi_wait_ticks=%" PRIu32 ",rsp_span_ticks=%" PRIu32 ",pi_tiles=%" PRIu32 ",rsp_tiles=%" PRIu32 ",pi_bytes=%" PRIu32 ",result=%08" PRIx32 ",route_hash=%08" PRIx32 ",ok=%u\n",rep,family,mode,token_start,token_end,token_ticks,route_ticks,state_ticks,pi_wait_ticks,rsp_ticks,pi_total,rsp_total,pi_total*8192,result,route_hash,ok);
        if(!ok){error_total++;goto finish;}capture.cases++;
        status.token=capture.cases; status.last_ticks=token_ticks; status.total_ticks+=token_ticks;
        status.measured_tokens++; status.pi_bytes+=(uint64_t)pi_total*8192; status.verification="MATCH";
        t64_status_update(&status);
    }
    capture.complete=1;
finish:
    if(g_pi_fast){if(!pi_dom1_set(boot_state[35],boot_state[36],boot_state[37],boot_state[38]))error_total++;g_pi_fast=false;}
    state(end_state);stp_state_line("end",end_state);
    capture.checksum=error_total;capture.bytes=512;
    bool saved=write_capture(512)&&mailbox_write();
    status.phase=(capture.complete && !error_total && saved)?"DONE":"FAILED";
    status.reason=saved?"":"SAVE"; status.verification=capture.complete&&!error_total?"MATCH":"FAIL";
    t64_status_update(&status);
    debugf("T64STP,DONE,build=%s,token=%08" PRIx32 "%08" PRIx32 ",ok=%u,cases=%u,errors=%u,saved=%u,restore=%u\n",STP_BUILD_ID,capture.token_hi,capture.token_lo,(unsigned)(capture.complete&&!error_total),(unsigned)capture.cases,(unsigned)error_total,(unsigned)saved,(unsigned)(end_state[35]==boot_state[35]&&end_state[36]==boot_state[36]&&end_state[37]==boot_state[37]&&end_state[38]==boot_state[38]));
    for(unsigned idle=0;;){sc64aux_poll();wait_ms(10);if(++idle==100){idle=0;t64_status_update(&status);}}
}
