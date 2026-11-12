#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"
DEFINE_RSP_UCODE(rsp_attn_control); DEFINE_RSP_UCODE(rsp_attn_ka);
DEFINE_RSP_UCODE(rsp_attn_ko); DEFINE_RSP_UCODE(rsp_attn_out256); DEFINE_RSP_UCODE(rsp_attn_out512);
DEFINE_RSP_UCODE(rsp_attn_chunk);
static uint8_t dmem[4096] __attribute__((aligned(64)));
static uint8_t observed[512] __attribute__((aligned(64)));
static uint8_t target[512] __attribute__((aligned(64)));
static uint32_t crc32(const uint8_t *p, unsigned n) {
    uint32_t crc=0xffffffffu;
    while(n--) { crc^=*p++; for(unsigned b=0;b<8;b++) crc=(crc>>1)^(0xedb88320u & -(crc&1u)); }
    return ~crc;
}
static void put32(unsigned off, uint32_t x) { dmem[off]=x>>24; dmem[off+1]=x>>16; dmem[off+2]=x>>8; dmem[off+3]=x; }
static int run(unsigned arm, unsigned n, unsigned pattern, unsigned block, unsigned rep) {
    rsp_ucode_t *ucodes[] = {&rsp_attn_control,&rsp_attn_ka,&rsp_attn_ko,&rsp_attn_out256,&rsp_attn_out512,&rsp_attn_chunk};
    memset(dmem,0,sizeof dmem); memset(target,0,sizeof target);
    for (unsigned i=0;i<512;i++) {
        if(i<128) dmem[i]=(uint8_t)(i*13+pattern*47+1);
        dmem[0x200+i]=(uint8_t)(i*7+pattern*31+3);
        dmem[0x300+i]=(uint8_t)(i*19+pattern*37+5);
    }
    put32(0xf00,n); put32(0xf04,PhysicalAddr(target));
    data_cache_hit_writeback(dmem,sizeof dmem); data_cache_hit_writeback_invalidate(target,sizeof target);
    rsp_load(ucodes[arm]); rsp_load_data(dmem,sizeof dmem,0);
    uint32_t start=TICKS_READ(); rsp_run_async(); rsp_wait(); uint32_t ticks=TICKS_READ()-start;
    if (arm==1) { rsp_read_data(observed,128,0x400); data_cache_hit_invalidate(observed,128); for(unsigned i=0;i<128;i++) if(observed[i]!=dmem[i]) return 0; }
    if (arm==2) { rsp_read_data(observed,256,0x200); data_cache_hit_invalidate(observed,256); for(unsigned i=0;i<256;i++) if(observed[i]) return 0; }
    if (arm>=3 && arm<=4) { data_cache_hit_invalidate(target,sizeof target); unsigned size=arm==3?256:512; for(unsigned i=0;i<size;i++) if(target[i]!=dmem[0x200+i]) return 0; for(unsigned i=size;i<512;i++) if(target[i]) return 0; }
    if (arm==5) { rsp_read_data(observed,32,0x900); data_cache_hit_invalidate(observed,32); }
    const uint8_t *result=arm==1||arm==2||arm==5?observed:target;
    unsigned bytes=arm==5?32:arm==1?128:arm==2||arm==3?256:512;
    debugf("T64BENCH,ATTNSVC,block=%u,n=%u,pattern=%u,arm=%u,rep=%u,ticks=%" PRIu32 ",crc=%08" PRIx32 "\n",block,n,pattern,arm,rep,ticks,crc32(result,bytes)); return 1;
}
int main(void) {
 t64_crash_recovery_install(); debug_init_usblog(); debug_init_emulog(); sc64aux_init(NULL);
 t64_status_init("rsp_attention_service_probe", T64_BUILD_SHA);
 static const unsigned sizes[]={32,64,128,256,256,128,64,32}; int ok=1;
 for(unsigned b=0;b<8;b++) for(unsigned p=0;p<2;p++) for(unsigned a=0;a<6;a++) for(unsigned r=0;r<9;r++) { if(!run(a,sizes[b],p,b,r)) { debugf("T64BENCH,ATTNSVC_FAIL,block=%u,arm=%u\n",b,a); ok=0; } sc64aux_poll(); }
 debugf("T64BENCH,ATTNSVC_DONE,%d\n",ok); for(;;){sc64aux_poll();wait_ms(10);}
}
