/* Emulator functional-contract harness, not a timing or audio test.
 * First executable action installs crash recovery; all results written
 * to cartridge SRAM for independent host verification.
 */
#include <libdragon.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "rsp_i8.h"
#include "../../../benchmarks/n64/crash_recovery.h"
#include "../../../benchmarks/n64/sc64aux.h"

static int16_t xpacked[NC_RSP_K] __attribute__((aligned(16)));
static int16_t wpacked[NC_RSP_WEIGHTS] __attribute__((aligned(16)));
static uint16_t planar[2*NC_RSP_N] __attribute__((aligned(16)));
/* Save both the complete guest outputs and progress checkpoints. */
enum { NC_RECEIPT_BYTES = 640, NC_RESULTS_OFFSET = 128 };
static uint8_t save[1024] __attribute__((aligned(16)));

static void put32(uint8_t *ptr, uint32_t n) {
    ptr[0]=(uint8_t)(n>>24); ptr[1]=(uint8_t)(n>>16);
    ptr[2]=(uint8_t)(n>>8); ptr[3]=(uint8_t)n;
}
static uint32_t checksum(const uint8_t *p, unsigned n) {
    uint32_t s=2166136261u;
    for(unsigned i=0;i<n;i++) s=(s^p[i])*16777619u;
    return s;
}
static void checkpoint(uint32_t stage) {
    /* Diagnostic checkpoints are explicitly NOT numerical proof. */
    memcpy(save,"T64RSPST",8);
    put32(save+8,stage);
    put32(save+48,*(volatile uint32_t*)0xA4040010u); /* SP_STATUS */
    put32(save+52,*(volatile uint32_t*)0xA4080000u); /* SP_PC */
    data_cache_hit_writeback(save,sizeof(save));
    dma_write_raw_async(save,0x08000000u,sizeof(save));
    dma_wait();
}
int main(void) {
    t64_crash_recovery_install();
    console_init();
    console_set_render_mode(RENDER_MANUAL);
    console_clear();
    printf("Tensor64 RSP INT8 GEMV Guest Test\n");
    printf("Booted guest; numerical check in progress\n");
    console_render();
    memset(save,0,sizeof(save));
    checkpoint(1);
    debug_init_usblog();
    checkpoint(2);
    sc64aux_init(NULL);
    checkpoint(3);
    rspq_init();
    checkpoint(4);
    nc_rsp_i8_init();
    checkpoint(5);
    memcpy(save,"T64RSPT2",8);
    uint32_t mismatches=0, trials_done=0;
    for(unsigned trial=0;trial<16;trial++) {
        int8_t x[NC_RSP_K],w[NC_RSP_WEIGHTS];
        for(unsigned k=0;k<NC_RSP_K;k++)
            x[k]=(int8_t)(trial==0 ? 127 : trial==1 ? -128 :
                 (((trial*131u+k*67u+29u)&255u)-128));
        for(unsigned k=0;k<NC_RSP_WEIGHTS;k++)
            w[k]=(int8_t)(trial==0 ? 127 : trial==1 ? -128 :
                 (((trial*17u+k*31u+43u)&255u)-128));
        int32_t golden[NC_RSP_N],actual[NC_RSP_N];
        nc_rsp_i8_pack(x,w,xpacked,wpacked);
        nc_rsp_i8_reference(x,w,golden);
        if(!nc_rsp_i8_submit(xpacked,wpacked,planar)) {
            mismatches+=1000; break;
        }
        if(trial==0) checkpoint(6);
        if(!nc_rsp_i8_wait(planar)) {
            /* Independently readable diagnostic snapshot, not a pass. */
            put32(save+48,*(volatile uint32_t*)0xA4040010u); /* SP_STATUS */
            put32(save+52,*(volatile uint32_t*)0xA4080000u); /* SP_PC */
            put32(save+60,*(volatile uint32_t*)0xA40006B0u); /* NC_OBUF */
            mismatches+=1000; break;
        }
        if(trial==0) checkpoint(7);
        nc_rsp_i8_unpack(planar,actual);
        for(unsigned k=0;k<NC_RSP_N;k++)
            put32(save+NC_RESULTS_OFFSET+trial*(NC_RSP_N*4u)+4u*k,
                  (uint32_t)actual[k]);
        for(unsigned k=0;k<NC_RSP_N;k++)
            if(actual[k]!=golden[k]) {
                mismatches++;
                if(mismatches==1) {
                    put32(save+32,trial);
                    put32(save+36,k);
                    put32(save+40,(uint32_t)golden[k]);
                    put32(save+44,(uint32_t)actual[k]);
                }
            }
        trials_done++;
        if(trial==0 || trial==7) checkpoint(6+trial);
    }
    memcpy(save,"T64RSPT2",8);
    put32(save+8,trials_done);
    put32(save+12,mismatches);
    put32(save+16,NC_RSP_K);
    put32(save+20,NC_RSP_N);
    /* Independent host will reject any forged count and recompute all
     * 16x8 output values, without sharing the guest reference routine. */
    put32(save+24,0);
    put32(save+24,checksum(save,NC_RECEIPT_BYTES));
    /* SRAM NZL (32 KiB) is selected by ROM ID at 0x3b..0x3d. */
    data_cache_hit_writeback(save,sizeof(save));
    dma_write_raw_async(save,0x08000000u,sizeof(save));
    dma_wait();
    console_clear();
    printf("TENSOR64 RSP INT8 GEMV GUEST\n");
    printf("Geometry: 8x64 signed INT8\n");
    printf("Guest cases: %lu / 16\n",(unsigned long)trials_done);
    printf("Checked outputs: %lu\n",(unsigned long)(trials_done*8));
    printf("Numerical mismatches: %lu\n",(unsigned long)mismatches);
    printf("RESULT: %s\n",trials_done==16 && mismatches==0 ? "PASS" : "FAIL");
    console_render();
    debugf("T64RSPT2,DONE,trials=%lu,mismatches=%lu\n",
           (unsigned long)trials_done,(unsigned long)mismatches);
    for(;;){ sc64aux_poll(); wait_ms(10); }
}
