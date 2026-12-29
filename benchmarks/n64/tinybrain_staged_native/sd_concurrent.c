/* TBZC compares SD receive clocks on identical serial and posted traffic. */
#include <libdragon.h>
#include <rsp.h>
#include "sc64aux.h"
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "sd_concurrent.h"

#define NAME "tinybrain_sd_concurrent"
#define BUILD "tbzc29"
static struct v8_image_c c;
static struct zc_arm arms[4];
static _Alignas(64) struct {
    uint32_t lo[16];
    uint8_t ref[V8S_MIB];
    uint32_t mid[16];
    uint8_t dst[V8S_MIB];
    uint32_t hi[16];
} ram;

static int run(void)
{
    if (v8_image_c_begin(&c)) return -1;
    if ((*SP_STATUS&13u)!=1u) v8c_retain(&c,282);
    for (unsigned j=0;j<V8S_JOBS;j++)
        if (v8_image_c_read_sectors(&c,V8C_FIRST+j*128,128,ram.ref+j*V8S_BYTES)) return -1;
    uint32_t guards[4];
    zc_guards(&c,guards,true);
    for (unsigned k=0;k<4;k++)
        if (zc_pass(&c,guards,ram.ref,ram.dst,arms+k,k>=2,k&1)) return -1;
    return 0;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init(NAME,BUILD);
    if (!sc64aux_ready()) {
        debug_init_isviewer();
        debugf("TBZC,NO_CART,issued=0\n");
        for (;;) { sc64aux_poll(); wait_ms(1); }
    }
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="SD and PI"});
    uint32_t seen=sc64aux_irq_count();
    debugf("TBZC,READY,aux=54425a43\n");
    for (;;) {
        uint32_t now=sc64aux_irq_count();
        if (now!=seen) {
            uint32_t message=sc64aux_last_message();
            if (now==sc64aux_irq_count()) {
                if (message==0x54425a43u) break;
                seen=now;
            }
        }
        wait_ms(1);
    }
    debugf("TBZC,START,aux=54425a43\n");
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    for (unsigned i=0;i<16;i++) ram.lo[i]=ram.mid[i]=ram.hi[i]=0xa5a5a5a5u;
    int result=run();
    if ((*SP_STATUS&13u)!=1u) v8c_retain(&c,282);
    int rc=v8_image_c_finish(&c);
    if (!c.quiesced || c.active || c.acquired) v8c_retain(&c,283);
    unsigned guards=1;
    for (unsigned i=0;i<16;i++)
        if (ram.lo[i]!=0xa5a5a5a5u || ram.mid[i]!=0xa5a5a5a5u || ram.hi[i]!=0xa5a5a5a5u) guards=0;
    unsigned aux=sc64aux_ready(), boot=v8c_tuple();
    bool ok=!rc && !result && guards && aux && boot==V8C_BOOT && c.calls==144 && c.sectors==10240;
    debugf("TBZC,MEDIA,build=" BUILD ",lba=%u,sectors=2048,hz=%u,flags=%u,c1=%u,init=%u,after=%u\n",
           V8C_FIRST,(unsigned)TICKS_PER_SECOND,(unsigned)c.flags,(unsigned)c.cfg_before,
           (unsigned)c.cfg_init,(unsigned)c.cfg_end);
    for (unsigned i=0;i<4;i++) {
        const struct zc_arm *a=arms+i;
        const struct v8s_result *r=&a->r;
        debugf("TBZC,ARM,i=%u,start=%08x,echo=%08x,last=%08x,off=%08x,posted=%u,compared=%u,diff=%u,pending=%u,busy=%u,still=%u,wait=%llu,pi=%llu,wall=%u,settle=%u,total=%u\n",
               i,(unsigned)r->start,(unsigned)r->echo,(unsigned)r->last,(unsigned)r->off,
               (unsigned)r->posted,(unsigned)r->compared,(unsigned)r->mismatch_bytes,
               (unsigned)a->pending,(unsigned)a->busy,(unsigned)a->still_busy,
               (unsigned long long)r->sd_ticks,(unsigned long long)r->pi_ticks,
               (unsigned)a->wall,(unsigned)a->settle,(unsigned)a->total);
    }
    debugf("TBZC,STATE,calls=%u,stages=%u,arms=%u,restores=%u,sectors=%u,boot=%08x,guards=%u,aux=%u,error=%u\n",
           (unsigned)c.calls,(unsigned)c.stages,(unsigned)c.armed,(unsigned)c.restored,
           (unsigned)c.sectors,boot,guards,aux,(unsigned)c.failure);
    if (ok) debugf("TBZC,END,phase=4,drain=1,release=1\n");
    else debugf("TBZC,FAIL,error=%u\n",(unsigned)c.failure);
    t64_status_idle(NULL,NAME,BUILD,ok?"DONE":"FAILED");
    for (;;) { sc64aux_poll(); wait_ms(1); }
}
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
