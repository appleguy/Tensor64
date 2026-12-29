/* Read-only step5r2 diagnostic. No SD or LIST work on an unattended boot. */
#include <libdragon.h>
#include <rsp.h>
#include "sc64aux.h"
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "v8_image_c_sd_probe.h"

#define TAG "TBZP"
#define TARGET "tinybrain_sd_probe"
#define BUILD "tbzp29"
static struct v8_image_c controller;
static struct v8s_sweep sweep;
static _Alignas(64) struct {
    uint32_t lo[16];
    uint8_t reference[V8S_MIB];
    uint32_t mid[16];
    uint8_t payload[V8S_BYTES];
    uint32_t hi[16];
} ram;

static void wait_start(void)
{
    uint32_t seen=sc64aux_irq_count();
    debugf(TAG ",READY,aux=54425a50\n");
    for (;;) {
        uint32_t now=sc64aux_irq_count();
        if (now!=seen) {
            uint32_t message=sc64aux_last_message();
            if (now==sc64aux_irq_count()) {
                if (message==0x54425a50u) break;
                seen=now;
            }
        }
        wait_ms(1);
    }
    debugf(TAG ",START,aux=54425a50\n");
}

static void report(const char *kind,unsigned phase,const struct v8s_result *r)
{
    debugf(TAG ",%s,p=%u,start=%08x,echo=%08x,last=%08x,off=%08x,posted=%u,compared=%u,lba=%u,bad=%u,timeout=%u,diff=%u,sd=%llu,pi=%llu\n",
           kind,phase,(unsigned)r->start,(unsigned)r->echo,(unsigned)r->last,(unsigned)r->off,
           (unsigned)r->posted,(unsigned)r->compared,(unsigned)r->failed_lba,
           (unsigned)r->bad_jobs,(unsigned)r->timeouts,(unsigned)r->mismatch_bytes,
           (unsigned long long)r->sd_ticks,(unsigned long long)r->pi_ticks);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init(TARGET,BUILD);
    if (!sc64aux_ready()) {
        debug_init_isviewer();
        debugf(TAG ",NO_CART,issued=0\n");
        for (;;) { sc64aux_poll(); wait_ms(1); }
    }
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="SD phase sweep"});
    wait_start();
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    for (unsigned j=0;j<16;j++) ram.lo[j]=ram.mid[j]=ram.hi[j]=0xa5a5a5a5u;
    struct v8_image_c *c=&controller;
    int passed=-1;
    if (!v8_image_c_begin(c)) {
        if ((*SP_STATUS&13u)!=1u) v8c_retain(c,275);
        passed=v8c_sd_sweep(c,V8C_FIRST,1,255,1,ram.reference,ram.payload,&sweep);
    }
    if ((*SP_STATUS&13u)!=1u) v8c_retain(c,275);
    int rc=v8_image_c_finish(c);
    if (!c->quiesced || c->active || c->acquired) v8c_retain(c,276);
    unsigned guards=1;
    for (unsigned j=0;j<16;j++)
        if (ram.lo[j]!=0xa5a5a5a5u || ram.mid[j]!=0xa5a5a5a5u || ram.hi[j]!=0xa5a5a5a5u) guards=0;
    unsigned aux=sc64aux_ready(), boot=v8c_tuple();
    bool ok=!rc && passed>=0 && guards && aux && boot==V8C_BOOT;
    debugf(TAG ",MEDIA,build=" BUILD ",lba=%u,sectors=2048,hz=%u,flags=%u,c1=%u,init=%u,after=%u\n",
           V8C_FIRST,(unsigned)TICKS_PER_SECOND,(unsigned)c->flags,(unsigned)c->cfg_before,
           (unsigned)c->cfg_init,(unsigned)c->cfg_end);
    report("CONTROL",0,&sweep.control);
    for (unsigned p=0;p<8;p++) report("PHASE",p,&sweep.phase[p]);
    report("RECOVERY",0,&sweep.recovery);
    debugf(TAG ",STATE,passed=%d,calls=%u,stages=%u,arms=%u,restores=%u,sd=%llu,pi=%llu,boot=%08x,guards=%u,aux=%u,error=%u\n",
           passed,(unsigned)c->calls,(unsigned)c->stages,(unsigned)c->armed,(unsigned)c->restored,
           (unsigned long long)c->sd_ticks,(unsigned long long)c->pi_ticks,boot,guards,aux,(unsigned)c->failure);
    if (ok) debugf(TAG ",END,rate=1,mask=255,drain=1,release=1\n");
    else debugf(TAG ",FAIL,passed=%d,error=%u\n",passed,(unsigned)c->failure);
    t64_status_idle(NULL,TARGET,BUILD,ok?"DONE":"FAILED");
    for (;;) { sc64aux_poll(); wait_ms(1); }
}
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
