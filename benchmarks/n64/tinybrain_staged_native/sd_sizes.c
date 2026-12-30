/* TBZS. Same addresses and bytes per size, four schedules. */
#include <libdragon.h>
#include <rsp.h>
#include "sc64aux.h"
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "sd_concurrent.h"

enum { ZS_JOBS=16, ZS_ARMS=16, ZS_BASE=0x12000800, ZS_STEP=0x8000, ZS_CAP=56*512,
       ZS_FAST=0x5d415353u, ZS_ECHO=0x80400000u, ZS_AUX=0x54425a53u };
_Static_assert(ZS_BASE-4>V8C_CART && ZS_CAP+8<ZS_STEP &&
    ZS_BASE+ZS_STEP+ZS_CAP+4<V8C_CART+V8S_BYTES &&
    ZS_BASE+2*ZS_STEP-4>V8C_CART+V8S_BYTES+4 &&
    ZS_BASE+3*ZS_STEP+ZS_CAP+4<=0x12020000,"rolling page guards");
enum { SINGLE, DRAIN, STREAM, AHEAD };
static const unsigned sizes[]={1,2,37,56};
struct zs_job {
    unsigned start,posted,low,seen,before,after,cache,arm,pi,ack,restore,done;
};
struct zs_arm {
    struct v8s_result r;
    unsigned n,policy,head,origin,wait,wall,settle,total;
    struct zs_job job[ZS_JOBS];
};
static struct zs_arm arms[ZS_ARMS];
static struct zc_arm reference;
static struct v8_image_c c;
static _Alignas(64) struct {
    uint32_t lo[16];
    uint8_t ref[V8S_MIB];
    uint32_t mid[16];
    uint8_t dst[V8S_MIB];
    uint32_t hi[16];
} ram;
static uint32_t guards[8];
static uint32_t source(unsigned i) { return ZS_BASE+(i%4)*ZS_STEP; }

static void check_pages(bool setup)
{
    for (unsigned i=0;i<8;i++) {
        uint32_t x=v8c_peek(&c,source(i/2)+(i%2 ? ZS_CAP : -4));
        if (setup) guards[i]=x;
        else if (x!=guards[i]) v8c_retain(&c,284);
    }
}

/* At boot timing only. The last negative observation starts the lower
 * bound and the first positive observation ends the upper bound. */
static void observe(struct zs_arm *a,unsigned target,bool drain)
{
    uint32_t begin=v8c_clock(), posted=a->r.posted;
    for (;;) {
        uint32_t t=v8c_clock(),raw=v8c_peek(&c,V8C_LIST),end=v8c_clock();
        uint32_t head=(raw>>16)&63u;
        if ((raw&~0x0f3f8000u)!=(ZS_ECHO|posted) || head<a->head || head>posted ||
            sc64aux_pi_reset_count()!=c.epoch || end-begin>TICKS_FROM_MS(1000))
            v8c_retain(&c,285);
        while (a->head<head) a->job[a->head++].seen=end-a->origin;
        for (unsigned k=head;k<posted;k++) a->job[k].low=t-a->origin;
        a->r.last=raw;
        if (drain ? raw==(ZS_ECHO|(posted<<16)|posted) : head>=target) break;
    }
    a->wait+=v8c_clock()-begin;
}

static void post(struct zs_arm *a,unsigned i)
{
    struct zs_job *j=&a->job[i];
    unsigned addr=V8S_RING+i*16, lba=V8C_FIRST+i*64;
    if (a->r.posted!=i || !v8c_admitted(lba,a->n) || a->n>56) v8c_retain(&c,286);
    j->start=v8c_clock()-a->origin;
    v8c_poke(&c,addr,((a->n-1)<<4)|5u);
    v8c_poke(&c,addr+4,source(i)-0x10000000u);
    v8c_poke(&c,addr+8,a->n*512);
    v8c_poke(&c,addr+12,i*64+V8C_FIRST);
    v8c_poke(&c,V8S_TAIL,++a->r.posted);
    j->posted=v8c_clock()-a->origin;
    j->low=j->posted;
    ++c.stages;
}

static void consume(struct zs_arm *a,unsigned i)
{
    struct zs_job *j=&a->job[i];
    observe(a,i+1,false);
    j->before=a->r.last;
    uint32_t cache=c.cache_ticks,arm=c.arm_ticks,pi=c.pi_ticks;
    uint32_t ack=c.join_ticks,restore=c.restore_ticks;
    v8s_read_page(&c,ram.dst+i*ZC_BYTES,&a->r,source(i),a->n*512);
    j->done=v8c_clock()-a->origin;
    j->cache=(uint32_t)c.cache_ticks-cache;
    j->arm=(uint32_t)c.arm_ticks-arm;
    j->pi=(uint32_t)c.pi_ticks-pi;
    j->ack=(uint32_t)c.join_ticks-ack;
    j->restore=(uint32_t)c.restore_ticks-restore;
    observe(a,i+1,false);
    j->after=a->r.last;
}

static int measure(struct zs_arm *a,unsigned n,unsigned policy)
{
    a->n=n;
    a->policy=policy;
    for (unsigned i=0;i<ZS_JOBS;i++)
        for (unsigned b=i*ZC_BYTES;b<i*ZC_BYTES+n*512;b++) ram.dst[b]=ram.ref[b]^255;
    uint32_t begin=v8c_clock();
    if ((v8c_peek(&c,V8C_MODE)>>16)!=0x5b00 ||
        (v8c_peek(&c,V8C_LIST)&(V8S_ON|V8S_BUSY|V8S_STATE|V8S_RATE)))
        v8c_retain(&c,287);
    v8c_poke(&c,V8C_MODE,0x53430006u);
    v8s_check(&c);
    check_pages(false);
    v8c_poke(&c,V8C_LIST,ZS_FAST);
    a->r.echo=v8c_peek(&c,V8C_LIST);
    if (a->r.echo!=ZS_ECHO || sc64aux_pi_reset_count()!=c.epoch) v8c_retain(&c,287);
    unsigned width=policy==SINGLE ? 1 : 4;
    a->origin=v8c_clock();
    for (unsigned i=0;i<ZS_JOBS;i+=width) {
        if (policy==AHEAD) {
            post(a,i);
            for (unsigned k=i;k<i+width;k++) {
                observe(a,k+1,false);
                if (k+1<i+width) post(a,k+1);
                consume(a,k);
            }
            continue;
        }
        for (unsigned k=i;k<i+width;k++) post(a,k);
        if (policy==DRAIN) observe(a,i+width,true);
        for (unsigned k=i;k<i+width;k++) consume(a,k);
    }
    observe(a,ZS_JOBS,true);
    a->wall=v8c_clock()-a->origin;
    v8c_poke(&c,V8C_LIST,0);
    uint32_t off=v8c_clock();
    do {
        a->r.off=v8c_peek(&c,V8C_LIST);
        if (v8c_clock()-off>TICKS_FROM_MS(1500)) v8c_retain(&c,288);
    } while (a->r.off&(V8S_ON|V8S_BUSY|V8S_STATE|V8S_RATE));
    uint32_t settle=v8c_clock();
    while (v8c_clock()-settle<TICKS_FROM_MS(5)) {}
    a->settle=v8c_clock()-settle;
    if (a->r.off!=((ZS_JOBS<<16)|ZS_JOBS) || v8c_peek(&c,V8C_LIST)!=a->r.off)
        v8c_retain(&c,288);
    v8s_check(&c);
    check_pages(false);
    v8c_poke(&c,V8C_MODE,0x53430000u);
    if ((v8c_peek(&c,V8C_MODE)>>16)!=0x5b00 || sc64aux_pi_reset_count()!=c.epoch)
        v8c_retain(&c,288);
    a->total=v8c_clock()-begin;
    for (unsigned i=0;i<ZS_JOBS;i++)
        for (unsigned b=i*ZC_BYTES;b<i*ZC_BYTES+n*512;b++)
            a->r.mismatch_bytes+=ram.dst[b]!=ram.ref[b];
    return a->r.mismatch_bytes ? -1 : 0;
}

static int run(void)
{
    if (v8_image_c_begin(&c)) return -1;
    if ((*SP_STATUS&13u)!=1u) v8c_retain(&c,289);
    for (unsigned i=0;i<V8S_JOBS;i++)
        if (v8_image_c_read_sectors(&c,V8C_FIRST+i*128,128,ram.ref+i*V8S_BYTES)) return -1;
    check_pages(true);
    for (unsigned i=0;i<ZS_ARMS;i++)
        if (measure(&arms[i],sizes[i/4],(i+i/4)%4)) return -1;
    /* Only after all rolling pages have been released. */
    uint32_t old[4];
    zc_guards(&c,old,true);
    return zc_pass(&c,old,ram.ref,ram.dst,&reference,true,false);
}

static void report(void)
{
    debugf("TBZS,MEDIA,build=tbzs29,lba=%u,sectors=2048,hz=%u,flags=%u,c1=%u,init=%u,after=%u\n",
        V8C_FIRST,(unsigned)TICKS_PER_SECOND,(unsigned)c.flags,(unsigned)c.cfg_before,
        (unsigned)c.cfg_init,(unsigned)c.cfg_end);
    for (unsigned i=0;i<ZS_ARMS;i++) {
        struct zs_arm *a=&arms[i];
        debugf("TBZS,ARM,i=%u,n=%u,policy=%u,echo=%08x,last=%08x,off=%08x,diff=%u,wait=%u,wall=%u,settle=%u,total=%u\n",
            i,a->n,a->policy,(unsigned)a->r.echo,(unsigned)a->r.last,(unsigned)a->r.off,(unsigned)a->r.mismatch_bytes,
            a->wait,a->wall,a->settle,a->total);
        for (unsigned k=0;k<ZS_JOBS;k++) {
            struct zs_job *j=&a->job[k];
            debugf("TBZS,JOB,i=%u,k=%u,start=%u,post=%u,low=%u,seen=%u,pre=%08x,after=%08x,cache=%u,arm=%u,pi=%u,ack=%u,restore=%u,done=%u\n",
                i,k,j->start,j->posted,j->low,j->seen,j->before,j->after,j->cache,j->arm,
                j->pi,j->ack,j->restore,j->done);
        }
    }
    debugf("TBZS,REF,n=64,jobs=%u,echo=%08x,last=%08x,off=%08x,diff=%u,wait=%llu,pi=%llu,wall=%u,settle=%u,total=%u\n",
        (unsigned)reference.r.compared,(unsigned)reference.r.echo,(unsigned)reference.r.last,(unsigned)reference.r.off,
        (unsigned)reference.r.mismatch_bytes,(unsigned long long)(unsigned)reference.r.sd_ticks,
        (unsigned long long)(unsigned)reference.r.pi_ticks,(unsigned)reference.wall,(unsigned)reference.settle,(unsigned)reference.total);
}

#define NAME "tinybrain_sd_sizes"
#define BUILD "tbzs29"
int main(void)
{
    t64_crash_recovery_install();
    t64_status_init(NAME,BUILD);
    if (!sc64aux_ready()) {
        debug_init_isviewer();
        debugf("TBZS,NO_CART,issued=0\n");
        for (;;) { sc64aux_poll(); wait_ms(1); }
    }
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="SD sizes"});
    uint32_t seen=sc64aux_irq_count();
    debugf("TBZS,READY,aux=54425a53\n");
    for (;;) {
        uint32_t now=sc64aux_irq_count();
        if (now!=seen) {
            uint32_t message=sc64aux_last_message();
            if (sc64aux_irq_count()==now) {
                if (message==ZS_AUX) break;
                seen=now;
            }
        }
        wait_ms(1);
    }
    debugf("TBZS,START,aux=54425a53\n");
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    for (unsigned i=0;i<16;i++) ram.lo[i]=ram.mid[i]=ram.hi[i]=0xa5a5a5a5u;
    int rc=run();
    if ((*SP_STATUS&13u)!=1u) v8c_retain(&c,289);
    int finish=v8_image_c_finish(&c);
    if (!c.quiesced || c.active || c.acquired) v8c_retain(&c,290);
    unsigned intact=1,aux=sc64aux_ready(),boot=v8c_tuple();
    for (unsigned i=0;i<16;i++)
        if (ram.lo[i]!=0xa5a5a5a5u || ram.mid[i]!=0xa5a5a5a5u || ram.hi[i]!=0xa5a5a5a5u) intact=0;
    bool ok=!rc && !finish && intact && aux && boot==V8C_BOOT && c.calls==304 && c.sectors==10240;
    if (ok) report();
    debugf("TBZS,STATE,calls=%u,stages=%u,arms=%u,restores=%u,sectors=%u,boot=%08x,guards=%u,aux=%u,error=%u\n",
        (unsigned)c.calls,(unsigned)c.stages,(unsigned)c.armed,(unsigned)c.restored,(unsigned)c.sectors,boot,intact,aux,(unsigned)c.failure);
    if (ok) debugf("TBZS,END,phase=4,drain=1,release=1\n");
    else debugf("TBZS,FAIL,error=%u\n",(unsigned)c.failure);
    t64_status_idle(NULL,NAME,BUILD,ok?"DONE":"FAILED");
    for (;;) { sc64aux_poll(); wait_ms(1); }
}
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
