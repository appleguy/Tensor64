/* One L1 E2 gate/up batch. Each clock in a BAND row is relative to the
 * same arm start. An issue-to-idle interval can contain a whole projection. */
#ifndef EL_MODEL
#include <libdragon.h>
#include <rsp.h>
#include <string.h>
#include "sc64aux.h"
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "../tinybrain_packed_kernels/packed_kernels.h"
#include "v8_image_c.h"
#endif
#ifdef EL_ROLL
#define TAG "TBW4"
#define TARGET "tinybrain_expert_roll"
#define BUILD "tbw429"
#elif defined(EL_WRAP)
#define TAG "TBW8"
#define TARGET "tinybrain_expert_wrap"
#define BUILD "tbw829"
#else
#define TAG "TBEL"
#define TARGET "tinybrain_expert_list"
#define BUILD "tbel29"
#endif
static struct v8_image_c controller;
static bool flying;
static inline bool v8c_hp_pending(void) { return flying; }
#include "v8_image_c_ahead.h"
#include "v8_image_c_pages.h"
static const struct { unsigned lba[3],down; } rx_map[12]={EL_MAP};
static const unsigned rx_layer=1,rx_batch[1]={2};
static unsigned rx_next;
static struct { unsigned phase; } rh;
#include "resident_follow.inc"

static const unsigned expected[1024]={EL_EXPECTED};
static _Alignas(64) struct el_buffer {
    unsigned lo[16];
    uint8_t data[FC_BYTES];
    unsigned hi[16];
} landing[2];
static _Alignas(64) float vector_in[768], output[FC_JOBS][64];
static struct tb_pk_input prepared;
static struct tb_pk_sp sp;
#ifdef EL_WRAP
static const unsigned arms[]={2,2};
#else
static const unsigned arms[]={0,1,2,2,1,0};
#endif
enum { TRIALS=sizeof arms/sizeof *arms };
struct el_band {
    unsigned start,ready,post,clean,issue,claim,idle,restored,enter,leave;
    unsigned head,slot,early,busy;
#ifdef EL_WRAP
    unsigned raw,drained;
#endif
};
static struct el_run {
    struct el_band band[FC_JOBS];
    unsigned setup,drain,wall,checked,bad;
} runs[TRIALS];
static unsigned origin;
static unsigned now(void) { return v8c_clock()-origin; }
static unsigned band_lba(unsigned j)
{
#ifdef EL_ROLL
    j=(j&~3u)+2*(j&1)+((j>>1)&1);
#endif
    return rx_map[1].lba[j&1]+(16+fc_packet(j)/2)*56;
}
static unsigned key(unsigned j) { return 0x01010200u+j; }
static bool joined(void)
{
    return (*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))==SP_STATUS_HALTED;
}
static void launch(struct el_run *r,unsigned arm,unsigned j,bool early)
{
    struct v8_image_c *c=&controller;
    struct el_band *p=&r->band[j];
    if (flying || !joined() || p->issue || c->epoch!=sc64aux_pi_reset_count())
        v8c_retain(c,161);
    p->start=now();
    unsigned addr,lba=band_lba(j);
    if (arm) {
        rx_next=j;
        uint32_t selected;
        addr=fc_read(c,lba,&selected);
        p->head=fc.head;
    } else {
        v8c_pages_ready(c,key(j),lba,56,j&1);
    }
    p->ready=now();
    if (!arm) {
        if (j<15) v8c_pages_submit(c,key(j+1),band_lba(j+1),56,(j+1)&1);
        addr=v8c_pages_claim(c,key(j),lba,56);
    }
    p->post=now();
    p->slot=arm==2 ? j&1 : 0;
    p->early=early;
    void *dst=landing[p->slot].data;
    if (!v8c_landing(dst,FC_BYTES)) v8c_retain(c,162);
    data_cache_writeback_invalidate_all();
    p->clean=now();
    if (!arm) v8c_poke(c,V8C_MODE,0x53430006);
    else {
        fc_observe(c,fc.head,false);
        p->head=fc.head;
#ifdef EL_WRAP
        p->raw=fc_raw;
        p->drained=fc_drained;
#endif
    }
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b06 || c->epoch!=sc64aux_pi_reset_count())
        v8c_retain(c,163);
    ++c->armed;
    flying=true;
    v8c_tune(V8C_PWD0);
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,164);
    v8c_idle(c);
    p->issue=now();
    dma_read_raw_async(dst,addr,FC_BYTES);
    if ((*PI_STATUS&5)!=1) v8c_retain(c,165);
}
static void claim(struct el_run *r,unsigned arm,unsigned j)
{
    struct el_band *p=&r->band[j];
    struct v8_image_c *c=&controller;
    if (!flying || !p->issue || p->claim) v8c_retain(c,166);
    p->claim=now();
    p->busy=*PI_STATUS&1;
    v8c_idle(c);
    p->idle=now();
    *PI_STATUS=2;
    MEMORY_BARRIER();
    v8c_idle(c);
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,167);
    v8c_tune(V8C_BOOT);
    if (v8c_tuple()!=V8C_BOOT) v8c_retain(c,168);
    c->last_mode=v8c_peek(c,V8C_MODE);
    if (c->last_mode>>16!=0x5b06 || c->epoch!=sc64aux_pi_reset_count())
        v8c_retain(c,169);
    if (!arm) {
        v8c_poke(c,V8C_MODE,0x53430000);
        if (v8c_peek(c,V8C_MODE)>>16!=0x5b00) v8c_retain(c,170);
    } else {
        fc_observe(c,fc.head,false);
        ++c->stages;
    }
    ++c->calls; ++c->restored;
    c->sectors+=56;
    flying=false;
    if (!arm) v8c_pages_join(c,key(j));
    p->restored=now();
}

extern bool __real_tb_pk_project(struct tb_pk_sp *,const struct tb_pk_input *,
                                 const void *,size_t,unsigned,float *);
extern bool __real_tb_pk_drain(struct tb_pk_sp *);
static unsigned trial(unsigned i)
{
    struct v8_image_c *c=&controller;
    struct el_run *r=&runs[i];
    unsigned arm=arms[i];
#ifdef EL_WRAP
    continuation=i==1;
#endif
    rh.phase=0;
    memset(&fc_stat[0],0,sizeof fc_stat[0]);
    memset(landing,0xa5,sizeof landing);
    memset(output,0xff,sizeof output);
    origin=v8c_clock();
    if (!tb_pk_prepare(&prepared,TB_PK_Q4,vector_in,768)) v8c_retain(c,171);
    if (!arm) {
        v8c_pages_begin(c);
        v8c_pages_submit(c,key(0),band_lba(0),56,0);
    }
    r->setup=now();
    for (unsigned j=0;j<FC_JOBS;++j) {
        struct el_band *p=&r->band[j];
        if (!flying) launch(r,arm,j,false);
        claim(r,arm,j);
        /* Keep the quartet through the final fold. Avoid blocking a
         * ready consumer on an unreleased successor. Test both arms. */
#ifdef EL_ROLL
        /* The cart page and RDRAM landing have different last uses. */
        if (j+4<FC_JOBS) fc_publish(c,j+1);
        if (j+1<FC_JOBS) {
            unsigned n=j+1,d=n;
#else
        if (arm && (j&3)!=3) {
            unsigned n=j+1,d=(n&~3u)+2*(n&1)+((n>>1)&1);
#endif
            fc_observe(c,fc.head,false);
            if (arm==2 && fc.head>=d+1) launch(r,arm,n,true);
        }
        p->enter=now();
        bool ok=__real_tb_pk_project(&sp,&prepared,landing[p->slot].data,28416,64,output[j]);
        p->leave=now();
        if (!ok || !joined()) v8c_retain(c,172);
        if (!arm) v8c_pages_release(c,key(j));
    }
    if (flying || !__real_tb_pk_drain(&sp) || !joined() || sp.failed || sp.loaded)
        v8c_retain(c,173);
    r->drain=now();
    if (arm) fc_close(c,&fc_stat[0]);
    else v8c_pages_finish(c);
    r->wall=now();
    for (unsigned j=0;j<2;j++) for (unsigned k=0;k<16;k++)
        if (landing[j].lo[k]!=0xa5a5a5a5u || landing[j].hi[k]!=0xa5a5a5a5u)
            v8c_retain(c,174);
    for (unsigned j=0;j<FC_JOBS;j++) for (unsigned k=0;k<64;k++) {
        unsigned word;
        memcpy(&word,&output[j][k],4);
        unsigned index=j;
#ifdef EL_ROLL
        index=(j&~3u)+2*(j&1)+((j>>1)&1);
#endif
        r->bad+=word!=expected[64*fc_packet(index)+k];
    }
    r->checked=now();
    return r->bad;
}

EL_STARTUP
static struct fc_totals lists[TRIALS];
static void report(unsigned i)
{
#ifdef EL_ROLL
    continuation=i==1;
#endif
    struct el_run *r=&runs[i];
    struct fc_totals *m=&lists[i];
    debugf(TAG ",RUN,i=%u,arm=%u,setup=%u,drain=%u,wall=%u,checked=%u,bad=%u\n",
           i,arms[i],r->setup,r->drain,r->wall,r->checked,r->bad);
    debugf(TAG ",LIST,i=%u,posted=%u,joined=%u,hints=%u,closed=%u,setup=%u,publish=%u,wait=%u,off=%u,settle=%u,close=%u\n",
           i,m->posted,m->joined,m->hints,m->closed,(unsigned)m->setup,(unsigned)m->publish,
           (unsigned)m->wait,(unsigned)m->off,(unsigned)m->settle,(unsigned)m->close);
    for (unsigned j=0;j<FC_JOBS;j++) {
        struct el_band *p=&r->band[j];
#ifdef EL_ROLL
        debugf(TAG ",ROLL,i=%u,j=%u,seq=%u,slot=%u,raw=%u,before=%u,post=%u,cart=%u\n",
               i,j,j,j&63u,p->raw,p->drained,(j+4<FC_JOBS ? j+4 : FC_JOBS)&63u,fc_cart(j));
#elif defined(EL_WRAP)
        unsigned d=(j&~3u)+2*(j&1)+((j>>1)&1);
        debugf(TAG ",RING,i=%u,j=%u,seq=%u,slot=%u,raw=%u,drained=%u,post=%u\n",
               i,j,d,d&63u,p->raw,p->drained,((j&~3u)+4)&63u);
#endif
        debugf(TAG ",BAND,i=%u,j=%u,lba=%u,slot=%u,early=%u,head=%u,busy=%u,start=%u,ready=%u,post=%u,clean=%u,issue=%u,claim=%u,idle=%u,restored=%u,enter=%u,leave=%u\n",
               i,j,band_lba(j),p->slot,p->early,p->head,p->busy,p->start,p->ready,p->post,
               p->clean,p->issue,p->claim,p->idle,p->restored,p->enter,p->leave);
    }
}
#ifndef EL_MODEL
int main(void)
{
    struct v8_image_c *c=&controller;
    t64_crash_recovery_install();
    t64_status_init(TARGET,BUILD);
    debug_init_usblog();
    if (!sc64aux_ready()) {
        debugf(TAG ",NO_CART,issued=0\n");
        for (;;) { sc64aux_poll(); wait_ms(1); }
    }
    tbrg_wait_start();
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    for (unsigned i=0;i<768;i++) vector_in[i]=i%256 ? (int)((73*i+19)%253)-126 : -127;
    unsigned begin=v8c_clock(),bad=v8_image_c_begin(c)!=0;
    unsigned setup=v8c_clock()-begin;
    for (unsigned i=0;!bad && i<TRIALS;i++) {
        bad=trial(i);
        lists[i]=fc_stat[0];
    }
    unsigned finish=v8c_clock();
    if (fc.active || flying || v8c_pages.owner || !joined()) v8c_retain(c,175);
    if (v8_image_c_finish(c)) bad=1;
    if (!c->quiesced) v8c_retain(c,176);
    unsigned end=v8c_clock();
    if (!sc64aux_ready()) bad=1;
    if (bad) debugf(TAG ",FAIL,reason=%u,error=%u\n",bad,(unsigned)c->failure);
    else {
        debugf(TAG ",MEDIA,build=" BUILD ",lba=%u,flags=%u,c1=%u,init=%u,after=%u,setup=%u,finish=%u,total=%u\n",
               V8C_PACKED_FIRST,(unsigned)c->flags,(unsigned)c->cfg_before,(unsigned)c->cfg_init,
               (unsigned)c->cfg_end,setup,end-finish,end-begin);
        for (unsigned i=0;i<TRIALS;i++) report(i);
        debugf(TAG ",STATE,calls=%u,stages=%u,arms=%u,restores=%u,sectors=%u,boot=%u,aux=1\n",
               (unsigned)c->calls,(unsigned)c->stages,(unsigned)c->armed,(unsigned)c->restored,
               (unsigned)c->sectors,(unsigned)v8c_tuple());
        debugf(TAG ",END,runs=%u,words=%u,bad=0,drain=1,release=1\n",
               (unsigned)TRIALS,(unsigned)(TRIALS*FC_JOBS*64));
    }
    t64_status_idle(NULL,TARGET,BUILD,bad?"FAILED":"DONE");
    for (;;) { sc64aux_poll(); wait_ms(1); }
}
#endif

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
