/* b18 native arithmetic, ordinary SD staging and PWD0. No SDK SD mount. */
#include <libdragon.h>
#include <rsp.h>
#include "sc64aux.h"
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "tinybrain.h"
#include "v8_staged_file.h"
#include "v8_image_c.h"

#ifdef TB_PACKED_EXECUTOR
#define TAG "TBMG"
#define TARGET "tinybrain_staged_mixed"
#define BUILD "tbmg28"
#elif defined(TB_NATIVE_DIRECT)
#ifdef V8C_WHOLE_NATIVE
#define TAG "TBNW"
#define TARGET "tinybrain_staged_whole"
#define BUILD "tbnw28"
_Static_assert(V8C_MAX==205,"whole callback capacity");
#else
#define TAG "TBND"
#define TARGET "tinybrain_staged_direct"
#define BUILD "tbnd28"
#endif
extern void *tbnd_buffer(size_t *);
static uint64_t landed;
static unsigned direct_calls;
static void account_direct(void *context,void *dst,size_t bytes)
{
    (void)context;
    (void)dst;
    landed+=bytes;
    ++direct_calls;
    (void)get_ticks();
}
#else
#define TAG "TBNV"
#define TARGET "tinybrain_staged_native"
#define BUILD "tbnv28"
#endif
static const int prompt[]={
    31899,4,25,3276,692,272,22436,17436,859,276,2529,764,272,
    16345,304,18330,2929,31957,25,7,25,5,25
};
_Static_assert(sizeof prompt/sizeof prompt[0]==23,"b18 prompt");
static _Alignas(64) struct {
    uint32_t lo[16];
    uint8_t payload[V8C_MAX*512];
    uint32_t hi[16];
} scratch;
static struct v8_image_c controller;
static const struct v8_staged_extent allocation={0,15668224,467552};
static uint64_t copied;
static unsigned copies;

static void account_copy(void *context,size_t bytes)
{
    (void)context;
    copied+=bytes;
    ++copies;
    (void)get_ticks(); /* Extend Count during long prefill. */
}
static const struct v8_staged_file file={
    .file_bytes=TB_GGUF_BYTES, .extents=&allocation, .extent_count=1,
    .scratch=scratch.payload, .scratch_bytes=sizeof scratch.payload, .max_sectors=V8C_MAX,
    .context=&controller, .read_sectors=v8_image_c_read_sectors, .copied=account_copy
};
#ifdef TB_PACKED_EXECUTOR
#include "mixed.inc"
#endif
typedef struct {
    uint64_t tick, bytes;
    unsigned count;
#ifdef TB_NATIVE_DIRECT
    uint64_t landed;
    unsigned directs;
#endif
    struct v8_image_c c;
} counter;
static counter mark[4];

static void sample(unsigned i)
{
    mark[i]=(counter){.tick=get_ticks(), .bytes=copied, .count=copies, .c=controller};
#ifdef TB_PACKED_EXECUTOR
    snap[i]=current;
#endif
#ifdef TB_NATIVE_DIRECT
    mark[i].landed=landed;
    mark[i].directs=direct_calls;
#endif
}
#define DELTA(field) ((unsigned long long)(b->c.field-a->c.field))
static void report(unsigned i)
{
    const counter *a=mark+i,*b=a+1;
    debugf(TAG ",PHASE,i=%u,ticks=%llu,calls=%u,sectors=%u,copies=%u,bytes=%llu\n",i,
        (unsigned long long)(b->tick-a->tick),(unsigned)(b->c.calls-a->c.calls),(unsigned)(b->c.sectors-a->c.sectors),
        b->count-a->count,(unsigned long long)(b->bytes-a->bytes));
#ifdef TB_NATIVE_DIRECT
    debugf(TAG ",DIRECT,i=%u,calls=%u,bytes=%llu\n",i,b->directs-a->directs,
           (unsigned long long)(b->landed-a->landed));
#endif
    debugf(TAG ",RAIL,i=%u,select=%llu,sd=%llu,cache=%llu,arm=%llu,pi=%llu,join=%llu,restore=%llu\n",
        i,DELTA(select_ticks),DELTA(sd_ticks),DELTA(cache_ticks),DELTA(arm_ticks),
        DELTA(pi_ticks),DELTA(join_ticks),DELTA(restore_ticks));
#ifdef TB_PACKED_EXECUTOR
    report_mixed(i);
#endif
}
int main(void)
{
    t64_crash_recovery_install();
    t64_status_init(TARGET,BUILD);
    debug_init_isviewer();
    debug_init_usblog();
    if (!sc64aux_ready()) {
        debugf(TAG ",NO_CART,issued=0\n");
        for (;;) { sc64aux_poll(); wait_ms(1); }
    }
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    t64_status_update(&(t64_status_data){.phase="Native b18"});
    for (unsigned j=0;j<16;++j) scratch.lo[j]=scratch.hi[j]=0xa5a5a5a5u;
    int first=-1, next=-1;
    unsigned bad=0;
    bool bound=false;
    uint64_t begin=get_ticks();
    if (v8_image_c_begin(&controller)) bad=1;
#ifdef TB_PACKED_EXECUTOR
    packed=file;
    packed.file_bytes=PACKED_SIZE;
    packed.extents=&packed_span;
    if (!bad && !(bound=v8_staged_bind_pair(&file,&packed)==0)) bad=2;
    if (!bad && configure_mixed()) bad=9;
#elif defined(TB_NATIVE_DIRECT)
    struct v8_staged_grant grant={.direct_ready=account_direct};
    grant.base=tbnd_buffer(&grant.bytes);
    if (!bad && !(bound=v8_staged_bind_direct(&file,&grant)==0)) bad=2;
#else
    if (!bad && !(bound=v8_staged_bind(&file)==0)) bad=2;
#endif
    sample(0);
    if (!bad && tb_init(v8_staged_read_at)) bad=3;
    if (!bad) tb_reset();
    sample(1);
    if (!bad) {
        first=tb_prompt_step(prompt,23);
        if (first<0 || first>=TB_VOCAB) bad=4;
    }
    sample(2);
    if (!bad) {
        next=tb_step(first);
        if (next<0 || next>=TB_VOCAB) bad=5;
    }
    sample(3);
#ifdef TB_PACKED_EXECUTOR
    if (!bad && (current.calls!=24 || current.batches!=current.drains ||
                 current.reads!=16*current.batches || current.projects!=(254+12)*4*16)) bad=10;
#endif
    if ((*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))!=SP_STATUS_HALTED)
        v8c_retain(&controller,114);
    if (v8_image_c_finish(&controller) && !bad) bad=6;
    if (!controller.quiesced) v8c_retain(&controller,115);
    if (bound && v8_staged_unbind(controller.quiesced)) bad=7;
    for (unsigned j=0;j<16;++j)
        if (scratch.lo[j]!=0xa5a5a5a5u || scratch.hi[j]!=0xa5a5a5a5u) bad=8;
    uint64_t finish=get_ticks();
    debugf(TAG ",MEDIA,build=" BUILD ",lba=%u,n=%u,size=%u,flags=%u,c1=%u,init=%u,after=%u,aux=%u\n",
        V8C_FIRST,V8C_COUNT,TB_GGUF_BYTES,(unsigned)controller.flags,(unsigned)controller.cfg_before,
        (unsigned)controller.cfg_init,(unsigned)controller.cfg_end,(unsigned)sc64aux_ready());
#ifdef TB_PACKED_EXECUTOR
    debugf("TBMG,PACK,lba=%u,n=%u,size=%u,paired=1\n",
        (unsigned)packed_span.lba,(unsigned)packed_span.sectors,PACKED_SIZE);
#endif
    for (unsigned j=0;j<3;++j) report(j);
    debugf(TAG ",IDS,prefill=%d,input=%d,next=%d,setup=%llu,finish=%llu,total=%llu\n",first,first,next,
        (unsigned long long)(mark[0].tick-begin),(unsigned long long)(finish-mark[3].tick),
        (unsigned long long)(finish-begin));
    debugf(TAG ",STATE,calls=%u,stages=%u,arms=%u,restores=%u,mode=0x%08x,boot=0x%08x,quiesced=%u,error=%u\n",
        (unsigned)controller.calls,(unsigned)controller.stages,(unsigned)controller.armed,
        (unsigned)controller.restored,(unsigned)controller.last_mode,
        (unsigned)v8c_tuple(),(unsigned)controller.quiesced,(unsigned)controller.failure);
    if (bad) debugf(TAG ",FAIL,reason=%u,raw=%u\n",bad,(unsigned)controller.last_pi);
    else debugf(TAG ",END,prompt=23,steps=1,bad=0,drain=1,release=1\n");
    t64_status_idle(NULL,TARGET,BUILD,bad?"FAILED":"DONE");
    for (;;) { sc64aux_poll(); wait_ms(1); }
}
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
