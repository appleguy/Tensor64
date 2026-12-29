/* Four distinct signed-half packets, two exclusive ping-pong landings.
 * Keep all computation, including the last ordered fold, on the PI payload. */
#include <rsp.h>
enum { TIMED_CASES=4, N=4, CAP=65520 };
static unsigned used,boot_tuple;
static _Alignas(64) struct {
    uint32_t low[16];
    uint8_t data[CAP];
    uint32_t high[16];
} slots[2];
static _Alignas(64) struct {
    uint32_t low[4];
    float out[104];
    uint32_t high[4];
} outputs[N];
static float oracle_rows[N][104];
static bool irq_saved, irq_enabled;
typedef struct {
    unsigned prep,issue,post,first,last,idle,join,enter,leave,release,polls,raw,final;
} band_time;
static struct {
    band_time t[N];
    unsigned drain,end;
} runs[TIMED_CASES];

static unsigned bytes(unsigned i) { return descriptor(i).rows*630; }
/* n64tool aligns relative to the end of the 4 KiB IPL3 area. */
static unsigned source(unsigned i) { return 0x10081000u+i*CAP; }
static bool piped(unsigned k) { return k==1 || k==2; }

static void restore_pi(void)
{
    if (irq_saved) set_PI_interrupt(irq_enabled);
    irq_saved=false;
}

static void emit(void)
{
    for (unsigned k=0;k<used;++k) {
        debugf("TBPD,RUN,k=%u,pipe=%u,drain=%u,end=%u\n",k,(unsigned)piped(k),runs[k].drain,runs[k].end);
        for (unsigned i=0;i<N;++i) {
            band_time *t=&runs[k].t[i];
            debugf("TBPD,BAND,k=%u,i=%u,src=0x%08x,dst=0x%08x,n=%u,prep=%u,issue=%u,post=%u,first=%u,last=%u,idle=%u,join=%u,enter=%u,leave=%u,release=%u,polls=%u,raw=%u,final=%u\n",
                k,i,source(i),(unsigned)PhysicalAddr(slots[i&1].data),bytes(i),t->prep,t->issue,t->post,
                t->first,t->last,t->idle,t->join,t->enter,t->leave,t->release,t->polls,t->raw,t->final);
        }
    }
}

/* FINISH */

static void observe(band_time *t,unsigned start)
{
    const unsigned lo=tbpt_count()-start;
    unsigned raw=*PI_STATUS;
    const unsigned hi=tbpt_count()-start;
    if (!t->polls++) {
        t->first=hi;
        t->raw=raw;
    }
    if ((raw&4u) || hi-t->post > TICKS_FROM_MS(250)) finish_guest(1);
    if (raw&1u) t->last=lo;
    if (!(raw&3u)) {
        t->idle=hi;
        t->final=raw;
    }
}

static void post(unsigned i,band_time *t,unsigned start)
{
    uint8_t *data=slots[i&1].data;
    t->prep=tbpt_count()-start;
    data_cache_hit_writeback_invalidate(data,bytes(i));
    t->issue=tbpt_count()-start;
    dma_read_raw_async(data,source(i),bytes(i));
    t->post=tbpt_count()-start;
    observe(t,start);
    if (!(t->raw&1u)) finish_guest(1);
}

static void join(band_time *t,unsigned start)
{
    while (!t->idle) observe(t,start);
    *PI_STATUS=2;
    MEMORY_BARRIER();
    t->join=tbpt_count()-start;
}

static void setup(void)
{
    for (unsigned i=0;i<N;++i) {
        shape p=descriptor(i);
        const uint8_t *packet=produce(i);
        reference(p);
        /* FOLD */
        memcpy(oracle_rows[i],expected,p.rows*sizeof(float));
        /* Untimed full ROM byte audit against the guest's native-row producer. */
        if (*PI_STATUS&7u) finish_guest(1);
        band_time audit={0};
        unsigned start=tbpt_count();
        post(i,&audit,start);
        join(&audit,start);
        if ((*PI_STATUS&7u) || memcmp(packet,slots[i&1].data,bytes(i))) finish_guest(1);
    }
    if (!tb_pk_prepare(&prepared,TB_PK_Q6_HALF,inputs[0],768)) finish_guest(1);
}

static void trial(unsigned k)
{
    memset(slots,0xa5,sizeof slots);
    memset(outputs,0xa5,sizeof outputs);
    const unsigned resets=sc64aux_pi_reset_count();
    if (sp.loaded || (*PI_STATUS&7u) || timing_tuple()!=boot_tuple) finish_guest(1);
    band_time *t=runs[k].t;
    const bool early=piped(k);
    unsigned start=tbpt_count();
    post(0,t,start);
    for (unsigned i=0;i<N;++i) {
        join(&t[i],start);
        if (early && i+1<N) post(i+1,&t[i+1],start);
        t[i].enter=tbpt_count()-start;
        bool ok=tb_pk_project_q6_strip(&sp,&prepared,slots[i&1].data,bytes(i),
                                       descriptor(i).rows,outputs[i].out);
        t[i].leave=tbpt_count()-start;
        if (!ok || sp.failed ||
            (*SP_STATUS & (SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))!=SP_STATUS_HALTED)
            finish_guest(1);
        t[i].release=tbpt_count()-start;
        if (!early && i+1<N) post(i+1,&t[i+1],start);
    }
    runs[k].drain=tbpt_count()-start;
    if (!tb_pk_drain(&sp)) finish_guest(1);
    runs[k].end=tbpt_count()-start;
    if (resets!=sc64aux_pi_reset_count() || timing_tuple()!=boot_tuple || (*PI_STATUS&7u))
        finish_guest(1);
    for (unsigned i=0;i<N;++i) {
        for (unsigned j=0;j<104;++j)
            if (bits(outputs[i].out[j])!=(j<descriptor(i).rows?bits(oracle_rows[i][j]):0xa5a5a5a5u))
                finish_guest(1);
        for (unsigned j=0;j<4;++j)
            if (outputs[i].low[j]!=0xa5a5a5a5u || outputs[i].high[j]!=0xa5a5a5a5u) finish_guest(1);
    }
    for (unsigned i=0;i<2;++i) {
        for (unsigned j=0;j<16;++j)
            if (slots[i].low[j]!=0xa5a5a5a5u || slots[i].high[j]!=0xa5a5a5a5u) finish_guest(1);
        /* Tail overwrites the start of band 1, with its suffix still intact. */
        const uint8_t *packet=produce(i+2);
        if (memcmp(slots[i].data,packet,bytes(i+2))) finish_guest(1);
        if (i==1 && memcmp(slots[i].data+bytes(3),produce(1)+bytes(3),CAP-bytes(3))) finish_guest(1);
    }
    ++used;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("tinybrain_packed_dependent","tbpd28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Packed dependent"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    boot_tuple=timing_tuple();
    if (boot_tuple!=0x03071240u || (*PI_STATUS&7u)) finish_guest(1);
    irq_enabled=(*(volatile uint32_t *)0xa430000cu & 0x10u)!=0;
    set_PI_interrupt(0);
    irq_saved=true;
    setup();
    for (unsigned k=0;k<TIMED_CASES;++k) trial(k);
    finish_guest(0);
}
