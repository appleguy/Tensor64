/* A single immutable Q4 activation. Host and guest pack exactly the same
 * native rows in either slab-interleaved or independent gate/up packets. */
enum { HALF_BYTES=28416, BOTH=56832, SLAB=9472, PITCH=131072 };
static uint8_t split[BOTH];
static const uint8_t *pack_gate(void)
{
    shape p=shapes[0];
    make_fixture(p);
    repack(p);
    const uint8_t *both=trailers(p,TB_PK_Q4);
    for (unsigned h=0;h<2;++h)
        for (unsigned s=0;s<3;++s)
            memcpy(split+h*HALF_BYTES+s*SLAB,both+(2*s+h)*SLAB,SLAB);
    return both;
}
#ifndef TB_PK_N64_CHECK
int main(void)
{
    static uint8_t image[2*PITCH+56*512];
    memcpy(image,pack_gate(),BOTH);
    memcpy(image+PITCH,split,HALF_BYTES);
    memcpy(image+2*PITCH,split+HALF_BYTES,HALF_BYTES);
    return fwrite(image,1,sizeof image,stdout)!=sizeof image || fflush(stdout)!=0;
}
#else
#include <rsp.h>
#ifdef TB_EARLY_PREPARE
enum { TIMED_CASES=4 };
static unsigned mode(unsigned k) { (void)k; return 3; }
static bool under_pi(unsigned k) { return k==1 || k==2; }
#else
enum { TIMED_CASES=8 };
static unsigned mode(unsigned k) { return k<4?k:7-k; }
#endif
static unsigned used,boot_tuple;
static bool irq_saved,irq_enabled;
static _Alignas(64) struct {
    uint32_t low[16];
    uint8_t data[BOTH];
    uint32_t high[16];
} landing;
static unsigned source(unsigned m,unsigned i) { return 0x10081000u+(m?1+i:0)*PITCH; }
static unsigned bytes(unsigned m) { return m?HALF_BYTES:BOTH; }
/* CLOCKS */
/* TYPES */
typedef struct {
    band_time b[2];
    unsigned prep,ready,drain,end;
#ifdef TB_EARLY_PREPARE
    unsigned begin,done;
#endif
} trial_record;
static trial_record logbook[TIMED_CASES];
/* RESTORE */

static void emit(void)
{
    for (unsigned k=0;k<used;++k) {
        unsigned m=mode(k);
        trial_record *r=&logbook[k];
#ifdef TB_EARLY_PREPARE
        debugf("TBAP,ACT,k=%u,early=%u,begin=%u,done=%u\n",k,(unsigned)under_pi(k),r->begin,r->done);
#endif
        debugf("TBGE,RUN,k=%u,mode=%u,prep=%u,ready=%u,drain=%u,end=%u\n",
            k,m,r->prep,r->ready,r->drain,r->end);
        for (unsigned i=0;i<(m?2u:1u);++i) {
            band_time *b=&r->b[i];
            debugf("TBGE,PART,k=%u,i=%u,src=0x%08x,dst=0x%08x,n=%u,issue=%u,post=%u,first=%u,last=%u,idle=%u,join=%u,enter=%u,leave=%u,release=%u,polls=%u,raw=%u,final=%u\n",
                k,i,source(m,i),(unsigned)PhysicalAddr(landing.data+i*HALF_BYTES),bytes(m),
                b->issue,b->post,b->first,b->last,b->idle,b->join,b->enter,b->leave,b->release,b->polls,b->raw,b->final);
        }
    }
}

/* FINISH */
/* OBSERVE */
/* JOIN */
static void issue(unsigned m,unsigned i,band_time *b,unsigned start)
{
    b->issue=tbpt_count()-start;
    dma_read_raw_async(landing.data+i*HALF_BYTES,source(m,i),bytes(m));
    b->post=tbpt_count()-start;
    observe(b,start);
    if (!(b->raw&1u)) finish_guest(1);
}

static void consume(unsigned m,unsigned i,band_time *b,unsigned start)
{
    b->enter=tbpt_count()-start;
    bool ok=tb_pk_project(&sp,&prepared,landing.data+i*HALF_BYTES,bytes(m),
                          m?64:128,result.output+i*64);
    b->leave=tbpt_count()-start;
    if (!ok || sp.failed || (*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))
            !=SP_STATUS_HALTED) finish_guest(1);
    b->release=tbpt_count()-start;
}

#ifdef TB_EARLY_PREPARE
static void activate(trial_record *r,unsigned start)
{
    r->begin=tbpt_count()-start;
    if (!tb_pk_prepare(&prepared,TB_PK_Q4,inputs[0],768)) finish_guest(1);
    r->done=tbpt_count()-start;
}
#endif

static void trial(unsigned k,const uint8_t *both)
{
    const unsigned m=mode(k);
    trial_record *r=&logbook[k];
    band_time *b=r->b;
    memset(&landing,0xa5,sizeof landing);
    memset(&result,0xa5,sizeof result);
    const unsigned resets=sc64aux_pi_reset_count();
    if (sp.loaded || (*PI_STATUS&7u) || timing_tuple()!=boot_tuple) finish_guest(1);
    unsigned start=tbpt_count();
    r->prep=tbpt_count()-start;
    data_cache_hit_writeback_invalidate(landing.data,BOTH);
    r->ready=tbpt_count()-start;
#ifdef TB_EARLY_PREPARE
    if (!under_pi(k)) activate(r,start);
#endif
    issue(m,0,b,start);
#ifdef TB_EARLY_PREPARE
    if (under_pi(k)) activate(r,start);
#endif
    join(b,start);
    if (m==1 || m==3) issue(m,1,b+1,start);
    if (m==1) join(b+1,start);
    consume(m,0,b,start);
    if (m==2) issue(m,1,b+1,start);
    if (m==2 || m==3) join(b+1,start);
    if (m) consume(m,1,b+1,start);
    r->drain=tbpt_count()-start;
    if (!tb_pk_drain(&sp)) finish_guest(1);
    r->end=tbpt_count()-start;
    if (resets!=sc64aux_pi_reset_count() || timing_tuple()!=boot_tuple || (*PI_STATUS&7u))
        finish_guest(1);
    for (unsigned j=0;j<128;++j)
        if (bits(result.output[j])!=bits(expected[j])) finish_guest(1);
    for (unsigned j=0;j<4;++j)
        if (result.low[j]!=0xa5a5a5a5u || result.high[j]!=0xa5a5a5a5u) finish_guest(1);
    for (unsigned j=0;j<16;++j)
        if (landing.low[j]!=0xa5a5a5a5u || landing.high[j]!=0xa5a5a5a5u) finish_guest(1);
    if (memcmp(landing.data,m?split:both,BOTH)) finish_guest(1);
    ++used;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("tinybrain_packed_gate","tbge28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Packed gate"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    boot_tuple=timing_tuple();
    if (boot_tuple!=0x03071240u || (*PI_STATUS&7u)) finish_guest(1);
    const uint8_t *both=pack_gate();
    reference(shapes[0]);
#ifndef TB_EARLY_PREPARE
    if (!tb_pk_prepare(&prepared,TB_PK_Q4,inputs[0],768)) finish_guest(1);
#endif
    irq_enabled=(*(volatile uint32_t *)0xa430000cu & 0x10u)!=0;
    set_PI_interrupt(0);
    irq_saved=true;
    for (unsigned k=0;k<TIMED_CASES;++k) trial(k,both);
    finish_guest(0);
}
#endif
