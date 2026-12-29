/* No audit callbacks in the kernel. Keep the independent CPU oracle outside
 * all Count brackets and record into RAM until the final SP drain. */
#include <rsp.h>
enum { TIMED_CASES=18, RUNS=5 };
typedef struct {
    unsigned format, rows, bytes, strip, prep, before, after, ticks[RUNS];
} sample;
static sample log_rows[TIMED_CASES];
static unsigned used, prep_time, boot_tuple;

static inline unsigned tbpt_count(void)
{
    unsigned v;
    __asm__ volatile("mfc0 %0,$9" : "=r"(v) :: "memory");
    return v;
}

static unsigned timing_tuple(void)
{
    volatile uint32_t *p=(volatile uint32_t *)0xa4600014u;
    return (p[0]&255u)|((p[1]&255u)<<8)|((p[2]&255u)<<16)|((p[3]&255u)<<24);
}

static void finish_guest(unsigned bad) __attribute__((noreturn));
static void finish_guest(unsigned bad)
{
    bool drained=tb_pk_drain(&sp);
    if (!drained) {
        *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
        MEMORY_BARRIER();
        drained=tb_pk_drain(&sp);
        ++bad;
    }
    const unsigned start=tbpt_count();
    while ((*PI_STATUS&3u) && tbpt_count()-start<TICKS_FROM_MS(250)) {}
    unsigned raw=*PI_STATUS;
    if (raw&7u) {
        ++bad;
        if (sc64aux_ready()) sc64aux_prepare_recovery_io();
        const unsigned again=tbpt_count();
        while ((*PI_STATUS&3u) && tbpt_count()-again<TICKS_FROM_MS(250)) {}
        if (*PI_STATUS&7u) for (;;) {} /* no working PI for AUX */
    }
    unsigned final=timing_tuple();
    bad+=!drained || sp.failed || used!=TIMED_CASES || final!=boot_tuple;
    if (drained)
        t64_status_update(&(t64_status_data){.phase="Done",.verification=bad?"FAIL":"PASS"});
    debugf("TBPT,BOOT,build=tbpt28,aux=%u,boot=0x%08x,final=0x%08x,drain=%u\n",
           (unsigned)sc64aux_ready(),boot_tuple,final,(unsigned)drained);
    for (unsigned i=0;i<used;++i) {
        sample *r=&log_rows[i];
        debugf("TBPT,CASE,id=%u,fmt=%u,rows=%u,bytes=%u,strip=%u,prep=%u,before=%u,after=%u,t0=%u,t1=%u,t2=%u,t3=%u,t4=%u\n",
               i,r->format,r->rows,r->bytes,r->strip,r->prep,r->before,r->after,
               r->ticks[0],r->ticks[1],r->ticks[2],r->ticks[3],r->ticks[4]);
    }
    if (bad)
        debugf("TBPT,FAIL,cases=%u,bad=%u,drain=%u,pi=0x%08x\n",used,bad,(unsigned)drained,raw);
    else
        debugf("TBPT,END,cases=18,runs=5,bad=0,drain=1\n");
    for (;;) { sc64aux_poll(); wait_ms(1); }
}

static bool timed_prepare(enum tb_pk_format format, const float *vector, unsigned cols)
{
    unsigned start=tbpt_count();
    bool ok=tb_pk_prepare(&prepared,format,vector,cols);
    prep_time=tbpt_count()-start;
    return ok;
}

static bool timed_project(project_fn project,const void *packet, unsigned bytes,unsigned rows)
{
    if (used>=TIMED_CASES) finish_guest(1);
    sample *r=&log_rows[used++];
    r->format=prepared.format;
    r->rows=rows;
    r->bytes=bytes;
    r->strip=project==tb_pk_project_q6_strip;
    r->prep=prep_time;
    prep_time=0; /* second Q8 band consumes the existing preparation */
    r->before=sp.loaded;
    for (unsigned i=0;i<RUNS;++i) {
        for (unsigned j=0;j<TB_PK_MAX_ROWS;++j)
            result.output[j]=from_bits(poison_word);
        unsigned start=tbpt_count();
        bool ok=project(&sp,&prepared,packet,bytes,rows,result.output);
        r->ticks[i]=tbpt_count()-start;
        if (!ok || sp.failed || (*SP_STATUS & (SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))!=SP_STATUS_HALTED)
            finish_guest(1);
        for (unsigned j=0;j<TB_PK_MAX_ROWS;++j)
            if (bits(result.output[j])!=(j<rows?bits(expected[j]):poison_word))
                finish_guest(1);
        for (unsigned j=0;j<4;++j)
            if (result.low[j]!=poison_word || result.high[j]!=poison_word)
                finish_guest(1);
    }
    r->after=sp.loaded;
    return true;
}
