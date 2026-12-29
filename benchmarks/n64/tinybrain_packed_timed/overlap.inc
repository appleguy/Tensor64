/* One already prepared packet on SP, one independent next read into an
 * exclusive, disjoint landing. No SD producer and no use of arbitrary
 * cart contents as weights. */
enum { CAP=80640, TRIALS=4 };
static _Alignas(64) struct {
    uint32_t lo[16], data[CAP/4], hi[16];
} landing;
static _Alignas(64) uint32_t witness[2][CAP/4];
static bool witnessed[2];

typedef struct {
    unsigned posted,last,idle,joined,work_lo,work_hi,end,polls,initial,final;
} bracket;
static bracket events[TIMED_CASES][TRIALS];
static unsigned event_count;

static unsigned cart_source(unsigned page)
{
    return sc64aux_ready()?0x12000200u+page*0x20000:0x10001000u+page*0x1a000;
}

static void emit_pairs(void)
{
    for (unsigned j=0;j<event_count;++j) {
        const unsigned i=j/TRIALS, k=j%TRIALS;
        bracket *t=&events[i][k];
        debugf("TBPO,PAIR,id=%u,k=%u,src=0x%08x,dst=0x%08x,posted=%u,last=%u,idle=%u,joined=%u,lo=%u,hi=%u,end=%u,polls=%u,initial=%u,final=%u\n",
               i,k,cart_source(i&1),(unsigned)PhysicalAddr(landing.data),
               t->posted,t->last,t->idle,t->joined,t->work_lo,t->work_hi,t->end,
               t->polls,t->initial,t->final);
    }
}

static void sample_pi(bracket *t, unsigned start)
{
    unsigned lo=tbpt_count();
    const unsigned raw=*PI_STATUS;
    const unsigned hi=tbpt_count();
    if (!t->polls++) t->initial=raw;
    if ((raw&4u) || hi-start>TICKS_FROM_MS(250)) finish_guest(1);
    if (raw&1u) t->last=lo-start;
    if (!(raw&3u)) {
        t->idle=hi-start;
        t->final=raw;
    }
}

static void join_pi(bracket *t, unsigned start)
{
    while (!t->idle) sample_pi(t,start);
    *PI_STATUS=2;
    MEMORY_BARRIER();
    t->joined=tbpt_count()-start;
}

static void setup_page(unsigned page)
{
    if (witnessed[page]) return;
    if (*PI_STATUS&7u) finish_guest(1);
    unsigned src=cart_source(page);
    bool irq=(*(volatile uint32_t *)0xa430000cu & 0x10u)!=0;
    set_PI_interrupt(0);
    data_cache_hit_writeback_invalidate(witness[page],CAP);
    bracket t={0};
    unsigned start=tbpt_count();
    dma_read_raw_async(witness[page],src,CAP);
    join_pi(&t,start);
    set_PI_interrupt(irq);
    for (unsigned j=0;j<CAP/4;j+=128)
        if (io_read(src+j*4)!=witness[page][j]) finish_guest(1);
    if (io_read(src+CAP-4)!=witness[page][CAP/4-1]) finish_guest(1);
    witnessed[page]=true;
}

static unsigned project_checked(project_fn project, const void *packet, unsigned bytes,
                                unsigned rows, bracket *t, unsigned start)
{
    unsigned lo=tbpt_count();
    bool ok=project(&sp,&prepared,packet,bytes,rows,result.output);
    unsigned hi=tbpt_count();
    t->work_lo=lo-start;
    t->work_hi=hi-start;
    if (!ok || sp.failed || (*SP_STATUS & (SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))!=SP_STATUS_HALTED)
        finish_guest(1);
    return hi-lo;
}

static void check_output(unsigned rows)
{
    for (unsigned j=0;j<TB_PK_MAX_ROWS;++j)
        if (bits(result.output[j])!=(j<rows?bits(expected[j]):poison_word)) finish_guest(1);
    for (unsigned j=0;j<4;++j)
        if (result.low[j]!=poison_word || result.high[j]!=poison_word) finish_guest(1);
}

static bool timed_project(project_fn project,const void *packet,unsigned bytes,unsigned rows)
{
    if (used>=TIMED_CASES || !bytes || bytes>CAP || bytes%16) finish_guest(1);
    const unsigned id=used++, page=id&1, src=cart_source(page);
    setup_page(page);
    sample *r=&log_rows[id];
    r->format=prepared.format;
    r->rows=rows;
    r->bytes=bytes;
    r->strip=project==tb_pk_project_q6_strip;
    r->prep=prep_time;
    prep_time=0;
    r->before=sp.loaded;
    bracket warm={0};
    r->ticks[0]=project_checked(project,packet,bytes,rows,&warm,tbpt_count());
    check_output(rows);
    r->after=sp.loaded;
    for (unsigned k=0;k<TRIALS;++k) {
        bracket *t=&events[id][k];
        const bool overlap=k==1 || k==2;
        for (unsigned j=0;j<TB_PK_MAX_ROWS;++j)
            result.output[j]=from_bits(poison_word);
        for (unsigned j=0;j<bytes/4;++j)
            landing.data[j]=~witness[page][j];
        memset(landing.lo,0xa5,64);
        memset((void *)((uintptr_t)landing.data+bytes),0xa5,64);
        data_cache_hit_writeback_invalidate(&landing,bytes+128);
        if ((*PI_STATUS&7u) || timing_tuple()!=boot_tuple) finish_guest(1);
        const unsigned resets=sc64aux_pi_reset_count();
        bool irq=(*(volatile uint32_t *)0xa430000cu & 0x10u)!=0;
        set_PI_interrupt(0);
        unsigned start=tbpt_count();
        dma_read_raw_async(landing.data,src,bytes);
        t->posted=tbpt_count()-start;
        sample_pi(t,start);
        if (!overlap) join_pi(t,start);
        r->ticks[k+1]=project_checked(project,packet,bytes,rows,t,start);
        if (overlap) join_pi(t,start);
        set_PI_interrupt(irq);
        t->end=tbpt_count()-start;
        if (resets!=sc64aux_pi_reset_count() || timing_tuple()!=boot_tuple ||
            (*PI_STATUS&7u) || !(t->initial&1u)) finish_guest(1);
        check_output(rows);
        if (memcmp(landing.data,witness[page],bytes)) finish_guest(1);
        for (unsigned j=0;j<16;++j)
            if (landing.lo[j]!=0xa5a5a5a5 ||
                *(uint32_t *)((uintptr_t)landing.data+bytes+4*j)!=0xa5a5a5a5) finish_guest(1);
        ++event_count;
    }
    return true;
}
