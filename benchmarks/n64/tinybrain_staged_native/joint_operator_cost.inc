/* Single CPU, non-nested projection/scan/KV calls. Use per-call u32 Count
 * deltas, never a single delta across the full prefill. Ignore setup/drain
 * outside these calls. Running means released through observed halt only. */
extern unsigned jcost_phase(void);
struct jcost_bin {
    uint64_t wall, span, issue, poll, dspan, dpoll, fold, rsp_fold;
    unsigned calls, launch, dma;
};
static struct jcost_bin jcost_bins[5][11], jcost_outside;
static struct jcost_bin *jcost = &jcost_outside;
static uint32_t jcost_start, jcost_open;
static bool jcost_running;

#ifdef T64_RSP_SERVICE

enum { JSR_CAP=160 };
static struct jsr_row {
    unsigned tag, lo, hi, a, b, c, d;
} jsr_rows[JSR_CAP];
static unsigned jsr_count, jsr_owner;
static uint32_t jsr_prior, jsr_mark, jsr_busy;
static void jsr_begin(unsigned phase, unsigned role, unsigned call)
{
    jsr_owner=0;
    if (phase==2 && ((role==3 && call<2) ||
        (role==8 && (call==0 || call==6 || call==7 || call==307)) ||
        (role==9 && (call==0 || call==38))))
        jsr_owner=(role<<16)|(call<<4);
}
static inline void jsr_note(unsigned kind, uint32_t lo, uint32_t hi,
                            unsigned a, unsigned b, unsigned c, unsigned d)
{
    if (!jsr_owner) return;
    unsigned i=jsr_count++;
    if (i<JSR_CAP) jsr_rows[i]=(struct jsr_row){jsr_owner|kind,lo,hi,a,b,c,d};
}
static void jsr_report(void)
{
    for (unsigned i=0; i<jsr_count && i<JSR_CAP; ++i) {
        const struct jsr_row *r=&jsr_rows[i];
        debugf("TBDS,SR,i=%u,t=%u,lo=%u,hi=%u,a=%u,b=%u,c=%u,d=%u\n",
            i,r->tag,r->lo,r->hi,r->a,r->b,r->c,r->d);
    }
    debugf("TBDS,SR_END,n=%u,overflow=%u\n",jsr_count,(unsigned)(jsr_count>JSR_CAP));
}
#else
#define jsr_begin(...) ((void)0)
#define jsr_note(...) ((void)0)
#define jsr_report() ((void)0)
#endif

void jcost_begin(unsigned role)
{
    unsigned i = jcost_phase();
    jcost = i < 5 && role < 11 ? &jcost_bins[i][role] : &jcost_outside;
    jsr_begin(i,role,jcost->calls);
    jcost->calls++;
    jcost_start = pk_count();
}

void jcost_end(void)
{
    uint32_t jsr_end=pk_count();
    jcost->wall += jsr_end - jcost_start;
    jsr_note(1,jcost_start,jsr_end,0,0,0,0);
#ifdef T64_RSP_SERVICE
    jsr_owner=0;
#endif
    jcost = &jcost_outside;
}

static inline void jcost_launch(uint32_t start)
{
    jcost_open = pk_count();
    jsr_note(2,start,jcost_open,0,0,0,0);
    jcost->issue += jcost_open - start;
    jcost->launch++;
    jcost_running = true;
}

static inline void jcost_wait(unsigned mask, unsigned target, uint32_t start)
{
    uint32_t end = pk_count();
    if (mask==DMA_MASK || jcost_running)
        jsr_note(mask==DMA_MASK?6:3,start,end,mask,target,jsr_busy,jsr_prior);
    if (mask == DMA_MASK) {
        jcost->dpoll += end - start;
    } else if (jcost_running) {
        jcost->poll += end - start;
        /* Strip signal waits do not close a launch. */
        if (target & SP_STATUS_BROKE) {
            jcost->span += end - jcost_open;
            jcost_running = false;
        }
    }
}

/* A fold can overlap a release window even when the SP already halted.
 * No status reads are added to guess the actual halt time. */
#define JCOST_FOLD(call) do {                              \
    uint32_t before_fold = pk_count();                     \
    call;                                                  \
    uint32_t elapsed_fold = pk_count() - before_fold;       \
    jsr_note(5,before_fold,before_fold+elapsed_fold,jcost_running,0,0,0); \
    jcost->fold += elapsed_fold;                           \
    if (jcost_running) jcost->rsp_fold += elapsed_fold;    \
} while (0)

void jcost_report(unsigned end)
{
    unsigned ticks = 0;
    for (unsigned k = 0; k < 256; ++k) {
        uint32_t start = pk_count();
        ticks += pk_count() - start;
    }
    for (unsigned i = 1; i < end && i < 5; ++i)
        for (unsigned r = 0; r < 11; ++r) {
            const struct jcost_bin *b = &jcost_bins[i][r];
            debugf("TBDS,COST,i=%u,r=%u,calls=%u,wall=%llu,launch=%u,span=%llu,"
                   "issue=%llu,poll=%llu,dma=%u,dspan=%llu,dpoll=%llu,fold=%llu,rsp_fold=%llu\n",
                   i, r, b->calls, (unsigned long long)b->wall, b->launch,
                   (unsigned long long)b->span, (unsigned long long)b->issue,
                   (unsigned long long)b->poll, b->dma, (unsigned long long)b->dspan,
                   (unsigned long long)b->dpoll, (unsigned long long)b->fold,
                   (unsigned long long)b->rsp_fold);
        }
    jsr_report();
    debugf("TBDS,CLOCK,n=256,ticks=%u\n", ticks);
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
