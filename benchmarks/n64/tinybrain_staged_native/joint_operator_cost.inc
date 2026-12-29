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

void jcost_begin(unsigned role)
{
    unsigned i = jcost_phase();
    jcost = i < 5 && role < 11 ? &jcost_bins[i][role] : &jcost_outside;
    jcost->calls++;
    jcost_start = pk_count();
}

void jcost_end(void)
{
    jcost->wall += pk_count() - jcost_start;
    jcost = &jcost_outside;
}

static inline void jcost_launch(uint32_t start)
{
    jcost_open = pk_count();
    jcost->issue += jcost_open - start;
    jcost->launch++;
    jcost_running = true;
}

static inline void jcost_wait(unsigned mask, unsigned target, uint32_t start)
{
    uint32_t end = pk_count();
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
    debugf("TBDS,CLOCK,n=256,ticks=%u\n", ticks);
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
