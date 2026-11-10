/* Opt-in diagnostic, not a cycle counter: sampled signal levels can miss both
 * edges of short jobs. CPU-not-wait excludes only instrumented RSPQ waits. */
enum { G3_SAMPLE_MAX = 512, G3_SAMPLE_PERIOD_US = 2000 };
typedef struct { uint32_t tick; uint8_t state, layer, stage, unused; } g3_sample;
static g3_sample g3_samples[G3_SAMPLE_MAX];
static uint16_t g3_sample_bins[128][16];
static volatile unsigned g3_sample_on, g3_sample_token, g3_sample_n, g3_sample_dropped;
static void g3_sample_tick(int overflow) {
    (void)overflow;
    if (!g3_sample_on) return;
    uint32_t tick=TICKS_READ(), sp=*SP_STATUS, pi=PI_REG_STATUS;
    unsigned state=((pi & PI_STATUS_BUSY) ? 1u:0u) |
        ((sp & SP_STATUS_SIG0) ? 2u:0u) | ((sp & SP_STATUS_DMA_BUSY) ? 4u:0u) |
        (!g3_busy_wait ? 8u:0u);
    unsigned token=g3_sample_token;
    if (token>=128) return;
    if (g3_sample_bins[token][state]!=UINT16_MAX) ++g3_sample_bins[token][state];
    if (token==0) {
        unsigned n=g3_sample_n;
        if (n<G3_SAMPLE_MAX) {
            g3_samples[n]=(g3_sample){tick,(uint8_t)state,(uint8_t)g3_prof_layer,(uint8_t)g3_prof_stage,0};
            g3_sample_n=n+1;
        } else ++g3_sample_dropped;
    }
}
static void g3_sample_dump(void) {
    debugf("T64SAMPLE,META,period_us=%u,trace_token=0,n=%u,dropped=%u\n", G3_SAMPLE_PERIOD_US,g3_sample_n,g3_sample_dropped);
    for (unsigned t=0;t<128;t++) {
        debugf("T64SAMPLE,BINS,t=%u",t);
        for (unsigned b=0;b<16;b++) debugf(",%u",g3_sample_bins[t][b]);
        debugf("\n");
    }
    for (unsigned i=0;i<g3_sample_n;i++) {
        g3_sample *e=&g3_samples[i];
        debugf("T64SAMPLE,TRACE,tick=%u,state=%u,layer=%u,stage=%u\n",(unsigned)e->tick,(unsigned)e->state,(unsigned)e->layer,(unsigned)e->stage);
    }
}

/* Diagnostic only. Paint below the current frame with a 2 KiB safety gap.
 * This measures later writes, not startup or untouched portions of frames. */
static uintptr_t g3_paint_lo, g3_paint_hi, g3_paint_initial_sp;
static bool g3_stack_paint(void) {
    uintptr_t sp;
    __asm__ volatile ("move %0, $sp" : "=r"(sp));
    uintptr_t lo = g3_guard_stack + 64u;
    uintptr_t hi = (sp - 2048u) & ~(uintptr_t)63u;
    if (sp < lo + 2048u || hi <= lo) return false;
    disable_interrupts();
    for (volatile uint32_t *p=(volatile uint32_t *)lo; (uintptr_t)p<hi; ++p)
        *p=0x5ac3e17du;
    kernel_cache_wbi((void *)lo, hi-lo);
    g3_paint_lo=lo; g3_paint_hi=hi; g3_paint_initial_sp=sp;
    enable_interrupts();
    return true;
}
static void g3_stack_paint_dump(void) {
    uintptr_t top = (uintptr_t)0x80000000u + (unsigned)get_memory_size();
    disable_interrupts();
    kernel_cache_wbi((void *)g3_paint_lo, g3_paint_hi-g3_paint_lo);
    volatile uint32_t *p=(volatile uint32_t *)g3_paint_lo;
    while ((uintptr_t)p<g3_paint_hi && *p==0x5ac3e17du) ++p;
    uintptr_t first=(uintptr_t)p;
    enable_interrupts();
    debugf("T64SAMPLE,STACK,initial_bytes=%u,painted_bytes=%u,observed_bytes=%u,paint_hit=%u\n",
           (unsigned)(top-g3_paint_initial_sp), (unsigned)(g3_paint_hi-g3_paint_lo),
           (unsigned)(top-(first<g3_paint_hi ? first : g3_paint_initial_sp)),
           (unsigned)(first<g3_paint_hi));
}
