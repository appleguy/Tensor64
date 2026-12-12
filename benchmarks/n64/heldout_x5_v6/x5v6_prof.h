/* EMU-only sampling profiler (build_cdb3_console.py --profile). A timer interrupt reads EPC, so every CPU cycle of the
 * measured token window lands in an 8-byte code bucket. The builder inserts this file; no other build contains it. */
#ifndef X5V6_PROF_H
#define X5V6_PROF_H
enum { X5PROF_PERIOD = 20011 };   /* 46.875 MHz ticks: 0.427 ms, prime so it does not lock to a loop */
extern char __text_start[], __text_end[];
static uint32_t *x5prof_hist;
static volatile unsigned x5prof_on;
static uint32_t x5prof_other, x5prof_total;
static unsigned x5prof_n;
static void x5prof_tick(int ovfl) {
    (void)ovfl;
    if (!x5prof_on) return;
    uint32_t off = (uint32_t)C0_EPC() - (uint32_t)(uintptr_t)__text_start;
    x5prof_total++;
    if (off / 8 < x5prof_n) x5prof_hist[off / 8]++; else x5prof_other++;
}
static void x5prof_init(void) {
    if (x5prof_hist) return;
    x5prof_n = (unsigned)(__text_end - __text_start) / 8;
    x5prof_hist = calloc(x5prof_n, sizeof *x5prof_hist);
    if (x5prof_hist) new_timer(X5PROF_PERIOD, TF_CONTINUOUS, x5prof_tick);
}
static void x5prof_dump(unsigned prompt, unsigned tokens) {
    debugf("T64BENCH,PROF_SUM,prompt=%u,tokens=%u,period=%u,hz=%u,samples=%u,other=%u\n", prompt, tokens,
           (unsigned)X5PROF_PERIOD, (unsigned)TICKS_PER_SECOND, (unsigned)x5prof_total, (unsigned)x5prof_other);
    for (unsigned i = 0; i < x5prof_n; ++i)
        if (x5prof_hist[i]) { debugf("T64BENCH,PROF,a=%08x,n=%u\n", (unsigned)(uintptr_t)(__text_start + 8 * i), (unsigned)x5prof_hist[i]); x5prof_hist[i] = 0; }
    x5prof_total = x5prof_other = 0;
}
#endif
