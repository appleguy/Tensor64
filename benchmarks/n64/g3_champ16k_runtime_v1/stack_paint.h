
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
