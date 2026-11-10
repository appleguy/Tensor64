/* Opt-in visitor stack write watermark. This is not a worst-case stack bound:
 * startup and the unpainted current frame are not observed, nor are unwritten
 * stack slots. The reserve matches pinned libdragon's sbrk implementation. */
static uintptr_t visitor_paint_lo, visitor_paint_hi, visitor_paint_sp;
static bool visitor_stack_paint(void) {
    uintptr_t sp;
    __asm__ volatile ("move %0, $sp" : "=r"(sp));
    uintptr_t top = (uintptr_t)0x80000000u + (unsigned)get_memory_size();
    uintptr_t lo = top - 65536u + 64u;
    if (sp <= lo + 2048u || sp > top) return false;
    uintptr_t hi = (sp - 2048u) & ~(uintptr_t)63u;
    if (hi <= lo) return false;
    disable_interrupts();
    for (volatile uint32_t *p=(volatile uint32_t *)lo; (uintptr_t)p<hi; ++p)
        *p=0x5ac3e17du;
    data_cache_hit_writeback_invalidate((void *)lo, hi-lo);
    visitor_paint_lo=lo; visitor_paint_hi=hi; visitor_paint_sp=sp;
    enable_interrupts();
    return true;
}
static void visitor_stack_paint_dump(void) {
    uintptr_t top = (uintptr_t)0x80000000u + (unsigned)get_memory_size();
    disable_interrupts();
    data_cache_hit_writeback_invalidate((void *)visitor_paint_lo, visitor_paint_hi-visitor_paint_lo);
    volatile uint32_t *p=(volatile uint32_t *)visitor_paint_lo;
    while ((uintptr_t)p<visitor_paint_hi && *p==0x5ac3e17du) ++p;
    uintptr_t first=(uintptr_t)p;
    enable_interrupts();
    debugf("VISITOR,STACK,initial_bytes=%u,painted_bytes=%u,observed_bytes=%u,paint_hit=%u\n",
           (unsigned)(top-visitor_paint_sp), (unsigned)(visitor_paint_hi-visitor_paint_lo),
           (unsigned)(top-(first<visitor_paint_hi ? first : visitor_paint_sp)),
           (unsigned)(first<visitor_paint_hi));
}
