/* Pinned libdragon sbrk ABI: heap ends 64 KiB below the end of RDRAM.
 * Reserve a whole cache-line pair before writing guard words: never plant a
 * sentinel in free allocator memory that a later malloc may legitimately use. */
extern uintptr_t __heap_end, __heap_top;
extern unsigned __heap_total_size;
static uintptr_t g3_guard_heap, g3_guard_stack;
static unsigned g3_guard_checks;
enum { G3_GUARD_RESERVE = 64, G3_STACK_RESERVE = 65536,
       G3_HEAP_CANARY = 0x6595a36b, G3_STACK_CANARY = 0x39c7a15d };
static bool g3_guard_init(void) {
    uintptr_t sp;
    __asm__ volatile ("move %0, $sp" : "=r"(sp));
    uintptr_t top = (uintptr_t)0x80000000u + (unsigned)get_memory_size();
    uintptr_t old_end = __heap_end;
    if (top < G3_STACK_RESERVE || old_end != top - G3_STACK_RESERVE ||
        (old_end & 63u) || __heap_top < (uintptr_t)__bss_end ||
        __heap_top > old_end - G3_GUARD_RESERVE ||
        __heap_total_size != old_end - (uintptr_t)__bss_end ||
        sp < old_end + 64u || sp > top) return false;
    disable_interrupts();
    __heap_end = old_end - G3_GUARD_RESERVE;
    __heap_total_size -= G3_GUARD_RESERVE;
    g3_guard_heap = old_end - G3_GUARD_RESERVE;
    g3_guard_stack = old_end;
    kernel_cache_wbi((void *)g3_guard_heap, 128);
    *(volatile uint32_t *)(g3_guard_heap | 0x20000000u) = G3_HEAP_CANARY;
    *(volatile uint32_t *)(g3_guard_stack | 0x20000000u) = G3_STACK_CANARY;
    enable_interrupts();
    g3_guard_checks = 0;
    return true;
}
static bool g3_guard_check(void) {
    /* Write back CPU stack stores before reading through the uncached alias. */
    kernel_cache_wbi((void *)g3_guard_heap, 128);
    ++g3_guard_checks;
    return __heap_end == g3_guard_heap && __heap_top <= g3_guard_heap &&
        *(volatile uint32_t *)(g3_guard_heap | 0x20000000u) == G3_HEAP_CANARY &&
        *(volatile uint32_t *)(g3_guard_stack | 0x20000000u) == G3_STACK_CANARY;
}
