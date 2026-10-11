#include "t64_arena.h"

#include <libdragon.h>
#include <stdint.h>
#include <string.h>

/* Linker-owned low-bank backing storage: never allocated from libc's heap. */
static uint8_t s_local_arena[T64_ARENA_LOCAL_BYTES]
    __attribute__((aligned(T64_ARENA_CACHE_LINE)));

/* Libdragon's sbrk stores its absolute break/limit in these exported symbols.
 * Its default 8 MiB limit would allow heap allocations to overwrite our
 * reserved Device-1 streaming slabs. Restrict it to the bank boundary.
 * This is specific to the pinned libdragon ABI (verify with disassembly
 * before updating the toolchain).
 */
extern char __bss_end[];
extern void *sbrk(int);
extern uintptr_t __heap_top;
extern uint32_t __heap_total_size;

uintptr_t t64_arena_heap_limit(void)
{
    return __heap_top;
}

bool t64_arena_heap_safe(void)
{
    return (uintptr_t)sbrk(0) < (uintptr_t)T64_ARENA_DEVICE1_BEGIN &&
           __heap_top <= (uintptr_t)T64_ARENA_DEVICE1_BEGIN;
}

bool t64_arena_init(t64_arena_t *arena)
{
    if (!arena) return false;
    memset(arena, 0, sizeof(*arena));
    if (get_memory_size() < 8 * 1024 * 1024 ||
        (uintptr_t)__bss_end >= (uintptr_t)T64_ARENA_DEVICE1_BEGIN ||
        (uintptr_t)sbrk(0) >= (uintptr_t)T64_ARENA_DEVICE1_BEGIN) {
        return false;
    }
    /* The N64 runtime is single-threaded during initialization. Freeze the
     * libc heap at the bank boundary before any large DMA is issued. */
    __heap_top = (uintptr_t)T64_ARENA_DEVICE1_BEGIN;
    __heap_total_size = (uint32_t)(__heap_top - (uintptr_t)__bss_end);
    if (!t64_arena_heap_safe()) return false;
    arena->base[T64_ARENA_LOCAL] = s_local_arena;
    arena->capacity[T64_ARENA_LOCAL] = sizeof(s_local_arena);
    arena->base[T64_ARENA_DEVICE1] = (uint8_t *)(uintptr_t)T64_ARENA_DEVICE1_BEGIN;
    arena->capacity[T64_ARENA_DEVICE1] = T64_ARENA_DEVICE1_BYTES;
    arena->initialized = true;
    return true;
}

void *t64_arena_take(t64_arena_t *arena, t64_arena_bank_t bank, size_t bytes)
{
    if (!arena || !arena->initialized || bank < T64_ARENA_LOCAL ||
        bank > T64_ARENA_DEVICE1 || !bytes) return NULL;
    size_t aligned = (arena->cursor[bank] + T64_ARENA_CACHE_LINE - 1u) &
                     ~(size_t)(T64_ARENA_CACHE_LINE - 1u);
    if (aligned > arena->capacity[bank] ||
        bytes > arena->capacity[bank] - aligned) return NULL;
    void *ptr = arena->base[bank] + aligned;
    arena->cursor[bank] = aligned + bytes;
    if (arena->cursor[bank] > arena->peak[bank])
        arena->peak[bank] = arena->cursor[bank];
    return ptr;
}

size_t t64_arena_available(const t64_arena_t *arena, t64_arena_bank_t bank)
{
    if (!arena || !arena->initialized || bank < T64_ARENA_LOCAL ||
        bank > T64_ARENA_DEVICE1) return 0;
    return arena->capacity[bank] - arena->cursor[bank];
}
