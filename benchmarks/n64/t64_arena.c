#include "t64_arena.h"

#include <libdragon.h>
#include <stdint.h>
#include <string.h>

/* Linker-owned low-bank backing storage: never allocated from libc's heap. */
static uint8_t s_local_arena[T64_ARENA_LOCAL_BYTES]
    __attribute__((aligned(T64_ARENA_CACHE_LINE)));

/* Libdragon's initial heap begins at __bss_end and grows toward the stack.
 * Device 1 is a separate, explicitly reserved physical window for Q1.
 * Check the heap break both before carving it and during inference.
 */
extern char __bss_end[];
extern void *sbrk(int);

bool t64_arena_heap_safe(void)
{
    return (uintptr_t)sbrk(0) < (uintptr_t)T64_ARENA_DEVICE1_BEGIN;
}

bool t64_arena_init(t64_arena_t *arena)
{
    if (!arena) return false;
    memset(arena, 0, sizeof(*arena));
    if (get_memory_size() < 8 * 1024 * 1024 ||
        (uintptr_t)__bss_end >= (uintptr_t)T64_ARENA_DEVICE1_BEGIN ||
        !t64_arena_heap_safe()) {
        return false;
    }
    arena->base[T64_ARENA_LOCAL] = s_local_arena;
    arena->capacity[T64_ARENA_LOCAL] = sizeof(s_local_arena);
    arena->base[T64_ARENA_DEVICE1] = (uint8_t *)(uintptr_t)T64_ARENA_DEVICE1_BEGIN;
    arena->capacity[T64_ARENA_DEVICE1] = T64_ARENA_DEVICE1_BYTES;
    arena->initialized = true;
    return true;
}

void *t64_arena_take(t64_arena_t *arena, t64_arena_bank_t bank, size_t bytes)
{
    if (!arena || !arena->initialized || bank > T64_ARENA_DEVICE1 ||
        !bytes) return NULL;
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
    if (!arena || !arena->initialized || bank > T64_ARENA_DEVICE1) return 0;
    return arena->capacity[bank] - arena->cursor[bank];
}
