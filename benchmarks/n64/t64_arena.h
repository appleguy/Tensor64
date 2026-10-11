#ifndef T64_ARENA_H
#define T64_ARENA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* 16 bytes is the VR4300 data-cache line and the PI DMA destination alignment. */
#define T64_ARENA_CACHE_LINE 16u
#define T64_ARENA_LOCAL_BYTES (384u * 1024u)
#define T64_ARENA_DEVICE1_BEGIN UINT32_C(0x80400000)
#define T64_ARENA_DEVICE1_END   UINT32_C(0x807C0000)
/* Reserve the upper 256 KiB for libdragon's top-down stack and safety margin. */
#define T64_ARENA_DEVICE1_BYTES (T64_ARENA_DEVICE1_END - T64_ARENA_DEVICE1_BEGIN)

typedef enum {
    T64_ARENA_LOCAL = 0,
    T64_ARENA_DEVICE1 = 1
} t64_arena_bank_t;

typedef struct {
    uint8_t *base[2];
    size_t capacity[2];
    size_t cursor[2];
    size_t peak[2];
    bool initialized;
} t64_arena_t;

bool t64_arena_init(t64_arena_t *arena);
void *t64_arena_take(t64_arena_t *arena, t64_arena_bank_t bank, size_t bytes);
size_t t64_arena_available(const t64_arena_t *arena, t64_arena_bank_t bank);
bool t64_arena_heap_safe(void);
uintptr_t t64_arena_heap_limit(void);

#endif
