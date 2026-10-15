#include "sol5_rope_rsp.h"

#include <libdragon.h>
#include <stdint.h>

DEFINE_RSP_UCODE(rsp_sol5_rope);

enum { SOL5_ROPE_COMMAND = 0 };
static uint32_t sol5_rope_overlay;
static bool sol5_rope_registered;
/* DMA writes eight bytes; reserve a complete cache line for status. */
static uint64_t sol5_rope_status[2] __attribute__((aligned(16)));

static uint32_t physical24(const void *ptr) {
    return (uint32_t)PhysicalAddr(ptr) & 0x00ffffffu;
}

static bool aligned8(const void *ptr) {
    return (((uintptr_t)ptr) & 7u) == 0u;
}

static bool ranges_overlap(const void *a, size_t a_bytes,
                           const void *b, size_t b_bytes) {
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    if (a_bytes > UINTPTR_MAX - a0 || b_bytes > UINTPTR_MAX - b0)
        return true;
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

void sol5_rope_rsp_init(void) {
    if (!sol5_rope_registered) {
        sol5_rope_overlay = rspq_overlay_register(&rsp_sol5_rope);
        sol5_rope_registered = true;
    }
}

bool sol5_rope_rsp_run(const float *x, const int16_t *cos_q15,
                       const int16_t *sin_q15, unsigned heads, float *out) {
    if (!x || !cos_q15 || !sin_q15 || !out ||
        (heads != 2u && heads != 8u) || !aligned8(x) ||
        !aligned8(cos_q15) || !aligned8(sin_q15) || !aligned8(out))
        return false;

    const size_t vector_bytes = heads * SOL5_ROPE_HEAD_DIM * sizeof(float);
    const size_t table_bytes = SOL5_ROPE_HALF_DIM * sizeof(int16_t);
    if (ranges_overlap(out, vector_bytes, x, vector_bytes) ||
        ranges_overlap(out, vector_bytes, cos_q15, table_bytes) ||
        ranges_overlap(out, vector_bytes, sin_q15, table_bytes))
        return false;

    sol5_rope_rsp_init();
    sol5_rope_status[0] = UINT64_MAX;
    data_cache_hit_writeback((void *)x, vector_bytes);
    data_cache_hit_writeback((void *)cos_q15, table_bytes);
    data_cache_hit_writeback((void *)sin_q15, table_bytes);
    data_cache_hit_writeback_invalidate(out, vector_bytes);
    data_cache_hit_writeback_invalidate(&sol5_rope_status,
                                        sizeof(sol5_rope_status));

    rspq_write(sol5_rope_overlay, SOL5_ROPE_COMMAND,
               physical24(x), physical24(cos_q15), physical24(sin_q15),
               physical24(out), heads, physical24(&sol5_rope_status));
    rspq_flush();
    rspq_wait();
    /* Pre-DMA writeback/invalidate preserved any partial edge lines. No CPU
     * writer may modify them while this synchronous command is in flight. */
    uintptr_t begin=(uintptr_t)out&~(uintptr_t)15;
    uintptr_t end=((uintptr_t)out+vector_bytes+15)&~(uintptr_t)15;
    data_cache_hit_invalidate((void *)begin,end-begin);
    data_cache_hit_invalidate(&sol5_rope_status, sizeof(sol5_rope_status));
    /* Invalid is BE words {1,0}; truncation to low32 would falsely accept it. */
    return sol5_rope_status[0] == 0u;
}
