#include "sol5_normq_rsp.h"

#include <libdragon.h>
#include <stdint.h>

DEFINE_RSP_UCODE(rsp_sol5_normq);

enum { SOL5_NORMQ_COMMAND = 0 };
static uint32_t sol5_normq_overlay;
static bool sol5_normq_registered;

static uint32_t physical24(const void *ptr) {
    return (uint32_t)PhysicalAddr(ptr) & 0x00ffffffu;
}

static bool aligned8(const void *ptr) {
    return (((uintptr_t)ptr) & 7u) == 0u;
}

void sol5_normq_rsp_init(void) {
    if (!sol5_normq_registered) {
        sol5_normq_overlay = rspq_overlay_register(&rsp_sol5_normq);
        sol5_normq_registered = true;
    }
}

bool sol5_normq_rsp_run(const float *x, const float *gamma, unsigned n,
                        int16_t *act, int32_t *sums,
                        sol5_normq_scale *scale) {
    if (x == NULL || gamma == NULL || act == NULL || sums == NULL ||
        scale == NULL || (n != 128u && n != 256u && n != 512u) ||
        !aligned8(x) || !aligned8(gamma) || !aligned8(act) ||
        !aligned8(sums) || !aligned8(scale)) return false;
    sol5_normq_rsp_init();

    const unsigned input_bytes = n * (unsigned)sizeof(float);
    const unsigned code_bytes = n * (unsigned)sizeof(int16_t);
    const unsigned sum_bytes = (n / SOL5_NORMQ_GROUP) *
                               (unsigned)sizeof(int32_t);
    data_cache_hit_writeback((void *)x, input_bytes);
    data_cache_hit_writeback((void *)gamma, input_bytes);
    data_cache_hit_writeback_invalidate(act, code_bytes);
    data_cache_hit_writeback_invalidate(sums, sum_bytes);
    data_cache_hit_writeback_invalidate(scale, sizeof(*scale));
    rspq_write(sol5_normq_overlay, SOL5_NORMQ_COMMAND,
               physical24(x), physical24(gamma), physical24(act),
               physical24(sums), n, physical24(scale), 0u, 0u);
    rspq_flush();
    rspq_wait();
    data_cache_hit_invalidate(act, code_bytes);
    data_cache_hit_invalidate(sums, sum_bytes);
    data_cache_hit_invalidate(scale, sizeof(*scale));
    return scale->status == SOL5_NORMQ_STATUS_OK ||
           scale->status == SOL5_NORMQ_STATUS_EMPTY;
}
