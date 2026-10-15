#include "sol5_swiglu_rsp.h"

#include <libdragon.h>
#include <rspq.h>
#include <stdint.h>

DEFINE_RSP_UCODE(rsp_sol5_swiglu);

enum { SOL5_SWIGLU_RSP_COMMAND = 0 };
static uint32_t sol5_swiglu_overlay;
static bool sol5_swiglu_registered;

static uint32_t physical24(const void *ptr)
{
    return (uint32_t)PhysicalAddr(ptr) & 0x00ffffffu;
}

static bool aligned16(const void *ptr)
{
    return (((uintptr_t)ptr) & 15u) == 0u;
}

void sol5_swiglu_rsp_init(void)
{
    if (!sol5_swiglu_registered) {
        rspq_init();
        sol5_swiglu_overlay = rspq_overlay_register(&rsp_sol5_swiglu);
        sol5_swiglu_registered = true;
    }
}

bool sol5_swiglu_rsp_run(const int16_t *gate_q8_8,
                         const int16_t *gate_q14,
                         const int16_t *up_q14, unsigned n,
                         const Sol5SwigluMeta *meta,
                         int32_t *output_q28, int8_t *output_exp2)
{
    if (!gate_q8_8 || !gate_q14 || !up_q14 || !meta || !output_q28 ||
        !output_exp2 || (n != 1024u && n != 2048u && n != 4096u) ||
        meta->gate_exp2 < -11 || meta->gate_exp2 > 5 ||
        meta->up_exp2 < -11 || meta->up_exp2 > 15 ||
        !aligned16(gate_q8_8) || !aligned16(gate_q14) ||
        !aligned16(up_q14) || !aligned16(output_q28) ||
        !aligned16(output_exp2))
        return false;
    sol5_swiglu_rsp_init();

    const unsigned q_bytes = n * (unsigned)sizeof(int16_t);
    data_cache_hit_writeback((void *)gate_q8_8, q_bytes);
    data_cache_hit_writeback((void *)gate_q14, q_bytes);
    data_cache_hit_writeback((void *)up_q14, q_bytes);
    data_cache_hit_writeback_invalidate(output_q28, n * sizeof(int32_t));
    data_cache_hit_writeback_invalidate(output_exp2, n);

    rspq_write(sol5_swiglu_overlay, SOL5_SWIGLU_RSP_COMMAND,
               physical24(gate_q8_8), physical24(gate_q14),
               physical24(up_q14), physical24(output_q28),
               physical24(output_exp2), n,
               (uint32_t)(int32_t)meta->gate_exp2,
               (uint32_t)(int32_t)meta->up_exp2);
    rspq_flush();
    rspq_wait();
    data_cache_hit_invalidate(output_q28, n * sizeof(int32_t));
    data_cache_hit_invalidate(output_exp2, n);
    return true;
}
