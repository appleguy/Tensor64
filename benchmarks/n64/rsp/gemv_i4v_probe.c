#include <libdragon.h>
#include <stdbool.h>

#include "gemv_i4v_probe.h"

DEFINE_RSP_UCODE(rsp_gemv_i4v_probe);

enum {
    GEMV_I4V_PROBE_CMD_PRELOAD = 0,
    GEMV_I4V_PROBE_CMD_COMPUTE = 1,
    GEMV_I4V_PROBE_CMD_STORE = 2,
};

static uint32_t probe_id;
static bool probe_registered;

void gemv_i4v_probe_init(void)
{
    if (!probe_registered) {
        probe_id = rspq_overlay_register(&rsp_gemv_i4v_probe);
        probe_registered = true;
    }
}

void gemv_i4v_probe_preload(const uint8_t *weights, const int16_t *activation)
{
    rspq_write(probe_id, GEMV_I4V_PROBE_CMD_PRELOAD,
        PhysicalAddr(weights) & 0xFFFFFF,
        PhysicalAddr(activation) & 0xFFFFFF);
}

void gemv_i4v_probe_compute(uint32_t repeats)
{
    assertf(repeats != 0, "gemv_i4v_probe_compute requires repeats > 0");
    assertf(repeats <= 0xFFFFu,
        "gemv_i4v_probe_compute repeat count must fit the RSP command payload");
    rspq_write(probe_id, GEMV_I4V_PROBE_CMD_COMPUTE, repeats, 0);
}

void gemv_i4v_probe_store(uint16_t *output)
{
    rspq_write(probe_id, GEMV_I4V_PROBE_CMD_STORE,
        PhysicalAddr(output) & 0xFFFFFF, 0);
}
