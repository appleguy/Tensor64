#include "sol5_softmax_rsp.h"

#include <libdragon.h>
#include <rspq.h>
#include <string.h>

DEFINE_RSP_UCODE(rsp_sol5_softmax);

enum { SOL5_RSP_CMD_RUN = 0 };

static uint32_t sol5_overlay_id;
static rspq_syncpoint_t sol5_pending_sync;
static Sol5SoftmaxOutput *sol5_pending_output;
static int sol5_initialized;
static int sol5_pending;

Sol5SoftmaxStatus sol5_softmax_rsp_init(void)
{
    if (sol5_initialized) {
        return SOL5_STATUS_OK;
    }
    rspq_init();
    void *state = UncachedAddr(rspq_overlay_get_state(&rsp_sol5_softmax));
    memset(state, 0, 8u);
    sol5_overlay_id = rspq_overlay_register(&rsp_sol5_softmax);
    sol5_initialized = 1;
    return SOL5_STATUS_OK;
}

void sol5_softmax_rsp_close(void)
{
    if (sol5_pending) {
        sol5_softmax_wait8();
    }
    if (sol5_initialized) {
        rspq_overlay_unregister(sol5_overlay_id);
        sol5_initialized = 0;
    }
}

Sol5SoftmaxStatus sol5_softmax_enqueue8(
    const Sol5SoftmaxInput input[SOL5_QUERY_HEADS],
    Sol5SoftmaxOutput output[SOL5_QUERY_HEADS])
{
    if (!sol5_initialized || sol5_pending || input == NULL || output == NULL ||
        (((uintptr_t)input | (uintptr_t)output) & 15u) != 0u) {
        return SOL5_STATUS_BAD_ARGUMENT;
    }

    /* Keep CPU-produced metadata visible to SP DMA and evict old output lines. */
    data_cache_hit_writeback(input,
                             sizeof(*input) * SOL5_QUERY_HEADS);
    data_cache_hit_writeback_invalidate(output,
                                        sizeof(*output) * SOL5_QUERY_HEADS);

    for (unsigned head = 0; head < SOL5_QUERY_HEADS; ++head) {
        uint32_t input_phys = PhysicalAddr(&input[head]) & 0x00ffffffu;
        uint32_t output_phys = PhysicalAddr(&output[head]) & 0x00ffffffu;
        rspq_write(sol5_overlay_id, SOL5_RSP_CMD_RUN, input_phys, output_phys);
    }

    /* The single fence follows all eight commands; run8 flushes and waits once. */
    sol5_pending_sync = rspq_syncpoint_new();
    sol5_pending_output = output;
    sol5_pending = 1;
    return SOL5_STATUS_OK;
}

void sol5_softmax_wait8(void)
{
    if (!sol5_pending) {
        return;
    }
    rspq_flush();
    rspq_syncpoint_wait(sol5_pending_sync);
    data_cache_hit_invalidate(sol5_pending_output,
                              sizeof(*sol5_pending_output) * SOL5_QUERY_HEADS);
    sol5_pending_output = NULL;
    sol5_pending = 0;
}

Sol5SoftmaxStatus sol5_softmax_run8(
    const Sol5SoftmaxInput input[SOL5_QUERY_HEADS],
    Sol5SoftmaxOutput output[SOL5_QUERY_HEADS])
{
    Sol5SoftmaxStatus status = sol5_softmax_enqueue8(input, output);
    if (status != SOL5_STATUS_OK) {
        return status;
    }
    sol5_softmax_wait8();
    for (unsigned head = 0; head < SOL5_QUERY_HEADS; ++head) {
        if (output[head].status != SOL5_STATUS_OK) {
            return (Sol5SoftmaxStatus)output[head].status;
        }
    }
    return SOL5_STATUS_OK;
}
