#include "rsplib_seq.h"

#include <libdragon.h>
#include <stdbool.h>
#include <string.h>

#include "../abi/rsplib_abi.inc"

#define BOOT_BYTES 0x200

static uint32_t dmem[BOOT_BYTES / 4] __attribute__((aligned(16)));

int rsplib_seq_run(const rsplib_plan_t *plan, const rsplib_rec_t *list, uint32_t count)
{
    static bool ready;
    if (!ready) {
        rsp_init();
        ready = true;
    }
    rsp_wait();
    memset(dmem, 0, sizeof dmem);
    dmem[SEQ_LIST / 4] = PhysicalAddr(list);
    dmem[SEQ_COUNT / 4] = count;
    dmem[SEQ_BLOB / 4] = PhysicalAddr(plan->blob);
    memcpy(&dmem[SEQ_DESC / 4], plan->desc, 16u * plan->page_count);

    data_cache_hit_writeback(list, count * sizeof *list);
    data_cache_hit_writeback(plan->blob, plan->blob_bytes);
    data_cache_hit_writeback(plan->resident, plan->resident_bytes);
    data_cache_hit_writeback_invalidate(dmem, sizeof dmem);

    rsp_load_code((void *)plan->resident, plan->resident_bytes, 0);
    rsp_load_data(dmem, sizeof dmem, 0);
    rsp_run_async();
    rsp_wait();
    rsp_read_data(dmem, sizeof dmem, 0);
    return dmem[SEQ_STATUS / 4] == 1u ? (int)dmem[SEQ_LOADS / 4] : -1;
}
