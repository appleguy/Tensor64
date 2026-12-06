#include "pebble_scan_wrap.h"

#include <libdragon.h>
#include <rspq.h>

/* One overlay, one command: the mode-3 Mamba2 scan head. */
DEFINE_RSP_UCODE(rsp_mamba_scan_v4);

enum { CMD_MAMBA_SCAN_V4 = 0 };

#define PHYS24(p) (((uint32_t)(uintptr_t)(p)) & 0x00FFFFFFu)

static uint32_t overlay_id;

void pebble_scan_init(void)
{
    rspq_init();
    overlay_id = rspq_overlay_register(&rsp_mamba_scan_v4);
}

static int submit(void *state, const void *bq, const void *aux, bool fenced)
{
    if (overlay_id == 0u)
        return -1;

    rspq_write(overlay_id, CMD_MAMBA_SCAN_V4, PHYS24(state), PHYS24(bq),
               PHYS24(aux));
    const int fence = fenced ? rspq_syncpoint_new() : 0;
    rspq_flush();
    return fence;
}

int pebble_scan_submit(void *state, const void *bq, const void *aux)
{
    return submit(state, bq, aux, false);
}

int pebble_scan_submit_fenced(void *state, const void *bq, const void *aux)
{
    return submit(state, bq, aux, true);
}

bool pebble_scan_ready(int fence)
{
    return rspq_syncpoint_check(fence);
}

void pebble_scan_wait_fence(int fence)
{
    rspq_syncpoint_wait(fence);
}

void pebble_scan_wait(void)
{
    rspq_wait();
}

int pebble_scan_run(void *state, const void *bq, const void *aux)
{
    if (pebble_scan_submit(state, bq, aux) != 0)
        return -1;
    pebble_scan_wait();
    return 0;
}
