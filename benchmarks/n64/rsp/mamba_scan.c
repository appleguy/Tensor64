#ifndef T64_NATIVE_FALCON
#include <libdragon.h>
#include "mamba_scan.h"

DEFINE_RSP_UCODE(rsp_mamba_scan);

static uint32_t mamba_scan_id;

void mamba_scan_init(void)
{
    mamba_scan_id = rspq_overlay_register(&rsp_mamba_scan);
}

void mamba_scan_submit(int16_t *state, const int16_t *bc, const int16_t *rc,
                       int32_t *dots, uint32_t rows)
{
    /* rows must be a multiple of 8 (8 rows per tile).
     * We pack (rows / 8) into the top 8 bits of a3, and dots address into the bottom 24 bits. */
    uint32_t tiles = rows >> 3;
    uint32_t dots_arg = ((tiles & 0xFF) << 24) | (PhysicalAddr(dots) & 0xFFFFFF);

    rspq_write(mamba_scan_id, 0,
        PhysicalAddr(state) & 0xFFFFFF,
        PhysicalAddr(bc) & 0xFFFFFF,
        PhysicalAddr(rc) & 0xFFFFFF,
        dots_arg);
}
#endif
