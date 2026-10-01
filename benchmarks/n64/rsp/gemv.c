#include <libdragon.h>

#include "gemv.h"

DEFINE_RSP_UCODE(rsp_gemv);

enum { GEMV_CMD_RUN = 0 };

static uint32_t gemv_id;

void gemv_init(void)
{
    gemv_id = rspq_overlay_register(&rsp_gemv);
}

rspq_block_t *gemv_make_block(const int16_t *weights, const int16_t *activation,
    int32_t *output, uint32_t k, uint32_t rows)
{
    uint32_t tile_rows;
    switch (k) {
    case 64: tile_rows = 16; break;
    case 128: tile_rows = 8; break;
    case 256: tile_rows = 4; break;
    case 512: tile_rows = 2; break;
    default: return NULL;
    }

    if (rows == 0 || rows > 0xFFFF || rows % tile_rows != 0)
        return NULL;

    rspq_block_begin();
    rspq_write(gemv_id, GEMV_CMD_RUN,
        PhysicalAddr(weights) & 0xFFFFFF,
        PhysicalAddr(activation) & 0xFFFFFF,
        PhysicalAddr(output) & 0xFFFFFF,
        ((k & 0xFFFF) << 16) | (rows & 0xFFFF));
    return rspq_block_end();
}
