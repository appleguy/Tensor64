#include <libdragon.h>
#include <stdbool.h>

#include "gemv_i4.h"

DEFINE_RSP_UCODE(rsp_gemv_i4);
DEFINE_RSP_UCODE(rsp_gemv_i4v);

enum { GEMV_I4_CMD_RUN = 0 };

static uint32_t gemv_i4_id;

void gemv_i4_init(void)
{
    gemv_i4_id = rspq_overlay_register(&rsp_gemv_i4);
}

rspq_block_t *gemv_i4_make_block(const uint8_t *weights_packed,
    const int16_t *activation, int32_t *output, uint32_t k, uint32_t rows)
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
    rspq_write(gemv_i4_id, GEMV_I4_CMD_RUN,
        PhysicalAddr(weights_packed) & 0xFFFFFF,
        PhysicalAddr(activation) & 0xFFFFFF,
        PhysicalAddr(output) & 0xFFFFFF,
        ((k & 0xFFFF) << 16) | (rows & 0xFFFF));
    return rspq_block_end();
}

void gemv_i4_submit(const uint8_t *weights_packed, const int16_t *activation,
    int32_t *output, uint32_t k, uint32_t rows)
{
    rspq_write(gemv_i4_id, GEMV_I4_CMD_RUN,
        PhysicalAddr(weights_packed) & 0xFFFFFF,
        PhysicalAddr(activation) & 0xFFFFFF,
        PhysicalAddr(output) & 0xFFFFFF,
        ((k & 0xFFFF) << 16) | (rows & 0xFFFF));
}

static uint32_t gemv_i4v_id;
static bool gemv_i4v_registered;

void gemv_i4v_init(void)
{
    if (!gemv_i4v_registered) {
        gemv_i4v_id = rspq_overlay_register(&rsp_gemv_i4v);
        gemv_i4v_registered = true;
    }
}

void gemv_i4v_submit(const uint8_t *weights, const int16_t *activation,
    uint16_t *output, uint32_t rows)
{
    rspq_write(gemv_i4v_id, 0,
        PhysicalAddr(weights) & 0xFFFFFF,
        PhysicalAddr(activation) & 0xFFFFFF,
        PhysicalAddr(output) & 0xFFFFFF,
        rows);
}

void gemv_i4v_submit_batch2(const uint8_t *weights, const int16_t *act0,
    const int16_t *act1, uint16_t *out0, uint32_t rows)
{
    uint32_t act_stride = (uint32_t)((uintptr_t)act1 - (uintptr_t)act0);
    rspq_write(gemv_i4v_id, 1,
        PhysicalAddr(weights) & 0xFFFFFF,
        PhysicalAddr(act0) & 0xFFFFFF,
        (act_stride & 0xFFFF) | (rows << 16),
        PhysicalAddr(out0) & 0xFFFFFF);
}

#if T64_FALCON_RSP_EPILOGUE
void gemv_i4v_submit_epilogue(const uint8_t *weights, const int16_t *activation,
    int16_t *output, uint32_t rows, const int16_t *meta_planar, int32_t sum_a)
{
    rspq_write(gemv_i4v_id, 2,
        PhysicalAddr(weights) & 0xFFFFFF,
        PhysicalAddr(activation) & 0xFFFFFF,
        PhysicalAddr(output) & 0xFFFFFF,
        rows,
        PhysicalAddr(meta_planar) & 0xFFFFFF,
        (uint32_t)sum_a);
}
#endif
