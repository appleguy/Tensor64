#ifndef T64_V8_GATE_PATH_H
#define T64_V8_GATE_PATH_H

#include "v8_band_reader.h"
#include "../tinybrain_packed_kernels/packed_kernels.h"

/* Synchronous correctness path for one live selected expert and one input.
 * Prepare once at the final address, then reuse while the input is unchanged.
 * Caller owns the aligned buffer and SP through a confirmed successful drain,
 * including on failure. The reader must report short reads as errors. */
static inline int v8_gate_up_sync(int (*read_at)(uint32_t, void *, size_t),
    uint32_t file_base, uint32_t image_bytes, unsigned layer, unsigned expert,
    const struct tb_pk_input *prepared, float *gate, float *up, unsigned rows,
    void *buffer, size_t capacity, struct tb_pk_sp *sp,
    unsigned input_cols)
{
    if (!prepared || !gate || !up || !sp || !rows || rows % 64 ||
        input_cols != 768 || prepared->format != TB_PK_Q4 || prepared->cols != 768)
        return -1;
    for (unsigned kind = 0; kind < 2; ++kind) {
        enum v8_role role = kind ? V8_UP : V8_GATE;
        float *out = kind ? up : gate;
        for (unsigned row = 0; row < rows; row += 64) {
            struct v8_band band;
            const void *payload;
            if (v8_lookup(layer, role, expert, row, &band) ||
                band.format != V8_Q4 || band.cols != 768 || band.rows != 64 ||
                v8_read_band(read_at, file_base, image_bytes, &band,
                             buffer, capacity, &payload) ||
                !tb_pk_project(sp, prepared, payload, band.valid_bytes, 64, out + row))
                return -1;
        }
    }
    return tb_pk_drain(sp) ? 0 : -1;
}
#endif
