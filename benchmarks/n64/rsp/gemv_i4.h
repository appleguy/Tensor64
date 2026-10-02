#ifndef TENSOR64_GEMV_I4_H
#define TENSOR64_GEMV_I4_H

#include <libdragon.h>

#include <stdint.h>

void gemv_i4_init(void);
/* rows must be a multiple of the RSP tile: 16/8/4/2 for K=64/128/256/512. */
rspq_block_t *gemv_i4_make_block(const uint8_t *weights_packed,
    const int16_t *activation, int32_t *output, uint32_t k, uint32_t rows);

/* Enqueue one GEMV directly (no block build); caller rspq_wait()s. */
void gemv_i4_submit(const uint8_t *weights_packed, const int16_t *activation,
    int32_t *output, uint32_t k, uint32_t rows);

#endif
