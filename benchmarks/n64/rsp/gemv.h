#ifndef TENSOR64_RSP_GEMV_H
#define TENSOR64_RSP_GEMV_H

#include <libdragon.h>
#include <stdint.h>

void gemv_init(void);
/* rows must be a multiple of the RSP tile: 16/8/4/2 for K=64/128/256/512. */
rspq_block_t *gemv_make_block(const int16_t *weights, const int16_t *activation,
    int32_t *output, uint32_t k, uint32_t rows);

/* Compact signed-INT8 K=128 path. Rows must be a nonzero multiple of 8;
 * weights, activation, and output must be 8-byte aligned for RSP DMA. */
rspq_block_t *gemv_make_i8_k128_block(const int8_t *weights,
    const int8_t *activation, int32_t *output, uint32_t rows);

#endif
