#ifndef TENSOR64_RSP_GEMV_H
#define TENSOR64_RSP_GEMV_H

#include <libdragon.h>
#include <stdint.h>

void gemv_init(void);
/* rows must be a multiple of the RSP tile: 16/8/4/2 for K=64/128/256/512. */
rspq_block_t *gemv_make_block(const int16_t *weights, const int16_t *activation,
    int32_t *output, uint32_t k, uint32_t rows);

#endif
