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

/* Vectorized (rows-in-lanes) kernel: one command = one 64-column group for `rows`
 * rows (multiple of 32) of the block-packed layout; output is planar lo/hi halves per
 * 8-row block (see rsp_gemv_i4v.S). Caller rspq_wait()s. */
void gemv_i4v_init(void);
void gemv_i4v_submit(const uint8_t *weights, const int16_t *activation,
    uint16_t *output, uint32_t rows);
void gemv_i4v_submit_batch2(const uint8_t *weights, const int16_t *act0,
    const int16_t *act1, uint16_t *out0, uint32_t rows);

#if T64_FALCON_RSP_EPILOGUE
/* Vectorized kernel with in-flight SIMD epilogue: one command = one 64-column group
 * for `rows` rows (multiple of 32). In-flight affine dequantization to signed 16-bit
 * fixed point (y = scale * (dot - B * sum_a) >> 18) directly in vector registers
 * before DMA out, cutting RDRAM writeback traffic by 50%. Caller rspq_wait()s. */
void gemv_i4v_submit_epilogue(const uint8_t *weights, const int16_t *activation,
    int16_t *output, uint32_t rows, const int16_t *meta_planar, int32_t sum_a);
#endif

#endif
