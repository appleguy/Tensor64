#ifndef TENSOR64_SOL7A_FULL_PACK_H
#define TENSOR64_SOL7A_FULL_PACK_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
/* Both operands must be distinct aligned buffers.
 * weights: canonical [K][row8] 256B, transformed to [row32][K] 1024B.
 * metadata: [row32][K] 288B, includes even32/hi32/lo32 input,
 * correction -1024*group_sum in 8 duplicate 32-bit lanes, and
 * scale per each of the 4 output row8 tiles in 8 duplicate 16-bit lanes.
 * Destination of GEMV RSPQ is (rows/32)*128 bytes of planar int32.
 */
size_t sol7a_full_weight_bytes(unsigned rows,unsigned cols);
size_t sol7a_full_meta_bytes(unsigned rows,unsigned cols);
bool sol7a_full_pack_weights(uint8_t *dst,const uint8_t *canonical,
                             unsigned rows,unsigned cols);
bool sol7a_full_pack_metadata(uint8_t *dst,const int16_t *activations,
                             const uint16_t *scales,const int32_t *group_sums,
                             unsigned rows,unsigned cols);
int32_t sol7a_full_read_output(const uint8_t *planar,unsigned row);
#endif
