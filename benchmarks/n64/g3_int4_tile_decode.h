#ifndef T64_G3_INT4_TILE_DECODE_H
#define T64_G3_INT4_TILE_DECODE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* v1 trained grouped pack: 8x64 codes in 16 RSP vectors x 8 BE16 lanes,
 * then one BE IEEE binary16 scale per (8x64) tile, column-tile-major.
 * This is intentionally INCOMPATIBLE with legacy Q1's BE16 Q14+exponent.
 * Host-side parity entrypoint, not a full VR4300/RSP decoder.
 */
#define T64_G3_INT4_LAYER_BYTES 2113536u
#define T64_G3_INT4_GROUP_BYTES 4227072u
#define T64_G3_INT4_HOT_KV_TOKENS 256u
#define T64_G3_INT4_TILE_ROWS 8u
#define T64_G3_INT4_TILE_COLS 64u

size_t t64_g3_int4_matrix_packed_bytes(uint32_t rows, uint32_t cols);
float t64_g3_fp16_be_to_float(const uint8_t *be2);
bool t64_g3_decode_cell(const uint8_t *packed, size_t packed_len,
                        uint32_t rows, uint32_t cols, uint32_t row,
                        uint32_t col, float *out);

/* Source-order proof for one complete trained G3 PI group containing
 * 2 physical layers x 7 matrix records. Does not execute LM inference. */
bool t64_g3_validate_group(const uint8_t *group, size_t group_bytes,
                           float *sample_abs_sum);
#endif
