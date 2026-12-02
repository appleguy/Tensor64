/* Pebble-25M T64TIL03 block decode + the v2 fixed-point reference.
 *
 * Layout (scripts/pebble_gemv_v2.py pack_block): per 8-row x 64-column block,
 * NBYTES byte planes (lane r = byte of row r) then eight big-endian FP16
 * scales.  Reference contract (v1 report): out = (dot * scale_q15) >> 20,
 * dot = sum((u - bias) * x), 64-bit host integers.
 */
#ifndef PEBBLE_V2_TILE_H
#define PEBBLE_V2_TILE_H

#include <stdint.h>

#define PEBBLE_V2_ROWS_PER_BLOCK 8

static inline int pebble_v2_nbytes(int bits)
{
    return bits == 4 ? 32 : bits == 5 ? 40 : bits == 6 ? 48 : 0;
}

static inline int pebble_v2_block_bytes(int bits)
{
    return 8 * pebble_v2_nbytes(bits) + 16;
}

static inline int pebble_v2_bias(int bits)
{
    return bits == 4 ? 8 : bits == 5 ? 16 : 32;
}

/* Decode one block into unsigned codes u[8][64] and raw FP16 scales sc[8]. */
void pebble_v2_unpack_block(int bits, const uint8_t *blob,
                            uint8_t u[PEBBLE_V2_ROWS_PER_BLOCK][64],
                            uint16_t sc[PEBBLE_V2_ROWS_PER_BLOCK]);

/* Reference output for one block: out[r] = (dot_r * scale_q15) >> 20. */
void pebble_v2_ref_block(int bits, const uint8_t *blob,
                         const int8_t x[64],
                         int32_t out[PEBBLE_V2_ROWS_PER_BLOCK]);

#endif
