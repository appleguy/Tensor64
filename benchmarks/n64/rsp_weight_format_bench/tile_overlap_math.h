/* Pure, host-testable W4->I16 8-row tile math shared by the N64 ROM.
 * A d256 tile has 2 slabs; d512 has 4. No DMA or hardware dependencies.
 */
#ifndef T64_TILE_OVERLAP_MATH_H
#define T64_TILE_OVERLAP_MATH_H
#include <stdint.h>

#define T64_TILE_ROWS 8u
#define T64_TILE_COLS 128u
#define T64_TILE_QWORDS 32u
#define T64_TILE_MAX_SLABS 4u
#define T64_TILE_CTX_TILES 8u    /* 8 rows/tile * 8 tiles = 64 token outputs */

enum t64_tile_schedule { T64_TILE_SERIAL, T64_TILE_BURST, T64_TILE_STRIPED };

/* Different tile/slab/row/column values detect stale or recycled buffers. */
static inline void t64_tile_pack(uint16_t dst[32][8], unsigned tile, unsigned slab)
{
    for (unsigned q = 0; q < T64_TILE_QWORDS; q++)
        for (unsigned r = 0; r < T64_TILE_ROWS; r++) {
            unsigned packed = 0;
            for (unsigned j = 0; j < 4; j++)
                packed |= ((tile * 37u + slab * 19u + q * 7u + r * 11u + j * 13u) & 15u) << (4u * j);
            dst[q][r] = (uint16_t)packed;
        }
}

/* Output layout is column-major, [column][row], exactly as the W16 RSP GEMV loads it. */
static inline void t64_tile_decode(int16_t dst[128][8], const uint16_t packed[32][8])
{
    for (unsigned q = 0; q < T64_TILE_QWORDS; q++)
        for (unsigned r = 0; r < T64_TILE_ROWS; r++) {
            uint16_t w = packed[q][r];
            for (unsigned j = 0; j < 4; j++)
                dst[4u*q+j][r] = (int16_t)((int)((w >> (4u*j)) & 15u) - 8);
        }
}

static inline int64_t t64_tile_reference_slab(const uint16_t packed[32][8],
                                               const int16_t x[128], unsigned row)
{
    int64_t sum = 0;
    for (unsigned q = 0; q < T64_TILE_QWORDS; q++) {
        uint16_t w = packed[q][row];
        for (unsigned j = 0; j < 4; j++)
            sum += ((int)((w >> (4u*j)) & 15u) - 8) * (int)x[4u*q+j];
    }
    return sum;
}

/* The RSP writes signed ACC HI and unsigned ACC MD at OUT_OFF + {0,16}. */
static inline int32_t t64_tile_output_row(const uint8_t out[32], unsigned row)
{
    int32_t hi = (int16_t)((out[2u*row] << 8) | out[2u*row+1u]);
    uint32_t md = (uint32_t)((out[16u+2u*row] << 8) | out[17u+2u*row]);
    return (int32_t)(hi * 65536 + (int64_t)md);
}

/* How many slabs of tile N+1 become available during slab S of tile N? */
static inline unsigned t64_tile_prepare_count(enum t64_tile_schedule mode,
                                               unsigned slab, unsigned slabs_per_tile)
{
    if (mode == T64_TILE_BURST && slab == 0u) return slabs_per_tile;
    if (mode == T64_TILE_STRIPED) return 1u;
    return 0u;
}
#endif
