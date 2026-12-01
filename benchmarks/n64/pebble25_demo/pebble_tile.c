/* Reference decoder for the T64TIL01 tile+plane layout. See pebble_tile.h. */

#include "pebble_tile.h"

#include "pebble_internal.h"

uint32_t pb_tile_row_bytes(uint32_t bits)
{
    switch (bits) {
    case 4u:
        return 34u; /* 32 low + 2 scale */
    case 5u:
        return 42u; /* 32 low + 8 high + 2 scale */
    case 6u:
        return 50u; /* 32 low + 16 high + 2 scale */
    default:
        return 0u;
    }
}

void pb_tile_block(const uint8_t *base, uint32_t rows, uint32_t bits,
                   uint32_t g, uint32_t r8, float out[8][64])
{
    const uint32_t rb = pb_tile_row_bytes(bits);
    const uint32_t r0 = r8 * 8u;
    uint32_t nrows, lane, j, k;
    const uint8_t *low, *hi, *sc;
    uint32_t bias;

    if (rb == 0u || r0 >= rows)
        return;
    nrows = rows - r0;
    if (nrows > 8u)
        nrows = 8u;
    bias = 1u << (bits - 1u);

    /* Group stride is rows*rb because every block is nrows*rb and the group's
     * blocks sum to exactly `rows` rows, including a short last block. */
    low = base + ((size_t)g * rows + r0) * rb;
    hi = low + 32u * nrows;
    sc = hi + (bits == 5u ? 8u : bits == 6u ? 16u : 0u) * nrows;

    for (lane = 0; lane < nrows; lane++) {
        const float s = pb_half_from_be(pb_be16(sc + 2u * lane)) * (1.0f / 1024.0f);
        for (j = 0; j < 16u; j++) {
            const uint32_t i = j * nrows + lane;
            const uint16_t w = pb_be16(low + 2u * i);
            uint32_t h;
            if (bits == 5u) {
                const uint8_t b = hi[i >> 1];
                h = (i & 1u) ? (uint32_t)(b >> 4) : (uint32_t)(b & 0x0Fu);
            } else if (bits == 6u) {
                h = hi[i];
            } else {
                h = 0u;
            }
            for (k = 0; k < 4u; k++) {
                uint32_t u = ((uint32_t)w >> (4u * k)) & 0x0Fu;
                if (bits == 5u)
                    u |= ((h >> k) & 1u) << 4;
                else if (bits == 6u)
                    u |= ((h >> (2u * k)) & 3u) << 4;
                out[lane][j * 4u + k] = (float)((int32_t)u - (int32_t)bias) * s;
            }
        }
    }
}
