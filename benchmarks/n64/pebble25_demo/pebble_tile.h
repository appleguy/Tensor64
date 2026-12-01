#ifndef TENSOR64_PEBBLE_TILE_H
#define TENSOR64_PEBBLE_TILE_H

/* Reference decoder for the T64TIL02 RSP tile+plane layout.
 *
 * The layout is produced offline by scripts/pebble_tile_repack.py: per 8x64
 * tile, rows are stored one after another, each row a 32 B low-nibble tile,
 * a K-bit high plane and one big-endian fp16 scale (stored x1024, as in the
 * canonical pack). This C decoder is the parity oracle for the RSP kernel
 * and a portable fallback; it is not the fast path.
 *
 * Evidence class: host reference only. Nothing here is a measurement. */

#include <stdint.h>

#define PB_TILE_MAGIC "T64TIL02"

/* Bytes per row per 64-column group: 34 / 42 / 50 for 4 / 5 / 6 bits. */
uint32_t pb_tile_row_bytes(uint32_t bits);

/* Decode one tile: rows r8*8 .. r8*8+nrows-1 (nrows <= 8), columns
 * g*64 .. g*64+63, scaled. `base` is the tensor's tile payload; `rows` is the
 * tensor's full row count (it fixes the group stride and the last block).
 * Rows past the tensor end are left untouched. */
void pb_tile_block(const uint8_t *base, uint32_t rows, uint32_t bits,
                   uint32_t g, uint32_t r8, float out[8][64]);

#endif
