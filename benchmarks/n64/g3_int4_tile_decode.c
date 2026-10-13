#include "g3_int4_tile_decode.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

size_t t64_g3_int4_matrix_packed_bytes(uint32_t rows, uint32_t cols)
{
    if (!rows || !cols || (rows & 7u) || (cols & 63u)) return 0;
    size_t elements = (size_t)rows * (size_t)cols;
    if (elements / rows != cols || elements > SIZE_MAX / 2u) return 0;
    /* 4-bit codes + one 16-bit BE half-scale per 512-weight tile. */
    size_t codes = elements / 2u;
    size_t meta = (elements / 512u) * 2u;
    if (codes > SIZE_MAX - meta) return 0;
    return codes + meta;
}

float t64_g3_fp16_be_to_float(const uint8_t *be2)
{
    if (!be2) return NAN;
    uint16_t h = (uint16_t)(((uint16_t)be2[0] << 8u) | be2[1]);
    int sign = (h & UINT16_C(0x8000)) ? -1 : 1;
    uint32_t exp = (h >> 10u) & 31u;
    uint32_t frac = h & 1023u;
    if (!exp) return sign * ldexpf((float)frac, -24);
    if (exp == 31u) return NAN; /* Reject Inf/NaN weight metadata. */
    return sign * ldexpf((float)(1024u + frac), (int)exp - 25);
}

bool t64_g3_decode_cell(const uint8_t *packed, size_t packed_len,
                        uint32_t rows, uint32_t cols, uint32_t row,
                        uint32_t col, float *out)
{
    if (!packed || !out || row >= rows || col >= cols) return false;
    size_t total = t64_g3_int4_matrix_packed_bytes(rows, cols);
    if (!total || packed_len != total) return false;
    uint32_t row_tile = row / 8u;
    uint32_t col_tile = col / 64u;
    size_t tile = (size_t)col_tile * (rows / 8u) + row_tile;
    size_t code_offset = tile * 256u +
                         2u * (((col % 64u) / 4u) * 8u + row % 8u);
    size_t meta_offset = (size_t)rows * cols / 2u + tile * 2u;
    if (code_offset + 2u > packed_len || meta_offset + 2u > packed_len)
        return false;
    uint16_t word = (uint16_t)(((uint16_t)packed[code_offset] << 8u) |
                               packed[code_offset + 1u]);
    int signed_code = (int)((word >> (4u * (col % 4u))) & 15u) - 8;
    float scale = t64_g3_fp16_be_to_float(packed + meta_offset);
    if (!isfinite(scale) || scale <= 0.0f) return false;
    *out = (float)signed_code * scale;
    return true;
}
