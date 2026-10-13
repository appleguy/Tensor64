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

/* Verify every tile scale and a representative sample of original RSP lanes
 * before treating a streamed PI group as trained G3. Existing synthetic
 * group probe never calls this unless explicit trained-pack mode is enabled.
 */
bool t64_g3_validate_group(const uint8_t *group, size_t bytes,
                           float *sample_abs_sum)
{
    if (!group || bytes != T64_G3_INT4_GROUP_BYTES || !sample_abs_sum)
        return false;
    static const uint16_t mat_rows[7] =
        {512u, 128u, 128u, 512u, 2304u, 2304u, 512u};
    static const uint16_t mat_cols[7] =
        {512u, 512u, 512u, 512u, 512u, 512u, 2304u};
    size_t off = 0;
    float total = 0.0f;
    for (uint32_t layer = 0; layer < 2u; layer++) {
        for (uint32_t m = 0; m < 7u; m++) {
            uint32_t rows = mat_rows[m], cols = mat_cols[m];
            size_t len = t64_g3_int4_matrix_packed_bytes(rows, cols);
            if (!len || off > bytes || len > bytes - off) return false;
            const uint8_t *mat = group + off;
            size_t code_len = (size_t)rows * cols / 2u;
            size_t tiles = (size_t)rows * cols / 512u;
            for (size_t i = 0; i < tiles; i++) {
                float scale = t64_g3_fp16_be_to_float(mat + code_len + i * 2u);
                if (!isfinite(scale) || scale <= 0.f) return false;
            }
            uint32_t rr[] = {0u, 7u, rows / 2u, rows - 1u};
            uint32_t cc[] = {0u, 63u, cols / 2u, cols - 1u};
            for (uint32_t i = 0; i < 4u; i++) {
                float val = 0.f;
                if (!t64_g3_decode_cell(mat, len, rows, cols, rr[i], cc[i], &val))
                    return false;
                total += fabsf(val);
            }
            off += len;
        }
    }
    if (off != bytes || total == 0.0f || !isfinite(total)) return false;
    *sample_abs_sum = total;
    return true;
}
