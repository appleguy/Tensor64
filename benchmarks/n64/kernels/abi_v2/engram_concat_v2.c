/* HOST candidate: concatenate order-major, head-minor packed memory rows. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
int engram_seeded_values_v2(const uint32_t *, size_t, const uint32_t *, size_t,
    uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, const uint8_t *, size_t,
    uint32_t *, int8_t *, uint16_t *, float *, float *);
/* All buffers and tables must be disjoint. Per-stage scratch: count indices,
   count*64 codes, count scales, count*64 floats each for row_tmp and row_out.
   staging and output each hold count*512 floats. Output is unchanged on error. */
int engram_concat_v2(const uint32_t *left, size_t left_len, const uint32_t *tokens,
    size_t count, uint32_t vocab, uint64_t seed, const uint32_t rows[2],
    const uint8_t *const tables[8], const size_t lengths[8], uint32_t *indices,
    int8_t *codes, uint16_t *scales, float *row_tmp, float *row_out,
    float *staging, float *out) {
    if (!rows || !tables || !lengths || count > SIZE_MAX / (512u * sizeof(float)) ||
        (count && (!indices || !codes || !scales || !row_tmp || !row_out || !staging || !out))) return -1;
    for (size_t o = 0; o < 2; ++o) for (size_t h = 0; h < 4; ++h) {
        size_t table = o * 4 + h;
        if (engram_seeded_values_v2(left, left_len, tokens, count, (uint32_t)o + 2,
            vocab, (uint32_t)h, seed, rows[o], tables[table], lengths[table],
            indices, codes, scales, row_tmp, row_out)) return -1;
        for (size_t i = 0; i < count; ++i)
            memcpy(staging + i * 512 + table * 64, row_out + i * 64, 64 * sizeof(float));
    }
    if (count) memcpy(out, staging, count * 512 * sizeof(float));
    return 0;
}
