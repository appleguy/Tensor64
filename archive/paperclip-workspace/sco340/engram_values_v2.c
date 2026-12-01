/* HOST candidate: compose bounded lookup and scale decoding. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
int engram_lookup_v2(const uint32_t *, size_t, const uint32_t *, size_t, size_t,
                     uint32_t, const uint32_t *, uint32_t, const uint8_t *, size_t,
                     uint32_t *, int8_t *, uint16_t *);
int engram_scale_v2(const int8_t *, uint16_t, float *);
/* All buffers nonoverlapping. Scratch capacities: count indices, count*64
   codes, count scales and count*64 floats. Output unchanged on error. */
int engram_values_v2(const uint32_t *left, size_t left_len, const uint32_t *tokens,
                     size_t count, size_t order, uint32_t vocab, const uint32_t *mult,
                     uint32_t rows, const uint8_t *table, size_t table_len,
                     uint32_t *indices, int8_t *codes, uint16_t *scales,
                     float *scratch, float *out) {
    if (count > SIZE_MAX / (64u * sizeof(float)) ||
        (count && (!indices || !codes || !scales || !scratch || !out))) return -1;
    if (engram_lookup_v2(left, left_len, tokens, count, order, vocab, mult, rows,
                         table, table_len, indices, codes, scales)) return -1;
    for (size_t i = 0; i < count; ++i)
        if (engram_scale_v2(codes + i * 64u, scales[i], scratch + i * 64u)) return -1;
    if (count) memcpy(out, scratch, count * 64u * sizeof(float));
    return 0;
}
