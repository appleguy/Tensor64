/* HOST candidate: bounded INT4 row lookup; raw FP16 bits remain uninterpreted. */
#include <stddef.h>
#include <stdint.h>
#include <limits.h>

int engram_context_v2(const uint32_t *, size_t, const uint32_t *, size_t,
                      size_t, uint32_t, const uint32_t *, uint32_t, uint32_t *);

/* Nonoverlapping buffers. Scratch has count entries; codes has count*64 bytes,
   scales has count entries. No output is published on an error. */
int engram_lookup_v2(const uint32_t *left, size_t left_len,
                     const uint32_t *tokens, size_t count, size_t order,
                     uint32_t vocab, const uint32_t *mult, uint32_t rows,
                     const uint8_t *table, size_t table_len, uint32_t *scratch,
                     int8_t *codes, uint16_t *scales) {
    if (!table || (!scratch && count) || (!codes && count) || (!scales && count) ||
        rows == 0 || (uint64_t)rows * 34u > SIZE_MAX ||
        table_len != (size_t)rows * 34u || count > SIZE_MAX / 64u) return -1;
    if (engram_context_v2(left, left_len, tokens, count, order, vocab, mult, rows, scratch))
        return -1;
    for (size_t i = 0; i < count; ++i) {
        const uint8_t *row = table + (size_t)scratch[i] * 34u;
        for (size_t j = 0; j < 64; ++j)
            codes[i * 64u + j] = (int8_t)((int)((row[j / 2] >> (4u * (j % 2))) & 15u) - 8);
        scales[i] = (uint16_t)(((uint16_t)row[32] << 8) | row[33]);
    }
    return 0;
}
