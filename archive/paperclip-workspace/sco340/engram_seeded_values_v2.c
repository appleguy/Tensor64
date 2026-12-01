/* HOST candidate: derive multipliers locally before the checked value stage. */
#include <stddef.h>
#include <stdint.h>

int engram_multipliers_v2(uint32_t, uint32_t, uint64_t, uint32_t *);
int engram_values_v2(const uint32_t *, size_t, const uint32_t *, size_t, size_t,
                     uint32_t, const uint32_t *, uint32_t, const uint8_t *, size_t,
                     uint32_t *, int8_t *, uint16_t *, float *, float *);

/* Buffer capacities and nonoverlap are the underlying value stage's contract. */
int engram_seeded_values_v2(const uint32_t *left, size_t left_len,
    const uint32_t *tokens, size_t count, uint32_t order, uint32_t vocab,
    uint32_t head, uint64_t seed, uint32_t rows, const uint8_t *table,
    size_t table_len, uint32_t *indices, int8_t *codes, uint16_t *scales,
    float *scratch, float *out) {
    uint32_t mult[4];
    if (engram_multipliers_v2(order, head, seed, mult)) return -1;
    return engram_values_v2(left, left_len, tokens, count, order, vocab, mult,
                            rows, table, table_len, indices, codes, scales, scratch, out);
}
