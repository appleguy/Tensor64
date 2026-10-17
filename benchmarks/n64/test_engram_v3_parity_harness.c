/* Small ctypes bridge for host-only Engram v3 hash/dequant parity tests. */
#include "engram_reference.h"

void t64_engram_hash_batch(const uint32_t *triples, size_t count, uint32_t *out) {
    for (size_t i = 0; i < count; i++) {
        const uint32_t *g = &triples[i * 3U];
        for (int k = 0; k < T64_ENGRAM_HEADS; k++) {
            out[i * T64_ENGRAM_TOTAL_TABLES + (size_t)k] =
                engram_v2_hash_o2(k, g[1], g[2], engram_table_rows[k]);
            out[i * T64_ENGRAM_TOTAL_TABLES + (size_t)T64_ENGRAM_HEADS + (size_t)k] =
                engram_v2_hash_o3(k, g[0], g[1], g[2], engram_table_rows[T64_ENGRAM_HEADS + k]);
        }
    }
}

void t64_engram_dequantize_int8_batch(const uint8_t *rows, size_t count, int d_head, float *out) {
    const size_t row_bytes = (size_t)d_head + 2U;
    for (size_t i = 0; i < count; i++) {
        engram_dequantize_row(&rows[i * row_bytes], &out[i * (size_t)d_head], d_head);
    }
}

void t64_engram_dequantize_int4_batch(const uint8_t *rows, size_t count, int d_head, float *out) {
    const size_t row_bytes = ((size_t)d_head + 1U) / 2U + 2U;
    for (size_t i = 0; i < count; i++) {
        engram_dequantize_row_int4(&rows[i * row_bytes], &out[i * (size_t)d_head], d_head);
    }
}
