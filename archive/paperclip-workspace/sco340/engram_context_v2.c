/* HOST candidate: assemble a causal window for the independent address primitive. */
#include <stddef.h>
#include <stdint.h>

int engram_address_v2(const uint32_t *, size_t, const uint32_t *, uint32_t, uint32_t *);

/* Buffers must not overlap. left and tokens contain vocabulary IDs only. */
int engram_context_v2(const uint32_t *left, size_t left_len,
                      const uint32_t *tokens, size_t count, size_t order,
                      uint32_t vocab, const uint32_t *multipliers,
                      uint32_t rows, uint32_t *out) {
    if ((!left && left_len) || (!tokens && count) || (!out && count) ||
        !multipliers || order < 2 || order > 3 || !vocab || !rows)
        return -1;
    for (size_t i = 0; i < left_len; ++i) if (left[i] >= vocab) return -1;
    for (size_t i = 0; i < count; ++i) if (tokens[i] >= vocab) return -1;
    uint32_t window[3] = {vocab, vocab, vocab};
    size_t history = order - 1;
    size_t take = left_len < history ? left_len : history;
    for (size_t i = 0; i < take; ++i)
        window[history - take + i] = left[left_len - take + i];
    for (size_t i = 0; i < count; ++i) {
        window[history] = tokens[i];
        if (engram_address_v2(window, order, multipliers, rows, out + i)) return -1;
        for (size_t j = 0; j < history; ++j) window[j] = window[j + 1];
    }
    return 0;
}
