/* HOST candidate: caller supplies oldest-to-newest context and pinned multipliers. */
#include <stddef.h>
#include <stdint.h>

int engram_address_v2(const uint32_t *context, size_t order,
                      const uint32_t *multipliers, uint32_t rows,
                      uint32_t *out) {
    if (!context || !multipliers || !out || order == 0 || order > 3 || rows == 0)
        return -1;
    uint32_t h = 0;
    for (size_t i = 0; i < order; ++i)
        h ^= context[i] * multipliers[i]; /* unsigned multiplication wraps */
    h ^= h >> 15;
    h *= multipliers[order];
    h ^= h >> 13;
    *out = h % rows;
    return 0;
}
