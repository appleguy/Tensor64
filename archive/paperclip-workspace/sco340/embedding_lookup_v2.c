/* HOST candidate: lookup in an already decoded binary32 embedding table. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

int t64_embedding_lookup(const uint32_t *table, size_t vocab, size_t width,
                         const int64_t *ids, size_t count, uint32_t *out) {
    if (!table || !ids || !out || !vocab || !width || !count ||
        width > SIZE_MAX / sizeof(*out) ||
        vocab > SIZE_MAX / (width * sizeof(*out)) ||
        count > SIZE_MAX / (width * sizeof(*out))) return -1;
    for (size_t i = 0; i < count; ++i)
        if (ids[i] < 0 || (uint64_t)ids[i] >= vocab) return -1;
    for (size_t i = 0; i < count; ++i)
        memcpy(out + i * width, table + (size_t)ids[i] * width,
               width * sizeof(*out));
    return 0;
}
