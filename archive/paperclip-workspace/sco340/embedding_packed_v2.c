#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Host candidate. Buffers must not overlap and must have the stated lengths. */
int embedding_packed_v2(const uint8_t *blob, size_t len, size_t rows, size_t cols,
                        const uint32_t *ids, size_t count, uint32_t *out) {
    if (!blob || !ids || !out || !rows || rows % 8 || !cols || cols % 64 || !count)
        return -1;
    if (rows > SIZE_MAX / cols || count > SIZE_MAX / cols ||
        count * cols > SIZE_MAX / sizeof(*out)) return -1;
    size_t codes = rows * cols / 2, tiles = (rows / 8) * (cols / 64);
    if (tiles > (SIZE_MAX - codes) / 2 || len != codes + 2 * tiles) return -1;
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= rows) return -1;
        for (size_t g = 0; g < cols / 64; ++g) {
            size_t tile = g * (rows / 8) + ids[i] / 8;
            unsigned scale = ((unsigned)blob[codes + 2 * tile] << 8) | blob[codes + 2 * tile + 1];
            if (scale & 0x8000) return -1;
            if (!scale) for (size_t j = 0; j < 256; ++j)
                if (blob[tile * 256 + j] != 0x88) return -1;
        }
    }
    for (size_t i = 0; i < count; ++i) for (size_t c = 0; c < cols; ++c) {
        size_t tile = (c / 64) * (rows / 8) + ids[i] / 8;
        unsigned scale = ((unsigned)blob[codes + 2 * tile] << 8) | blob[codes + 2 * tile + 1];
        size_t p = tile * 256 + ((c % 64) / 4) * 16 + (ids[i] % 8) * 2;
        unsigned word = ((unsigned)blob[p] << 8) | blob[p + 1];
        int code = (int)((word >> (4 * (c % 4))) & 15) - 8;
        float value = (float)(code * (int)scale) / 32768.0f;
        memcpy(&out[i * cols + c], &value, sizeof value);
    }
    return 0;
}
