/* Portable independent decoder for host verification and future guest work. */
#include "codec_ref.h"
#include <string.h>

static int take(const uint8_t *src, size_t len, size_t *bit, unsigned n) {
    unsigned value = 0;
    if (*bit > len * 8 || n > len * 8 - *bit) return -1;
    while (n--) {
        value = (value << 1) | ((src[*bit / 8] >> (7 - *bit % 8)) & 1);
        ++*bit;
    }
    return (int)value;
}

int g3_lossless_tile_decode(const uint8_t *src, size_t len,
                            const uint8_t book[7], int raw, uint8_t out[1024]) {
    if (!src || !book || !out) return -1;
    if (raw) {
        if (len != 1024) return -1;
        memcpy(out, src, 1024);
        return 0;
    }
    size_t bit = 0;
    for (size_t i = 0; i < 1024; ++i) {
        unsigned value[2];
        for (int j = 0; j < 2; ++j) {
            int index = take(src, len, &bit, 3);
            if (index < 0) return -1;
            int code = index == 7 ? take(src, len, &bit, 4) : book[index];
            if (code < 0 || code > 15) return -1;
            value[j] = (unsigned)code;
        }
        out[i] = (uint8_t)(value[0] | ((value[1] ^ 8) << 4));
    }
    return 0;
}

int g3_q3_tile_decode(const uint8_t *src, size_t len, int8_t out[2048]) {
    if (!src || !out || len != 768) return -1;
    size_t bit = 0;
    for (size_t i = 0; i < 2048; ++i) {
        int q = take(src, len, &bit, 3);
        if (q < 0) return -1;
        out[i] = (int8_t)((q - 4) * 2);
    }
    return 0;
}
