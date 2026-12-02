#include "pebble_v2_tile.h"

#include <string.h>

typedef struct {
    int col, j, n, pos;
} field_t;

static int byte_fields(int bits, int b, field_t f[3])
{
    if (bits == 4) {
        f[0] = (field_t){ b, 0, 4, 8 };
        f[1] = (field_t){ 32 + b, 0, 4, 12 };
        return 2;
    }
    if (bits == 5) {
        f[0] = (field_t){ b, 0, 5, 8 };
        if (b < 24) {
            f[1] = (field_t){ 40 + b, 2, 3, 13 };
            return 2;
        }
        const int i = b - 24;
        f[1] = (field_t){ 56 + (i & 7), i >> 3, 1, 13 };
        f[2] = (field_t){ 40 + i, 0, 2, 14 };
        return 3;
    }
    if (bits == 6) {
        const int q = b >> 4;
        f[0] = (field_t){ b, 0, 6, 8 };
        f[1] = (field_t){ 48 + (b & 15), 2 * q, 2, 14 };
        return 2;
    }
    return 0;
}

void pebble_v2_unpack_block(int bits, const uint8_t *blob,
                            uint8_t u[PEBBLE_V2_ROWS_PER_BLOCK][64],
                            uint16_t sc[PEBBLE_V2_ROWS_PER_BLOCK])
{
    const int nb = pebble_v2_nbytes(bits);
    memset(u, 0, PEBBLE_V2_ROWS_PER_BLOCK * 64);
    for (int b = 0; b < nb; ++b) {
        field_t f[3];
        const int nf = byte_fields(bits, b, f);
        for (int r = 0; r < PEBBLE_V2_ROWS_PER_BLOCK; ++r) {
            const unsigned v = (unsigned)blob[8 * b + r] << 8;
            for (int i = 0; i < nf; ++i) {
                const unsigned code = (v >> f[i].pos) & ((1u << f[i].n) - 1u);
                u[r][f[i].col] |= (uint8_t)(code << f[i].j);
            }
        }
    }
    for (int r = 0; r < PEBBLE_V2_ROWS_PER_BLOCK; ++r) {
        const uint8_t *p = blob + 8 * nb + 2 * r;
        sc[r] = (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
    }
}

void pebble_v2_ref_block(int bits, const uint8_t *blob,
                         const int8_t x[64],
                         int32_t out[PEBBLE_V2_ROWS_PER_BLOCK])
{
    uint8_t u[PEBBLE_V2_ROWS_PER_BLOCK][64];
    uint16_t sc[PEBBLE_V2_ROWS_PER_BLOCK];
    const int bias = pebble_v2_bias(bits);
    pebble_v2_unpack_block(bits, blob, u, sc);
    for (int r = 0; r < PEBBLE_V2_ROWS_PER_BLOCK; ++r) {
        int64_t dot = 0;
        for (int c = 0; c < 64; ++c)
            dot += (int64_t)((int)u[r][c] - bias) * (int64_t)x[c];
        const int e = (sc[r] >> 10) & 31;
        const int m = sc[r] & 0x3FF;
        const int64_t q15 = (int64_t)(1024 + m) << (e - 10);
        out[r] = (int32_t)((dot * q15) >> 20);
    }
}
