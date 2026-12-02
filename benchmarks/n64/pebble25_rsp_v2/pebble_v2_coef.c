#include "pebble_v2_coef.h"

#include <string.h>

typedef struct {
    int col, j, n, pos;
} field_t;

static int nbytes(int bits)
{
    return bits == 4 ? 32 : bits == 5 ? 40 : bits == 6 ? 48 : 0;
}

static int bias(int bits)
{
    return bits == 4 ? 8 : bits == 5 ? 16 : 32;
}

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

/* top = field with the highest bit position; rest keeps the source order. */
static int masked_fields(int bits, int b, field_t *top, field_t rest[2])
{
    field_t f[3] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
    const int n = byte_fields(bits, b, f);
    int ti = 0;
    for (int i = 1; i < n; ++i)
        if (f[i].pos > f[ti].pos)
            ti = i;
    *top = f[ti];
    int r = 0;
    for (int i = 0; i < n; ++i)
        if (i != ti)
            rest[r++] = f[i];
    return r;
}

static int coef_value(const field_t *f, const int8_t x[PEBBLE_V2_GROUP_COLS])
{
    return (int)x[f->col] << (16 + f->j - f->pos);
}

/* (k, slot) -> coefficient register index, slot 0 = top, 1.. = masked. */
static int coef_slot_index(int bits, int k, int s)
{
    int idx = 0;
    for (int kk = 0; kk < nbytes(bits) / 8; ++kk) {
        field_t top, rest[2] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        const int nr = masked_fields(bits, 8 * kk, &top, rest);
        for (int ss = 0; ss <= nr; ++ss) {
            if (kk == k && ss == s)
                return idx;
            ++idx;
        }
    }
    return -1;
}

static int mask_slots(int bits, uint16_t out[6])
{
    int n = 0;
    for (int b = 0; b < nbytes(bits); ++b) {
        field_t top, rest[2] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        const int nr = masked_fields(bits, b, &top, rest);
        for (int i = 0; i < nr; ++i) {
            const uint16_t m = (uint16_t)(((1u << rest[i].n) - 1u) << rest[i].pos);
            int seen = 0;
            for (int j = 0; j < n; ++j)
                if (out[j] == m)
                    seen = 1;
            if (!seen) {
                if (n >= 6)
                    return -1;
                out[n++] = m;
            }
        }
    }
    return n;
}

int pebble_v2_coef_table(int bits, const int8_t x[PEBBLE_V2_GROUP_COLS],
                         uint8_t out[PEBBLE_V2_COEF_BYTES])
{
    const int nb = nbytes(bits);
    if (nb == 0)
        return -1;

    int32_t vec[12][8];
    memset(vec, 0, sizeof vec);

    for (int b = 0; b < nb; ++b) {
        const int k = b >> 3, e = b & 7;
        field_t top, rest[2] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        const int nr = masked_fields(bits, b, &top, rest);
        const int xt = coef_value(&top, x);
        int vals[3];
        vals[0] = xt;
        for (int i = 0; i < nr; ++i)
            vals[1 + i] = coef_value(&rest[i], x) - xt;
        for (int s = 0; s <= nr; ++s) {
            const int v = vals[s];
            if (v < -32768 || v > 32767)
                return -1;
            const int idx = coef_slot_index(bits, k, s);
            if (idx < 0)
                return -1;
            vec[idx][e] = v;
        }
    }

    uint16_t consts[8] = { 0 };
    uint16_t masks[6];
    const int nm = mask_slots(bits, masks);
    if (nm < 0)
        return -1;
    for (int i = 0; i < nm; ++i)
        consts[i] = masks[i];
    consts[7] = (uint16_t)bias(bits);

    int sum = 0;
    for (int c = 0; c < PEBBLE_V2_GROUP_COLS; ++c)
        sum += x[c];
    const uint16_t neg = (uint16_t)(-sum);

    uint8_t *p = out;
    for (int i = 0; i < 12; ++i)
        for (int e = 0; e < 8; ++e) {
            *p++ = (uint8_t)((uint16_t)vec[i][e] >> 8);
            *p++ = (uint8_t)vec[i][e];
        }
    for (int i = 0; i < 8; ++i) {
        *p++ = (uint8_t)(consts[i] >> 8);
        *p++ = (uint8_t)consts[i];
    }
    for (int i = 0; i < 8; ++i) {
        *p++ = (uint8_t)(neg >> 8);
        *p++ = (uint8_t)neg;
    }
    return 0;
}
