#ifndef TENSOR64_PEBBLE_INTERNAL_H
#define TENSOR64_PEBBLE_INTERNAL_H

/* Shared internals between pebble_core.c (container, residency, matvec) and
 * pebble_ops.c (operator bodies). Not part of the guest ABI. */

#include "pebble_core.h"

/* Big-endian helpers. N64 is big-endian, hosts are little-endian: these are
 * byte reads on both, so both agree. */
static inline uint32_t pb_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline uint16_t pb_be16(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static inline float pb_f32_from_be(uint32_t bits)
{
    union { uint32_t u; float f; } v;
    v.u = bits;
    return v.f;
}

/* IEEE binary16 (big-endian payload) to float, exact. */
static inline float pb_half_from_be(uint16_t h)
{
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    union { uint32_t u; float f; } v;
    if (exp == 0u) {
        if (mant == 0u) {
            v.u = sign << 31;
            return v.f;
        }
        exp = 127u - 15u + 1u;
        while ((mant & 0x400u) == 0u) {
            mant <<= 1;
            exp -= 1u;
        }
        mant &= 0x3FFu;
        v.u = (sign << 31) | (exp << 23) | (mant << 13);
        return v.f;
    }
    if (exp == 31u) {
        v.u = (sign << 31) | 0x7F800000u | (mant << 13);
        return v.f;
    }
    v.u = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    return v.f;
}

/* y[rows] = W @ x for a quantized entry, streaming from the pack. */
bool pb_matvec(pb_model *m, const pb_entry *e, const float *x, float *y);

/* Resident (already loaded) F32 vector for a tensor id. */
const float *pb_resident(const pb_model *m, int32_t id);

/* Find a tensor by name; -1 if absent. */
int32_t pb_find(const pb_model *m, const char *name);

/* Extract one 8/6/5/4-bit code (sign-extended) from a packed row. */
static inline int32_t pb_code_at(const uint8_t *row, uint32_t bits, uint32_t i)
{
    if (bits == 8u)
        return (int32_t)(int8_t)row[i];
    if (bits == 6u) {
        const uint8_t *p = row + (i >> 2) * 3u;
        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
        uint32_t q = (v >> (6u * (i & 3u))) & 0x3Fu;
        return (int32_t)(q << 26) >> 26;
    }
    if (bits == 5u) {
        /* 8 codes per 5 bytes, LSB-first; 64-code groups are byte-aligned. */
        uint32_t bit = i * 5u;
        const uint8_t *p = row + (bit >> 3);
        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8);
        uint32_t q = (v >> (bit & 7u)) & 0x1Fu;
        return (int32_t)(q << 27) >> 27;
    }
    {
        uint32_t byte = row[i >> 1];
        uint32_t nib = (i & 1u) ? (byte >> 4) : (byte & 0x0Fu);
        return (int32_t)(nib << 28) >> 28;
    }
}

/* Operator entry points, exposed so the host diagnostics can time them. */
void pb_rmsnorm(const float *x, const float *w, float *out, uint32_t n, float eps);
bool pb_mamba_step(pb_model *m, uint32_t layer, uint32_t mi);
bool pb_attn_step(pb_model *m, uint32_t layer, uint32_t ai);

/* Slot indices inside m->idx[layer][]. */
#define PB_SLOT_LN     0
#define PB_SLOT_A_LOG  1
#define PB_SLOT_D      2
#define PB_SLOT_CONV_B 3
#define PB_SLOT_CONV_W 4
#define PB_SLOT_DT     5
#define PB_SLOT_IN     6
#define PB_SLOT_NORM   7
#define PB_SLOT_OUT    8
#define PB_SLOT_FC1    0
#define PB_SLOT_FC2    1
#define PB_SLOT_LN1    2
#define PB_SLOT_LN2    3
#define PB_SLOT_WO     4
#define PB_SLOT_WQKV   5

#endif
