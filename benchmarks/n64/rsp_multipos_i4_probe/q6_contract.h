#ifndef T64_RSP_MULTIPOS_Q6_CONTRACT_H
#define T64_RSP_MULTIPOS_Q6_CONTRACT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    T64MP_ROWS = 32,
    T64MP_COLS = 512,
    T64MP_GROUP = 64,
    T64MP_GROUPS = 8,
    T64MP_MAX_POSITIONS = 8,
    T64MP_CODE_BYTES = T64MP_ROWS * T64MP_COLS / 2,
    T64MP_SCALE_BYTES = (T64MP_ROWS / 8) * T64MP_GROUPS * 2,
    T64MP_ACT_BYTES = T64MP_COLS * 2,
    T64MP_OUTPUT_BYTES = T64MP_ROWS * 4,
};

static inline void t64mp_be16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)v;
}

static inline uint16_t t64mp_read_be16(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

/* Decode the production ScaledGemv_Batch output: for each eight-row group,
 * the RSP stores eight low uint16 halves followed by eight high halves. */
static inline bool t64mp_unpack_production_output(const uint8_t *raw,
                                                   unsigned rows,
                                                   int32_t *output)
{
    if (!raw || !output || !rows || (rows % 8u) != 0u) return false;
    for (unsigned base = 0; base < rows; base += 8u) {
        const uint8_t *group = raw + (size_t)base * 4u;
        for (unsigned i = 0; i < 8u; ++i) {
            const uint32_t low = t64mp_read_be16(group + i * 2u);
            const uint32_t high = t64mp_read_be16(group + 16u + i * 2u);
            const uint32_t bits = (high << 16) | low;
            const int64_t signed_value = bits <= INT32_MAX ? (int64_t)bits :
                                         (int64_t)bits - INT64_C(0x100000000);
            output[base + i] = (int32_t)signed_value;
        }
    }
    return true;
}

static inline void t64mp_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline uint32_t t64mp_read_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | p[3];
}

static inline void t64mp_store_code(uint8_t *codes, unsigned row,
                                    unsigned col, unsigned nibble)
{
    const size_t tile = (size_t)(col / 64) * (T64MP_ROWS / 8) + row / 8;
    const size_t off = tile * 256 + ((col % 64) / 4) * 16 + (row % 8) * 2;
    const unsigned shift = (col % 4) * 4;
    uint16_t word = t64mp_read_be16(codes + off);
    word = (uint16_t)((word & ~(uint16_t)(15u << shift)) | (uint16_t)(nibble << shift));
    t64mp_be16(codes + off, word);
}

static inline int t64mp_load_code(const uint8_t *codes, unsigned row,
                                  unsigned col)
{
    const size_t tile = (size_t)(col / 64) * (T64MP_ROWS / 8) + row / 8;
    const size_t off = tile * 256 + ((col % 64) / 4) * 16 + (row % 8) * 2;
    const uint16_t word = t64mp_read_be16(codes + off);
    return (int)((word >> ((col % 4) * 4)) & 15u) - 8;
}

static inline int64_t t64mp_floor_div_512(int64_t value)
{
    if (value >= 0) return value / 512;
    return -(((-value) + 511) / 512);
}

static inline uint16_t t64mp_fixture_scale(unsigned fixture)
{
    /* Keep the +/-8191 activation fixture int32-safe across all eight groups. */
    static const uint16_t scales[] = { 512, 1, 32767, 512 };
    return scales[fixture % 4];
}

static inline void t64mp_build_fixture(unsigned fixture,
                                       uint8_t codes[T64MP_CODE_BYTES],
                                       uint8_t scales[T64MP_SCALE_BYTES],
                                       int16_t act[T64MP_MAX_POSITIONS][T64MP_COLS],
                                       int32_t sums[T64MP_MAX_POSITIONS][T64MP_GROUPS])
{
    const uint16_t scale = t64mp_fixture_scale(fixture);
    for (size_t i = 0; i < T64MP_CODE_BYTES; ++i) codes[i] = 0;
    for (size_t i = 0; i < T64MP_SCALE_BYTES; i += 2) t64mp_be16(scales + i, scale);

    for (unsigned p = 0; p < T64MP_MAX_POSITIONS; ++p) {
        for (unsigned c = 0; c < T64MP_COLS; ++c) {
            const int value = fixture == 3 ?
                (((c + p) & 1u) ? 8191 : -8191) :
                (int)((c * 173u + p * 97u + 41u) % 4093u) - 2046;
            act[p][c] = (int16_t)value;
        }
        for (unsigned g = 0; g < T64MP_GROUPS; ++g) {
            int32_t sum = 0;
            for (unsigned c = g * T64MP_GROUP; c < (g + 1) * T64MP_GROUP; ++c)
                sum += act[p][c];
            sums[p][g] = sum;
        }
    }

    for (unsigned r = 0; r < T64MP_ROWS; ++r)
        for (unsigned c = 0; c < T64MP_COLS; ++c) {
            const unsigned nibble = ((r * 7u + c * 11u + (r ^ c) * 3u + 5u) >> 1) & 15u;
            t64mp_store_code(codes, r, c, nibble);
        }
}

/* Independent scalar int64 oracle; it does not call the production GEMV helpers. */
static inline bool t64mp_oracle(const uint8_t codes[T64MP_CODE_BYTES],
                                const uint8_t scales[T64MP_SCALE_BYTES],
                                const int16_t act[T64MP_COLS],
                                int32_t out[T64MP_ROWS])
{
    for (unsigned r = 0; r < T64MP_ROWS; ++r) {
        int64_t total = 0;
        for (unsigned g = 0; g < T64MP_GROUPS; ++g) {
            int64_t dot = 0;
            for (unsigned j = 0; j < T64MP_GROUP; ++j) {
                const unsigned c = g * T64MP_GROUP + j;
                dot += (int64_t)t64mp_load_code(codes, r, c) * act[c];
            }
            const size_t scale_off = ((size_t)g * (T64MP_ROWS / 8) + r / 8) * 2;
            total += t64mp_floor_div_512(dot * t64mp_read_be16(scales + scale_off));
        }
        if (total < INT32_MIN || total > INT32_MAX) return false;
        out[r] = (int32_t)total;
    }
    return true;
}

#endif
