#include "falcon_w8_matrix.h"
#include <stddef.h>
#include <string.h>

void (*falcon_w8_row_hook)(void);

static uint32_t be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | p[3];
}

/* IEEE binary16 to binary32, including subnormals and special values. */
float falcon_w8_f16_to_f32(uint16_t h)
{
    uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 31u, m = h & 1023u;
    uint32_t bits;
    if (!exp && !m) bits = sign;
    else if (!exp) {
        int e = -14;
        while (!(m & 1024u)) { m <<= 1; --e; }
        bits = sign | ((uint32_t)(e + 127) << 23) | ((m & 1023u) << 13);
    } else if (exp == 31u) bits = sign | 0x7f800000u | (m << 13);
    else bits = sign | ((exp + 112u) << 23) | (m << 13);
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t falcon_w8_f32_to_f16(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exponent = (bits >> 23) & 255u;
    uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 255u) return (uint16_t)(sign | 0x7c00u | (mantissa ? 0x0200u : 0));
    int e = (int)exponent - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mantissa |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t result = mantissa >> shift;
        uint32_t remainder = mantissa & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        result += remainder > half || (remainder == half && (result & 1u));
        return (uint16_t)(sign | result);
    }
    uint32_t result = ((uint32_t)e << 10) | (mantissa >> 13);
    uint32_t remainder = mantissa & 8191u;
    result += remainder > 4096u || (remainder == 4096u && (result & 1u));
    return (uint16_t)(sign | result);
}

static int code(const uint8_t *p)
{
    return *p < 128u ? (int)*p : (int)*p - 256;
}

static int64_t readout(int64_t dot)
{
    uint32_t bits = (uint32_t)((uint64_t)dot * 256u);
    return bits < 0x80000000u ? (int64_t)bits : (int64_t)bits - 4294967296LL;
}

bool falcon_w8_gemv(const uint8_t *slab, uint32_t rows, uint32_t cols,
                    const int16_t *act, float act_scale, bool head, float *out)
{
    if (!slab || !act || !out || !rows || !cols || cols % 32u) return false;
    uint32_t groups = cols / 32u;
    const uint8_t *meta = slab + (size_t)rows * cols;
    for (uint32_t r = 0; r < rows; ++r) {
        int64_t accum = 0;
        uint32_t first = be32(meta + (size_t)r * 4u);
        for (uint32_t g = 0; g < groups; ++g) {
            uint32_t m = be32(meta + ((size_t)g * rows + r) * 4u);
            if ((m >> 16) != (first >> 16) || (head && (m & 65535u) != 32767u)) return false;
            const uint8_t *w = slab + ((size_t)g * rows + r) * 32u;
            int64_t dot = 0;
            for (uint32_t c = 0; c < 32u; ++c)
                dot += (int64_t)act[g * 32u + c] * code(w + c);
            if (head) accum += dot;
            else {
                /* VMUDH/VMADH readout wraps to 32 bits before Q15 scaling. */
                int64_t scaled = readout(dot) * (int64_t)(m & 65535u);
                accum += scaled / 512 - (scaled < 0 && scaled % 512 != 0);
            }
        }
        double scale = (double)falcon_w8_f16_to_f32(first >> 16) * (double)act_scale;
        if (head) accum = readout(accum);
        out[r] = (float)((double)accum * (head ? 1.0 / 256.0 : 2.0 / 32767.0) * scale);
    }
    return true;
}

bool falcon_w8_gemv_dots_meta(const uint8_t *meta, uint32_t rows, uint32_t cols,
                              const int32_t *dots, float act_scale, bool head, float *out)
{
    if (!meta || !dots || !out || !rows || !cols || cols % 32u) return false;
    uint32_t groups = cols / 32u;
    /* Bound stack use even for large slabs. Within each tile, both metadata and
     * RSP dots are walked in their native group-major order. */
    for (uint32_t base = 0; base < rows; base += 32u) {
        uint32_t n = rows - base < 32u ? rows - base : 32u;
        int64_t accum[32] = {0};
        uint32_t wrapped[32] = {0}, first[32];
        for (uint32_t r = 0; r < n; ++r)
            first[r] = be32(meta + (size_t)(base + r) * 4u);
        for (uint32_t g = 0; g < groups; ++g) {
            if (falcon_w8_row_hook) falcon_w8_row_hook();
            size_t offset = (size_t)g * rows + base;
            for (uint32_t r = 0; r < n; ++r) {
                uint32_t m = be32(meta + (offset + r) * 4u);
                if ((m >> 16) != (first[r] >> 16) || (head && (m & 65535u) != 32767u)) return false;
                int32_t word = dots[offset + r];
                if (head) wrapped[r] += (uint32_t)word;
                else {
                    /* int32 x unsigned 16 bits fits in int64. The supported
                     * targets use arithmetic signed right shift. */
                    int64_t scaled = (int64_t)word * (int32_t)(m & 65535u);
                    accum[r] += scaled >> 9;
                }
            }
        }
        for (uint32_t r = 0; r < n; ++r) {
            double scale = (double)falcon_w8_f16_to_f32(first[r] >> 16) * (double)act_scale;
            if (head) accum[r] = wrapped[r] < 0x80000000u ? (int64_t)wrapped[r] : (int64_t)wrapped[r] - 4294967296LL;
            out[base + r] = (float)((double)accum[r] * (head ? 1.0 / 256.0 : 2.0 / 32767.0) * scale);
        }
    }
    return true;
}

bool falcon_w8_gemv_dots(const uint8_t *slab, uint32_t rows, uint32_t cols,
                         const int32_t *dots, float act_scale, bool head, float *out)
{
    if (!slab) return false;
    return falcon_w8_gemv_dots_meta(slab + (size_t)rows * cols, rows, cols,
                                    dots, act_scale, head, out);
}

bool falcon_w8_embedding_group(const uint8_t codes[32], const uint8_t meta[4], float out[32])
{
    uint32_t m = be32(meta);
    if ((m & 65535u) != 32767u) return false;
    float scale = falcon_w8_f16_to_f32(m >> 16);
    for (uint32_t c = 0; c < 32u; ++c) out[c] = code(codes + c) * scale;
    return true;
}

bool falcon_w8_embedding(const uint8_t *slab, uint32_t rows, uint32_t cols,
                         uint32_t row, float *out)
{
    if (!slab || !out || !rows || !cols || cols % 32u || row >= rows) return false;
    const uint8_t *meta = slab + (size_t)rows * cols;
    uint32_t groups = cols / 32u;
    for (uint32_t g = 0; g < groups; ++g) {
        size_t group_row = (size_t)g * rows + row;
        if (!falcon_w8_embedding_group(slab + group_row * 32u, meta + group_row * 4u,
                                      out + g * 32u)) return false;
    }
    return true;
}
