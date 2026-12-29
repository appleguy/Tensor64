#ifndef T64_V8_EMBEDDING_GATHER_H
#define T64_V8_EMBEDDING_GATHER_H

#include <string.h>
#include "v8_lookup_generated.h"

static inline float v8_embedding_half(const uint8_t *p)
{
    unsigned exp = (p[0] >> 2) & 31u;
    unsigned fraction = ((p[0] & 3u) << 8) | p[1];
    uint32_t bits = (uint32_t)(p[0] & 128u) << 24;
    if (exp == 31) {
        bits |= UINT32_C(0x7f800000) | fraction << 13;
    } else if (exp) {
        bits |= (exp + 112) << 23 | fraction << 13;
    } else if (fraction) {
        exp = 113;
        while (fraction < 1024) {
            fraction <<= 1;
            --exp;
        }
        bits |= exp << 23 | (fraction & 1023u) << 13;
    }
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static inline void v8_embedding_decode_q4(const uint8_t *tile, unsigned lane, float *out)
{
    const float d = v8_embedding_half(tile + 1152 + 2 * lane);
    const float min = v8_embedding_half(tile + 1168 + 2 * lane);
    for (unsigned g = 0; g < 8; ++g) {
        float dg = d * tile[1024 + 8 * g + lane];
        float mg = min * tile[1088 + 8 * g + lane];
        for (unsigned j = 0; j < 32; j += 2) {
            uint8_t codes = tile[128 * g + 4 * j + lane];
            *out++ = dg * (codes & 15u) - mg;
            *out++ = dg * (codes >> 4) - mg;
        }
    }
}

static inline void v8_embedding_decode_q6(const uint8_t *tile, unsigned lane, float *out)
{
    const float d = v8_embedding_half(tile + 1664 + 2 * lane);
    for (unsigned g = 0; g < 16; ++g) {
        unsigned scale = tile[1536 + 8 * g + lane];
        float dg = d * ((int)(scale ^ 128u) - 128);
        for (unsigned j = 0; j < 16; ++j) {
            const uint8_t *codes = tile + 96 * g + 24 * (j / 4) + lane;
            int low = (codes[8 * (j % 4 / 2)] >> (4 * (j % 2))) & 15;
            int high = (codes[16] >> (2 * (j % 4))) & 3;
            *out++ = dg * (low + 16 * high - 32);
        }
    }
}

/* Gather the three exact slab tiles via a byte-slice reader. File base and
 * image_bytes describe the complete packed image. Scratch must be exclusive,
 * 16-byte aligned, and disjoint from out[768]. On error discard out. */
static inline int v8_gather_embedding(int (*read_at)(uint32_t, void *, size_t),
    uint32_t file_base, uint32_t image_bytes, unsigned token,
    void *scratch, size_t capacity, float *out)
{
    if (!read_at || !scratch || !out || ((uintptr_t)scratch & 15u) ||
        (file_base & 511u) || (image_bytes & 511u) ||
        (uint64_t)file_base + image_bytes > (uint64_t)UINT32_MAX + 1u)
        return -1;
    for (unsigned slab = 0; slab < 3; ++slab) {
        struct v8_band band;
        uint32_t offset;
        unsigned lane;
        if (v8_embedding(token, slab, &band, &offset, &lane)) return -1;
        unsigned tile = v8_embedding_tile_bytes(band.format);
        uint64_t start = (uint64_t)band.sector * 512u;
        if (tile > capacity || start + band.padded_bytes > image_bytes ||
            band.payload_in_sector + offset + tile > band.padded_bytes)
            return -1;
        uint32_t at = file_base + (uint32_t)start + band.payload_in_sector + offset;
        if (read_at(at, scratch, tile)) return -1;
        if (band.format == V8_Q4)
            v8_embedding_decode_q4(scratch, lane, out + 256 * slab);
        else
            v8_embedding_decode_q6(scratch, lane, out + 256 * slab);
    }
    return 0;
}

#endif
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24 */
