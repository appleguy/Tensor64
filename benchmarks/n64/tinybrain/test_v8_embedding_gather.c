#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "v8_embedding_gather.h"

/* Independent LE binary16 conversion for the native GGUF decoders. */
static float scale_of(const uint8_t *p)
{
    unsigned bits = (unsigned)p[1] << 8 | p[0];
    int exp = (bits >> 10) & 31;
    unsigned frac = bits & 1023u;
    float v = exp == 31 ? (frac ? NAN : INFINITY) :
              ldexpf((float)(exp ? 1024 + frac : frac), exp ? exp - 25 : -24);
    return bits & 0x8000u ? -v : v;
}

#include "v8_blocks.h"

enum { MAX_TILE = 1680, BASE = 512 };
static uint32_t offsets[3], tile;
static uint8_t packed[3][MAX_TILE];
static unsigned calls, fail_call;

static int read_at(uint32_t at, void *dst, size_t bytes)
{
    assert(calls < 3 && at == BASE + offsets[calls] && bytes == tile);
    if (++calls == fail_call) return -1;
    memcpy(dst, packed[calls - 1], bytes);
    return 0;
}

int main(void)
{
    uint32_t image_bytes, token;
    unsigned count = 0, lanes = 0, tail_lanes = 0;
    _Alignas(16) uint8_t scratch[MAX_TILE];
    float actual[768], expected[768];
    assert(fread(&image_bytes, sizeof(image_bytes), 1, stdin) == 1);
    while (fread(&token, sizeof(token), 1, stdin) == 1) {
        uint8_t native[3 * 210];
        assert(fread(&tile, sizeof(tile), 1, stdin) == 1);
        assert(tile == 1184 || tile == 1680);
        assert(fread(offsets, sizeof(offsets), 1, stdin) == 1);
        size_t block = tile == 1184 ? 144 : 210;
        assert(fread(native, block, 3, stdin) == 3);
        for (unsigned slab = 0; slab < 3; ++slab) {
            struct v8_band band;
            uint32_t inside;
            unsigned lane;
            assert(fread(packed[slab], tile, 1, stdin) == 1);
            assert(!v8_embedding(token, slab, &band, &inside, &lane));
            assert(lane == token % 8 && offsets[slab] == band.sector * 512u + inside);
            assert(band.rows == (token < 31928 ? 104 : 72));
            if (tile == 1184) tb_v8_decode_q4(native + slab * block, expected + slab * 256);
            else tb_v8_decode_q6(native + slab * block, expected + slab * 256);
        }
        calls = 0;
        assert(!v8_gather_embedding(read_at, BASE, image_bytes, token, scratch, sizeof scratch, actual));
        assert(calls == 3 && !memcmp(actual, expected, sizeof actual));
        calls = 0;
        assert(v8_gather_embedding(read_at, BASE, image_bytes, token, scratch, tile - 1, actual));
        assert(calls == 0);
        fail_call = 2;
        assert(v8_gather_embedding(read_at, BASE, image_bytes, token, scratch, sizeof scratch, actual));
        assert(calls == 2);
        fail_call = 0;
        if (token < 31928) lanes |= 1u << (token % 8);
        else tail_lanes |= 1u << (token % 8);
        ++count;
    }
    assert(!ferror(stdin) && count == 40 && lanes == 255 && tail_lanes == 255);
    printf("%u real rows matched native decode, full and tail lane masks 0x%x/0x%x\n",
           count, lanes, tail_lanes);
    return 0;
}

/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24 */
