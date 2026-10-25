/* Fixture builder shared by the ROM (main.c) and the native host oracle (host_test.c).
 * DMEM map: act 0x000, scales 0x080, act sum 0x090, OUT 0x0c0, tile count 0x180, signature store 0x200 (ucode),
 * baseline constants 0x300 (v24..v27), merged constants 0x340 (v24 lanes e0..e3 = 15, 4096, 256, 16),
 * zero vectors 0x350..0x37f (signature accumulator reset), weights 0x400..0x7ff. */
#ifndef T64_LSUM_FIXTURE_H
#define T64_LSUM_FIXTURE_H
#include <stdint.h>
#include <string.h>
#include "../probe_rom1a/oracle_contract.h"

enum { DMEM_SIZE = 4096, WEIGHT = 0x400, OUT = 0x0c0, SIGOUT = 0x200, NROWS = 32, NCOLS = 64 };
static uint8_t dmem[DMEM_SIZE] __attribute__((aligned(16)));
static int16_t act[NCOLS];
static uint8_t codes[NROWS][NCOLS];
static int32_t expected[NROWS];
static unsigned fixture_id;

static void be16(unsigned off, uint16_t v) { dmem[off] = (uint8_t)(v >> 8); dmem[off + 1] = (uint8_t)v; }
static void be32(unsigned off, uint32_t v)
{
    dmem[off] = (uint8_t)(v >> 24); dmem[off + 1] = (uint8_t)(v >> 16);
    dmem[off + 2] = (uint8_t)(v >> 8); dmem[off + 3] = (uint8_t)v;
}
static uint16_t read16(const uint8_t *p) { return ((uint16_t)p[0] << 8) | p[1]; }

/* Weight codes differ per fixture (the old stopwatch probe used one weight image for all four); fixture 3 is all-15
 * (every 16-bit word 0xFFFF) so the lane sums wrap mod 2^16 and the vaddc carries are exercised. */
static unsigned weight_code(unsigned mode, unsigned r, unsigned c)
{
    if (mode == 3) return 15u;
    return ((r * 7u + c * 11u + (r ^ c) * 3u + 5u + mode * 13u) >> 1) & 15u;
}

static void init_fixture(unsigned mode)
{
    fixture_id = mode;
    const uint16_t scale = mode == 0 ? 512u : mode == 1 ? 1u : mode == 2 ? 32767u : 65535u;
    memset(dmem, 0, sizeof(dmem));
    int32_t sum = 0;
    for (unsigned c = 0; c < NCOLS; ++c) {
        int16_t x = mode == 3 ? (int16_t)((c & 1u) ? 8191 : -8191) : (int16_t)((int)((c * 173u + 41u) % 4093u) - 2046);
        act[c] = x;
        sum += x;
        be16(2 * c, (uint16_t)x);
    }
    be32(0x90, (uint32_t)sum);
    for (unsigned r = 0; r < NROWS; ++r) {
        int32_t centered[NCOLS];
        for (unsigned c = 0; c < NCOLS; ++c) {
            unsigned n = weight_code(mode, r, c);
            codes[r][c] = (uint8_t)n;
            centered[c] = (int32_t)n - 8;
            unsigned off = WEIGHT + (r / 8u) * 256u + (c / 4u) * 16u + (r % 8u) * 2u;
            uint16_t w = read16(&dmem[off]);
            unsigned shift = (c % 4u) * 4u;
            w = (uint16_t)((w & ~(15u << shift)) | (n << shift));
            be16(off, w);
        }
        expected[r] = t64_probe_grouped_contribution(t64_probe_dot_i32_i16(centered, act, NCOLS), scale);
    }
    for (unsigned i = 0; i < 4; ++i) be16(0x80 + 2 * i, scale);
    const uint16_t constants[4] = { 15, 4096, 256, 16 };
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned lane = 0; lane < 8; ++lane) be16(0x300 + i * 16 + lane * 2, constants[i]);
    for (unsigned lane = 0; lane < 8; ++lane) be16(0x340 + lane * 2, lane < 4 ? constants[lane] : 0);
}
#endif
