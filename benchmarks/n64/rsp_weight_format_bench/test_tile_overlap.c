/* Host-only model of the exact tile-bank staging schedule. No N64 I/O. */
#include "tile_overlap_math.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint16_t src[8][4][32][8];
static int16_t x[128];
static struct {
    uint32_t before;
    int16_t slab[4][128][8];
    uint32_t after;
} bank[2];

static void stage(unsigned tile, unsigned slab)
{
    unsigned b = tile & 1u;
    assert(bank[b].before == 0x1234abcd && bank[b].after == 0x5a30cafe);
    t64_tile_decode(bank[b].slab[slab], src[tile][slab]);
}

static void simulate(unsigned d, enum t64_tile_schedule mode)
{
    unsigned ns = d / 128u, prepared[8][4] = {{0}};
    memset(bank, 0x55, sizeof(bank));
    for (unsigned b = 0; b < 2; b++) {
        bank[b].before = 0x1234abcd;
        bank[b].after = 0x5a30cafe;
    }
    for (unsigned s = 0; s < ns; s++) { stage(0, s); prepared[0][s] = 1; }
    unsigned overlapped_preps = 0;
    for (unsigned t = 0; t < 8; t++) {
        unsigned cur = t & 1u;
        int64_t got[8] = {0};
        for (unsigned s = 0; s < ns; s++) {
            assert(prepared[t][s] == 1);
            for (unsigned row = 0; row < 8; row++)
                for (unsigned col = 0; col < 128; col++)
                    got[row] += (int64_t)bank[cur].slab[s][col][row] * x[col];
            /* Emulate RSP busy, then CPU next-tile preparation; current bank
             * must be completely immutable throughout this operation. */
            int16_t snapshot[4][128][8];
            memcpy(snapshot, bank[cur].slab, sizeof(snapshot));
            if (t + 1 < 8) {
                unsigned n = t64_tile_prepare_count(mode, s, ns);
                unsigned first = mode == T64_TILE_BURST ? 0u : s;
                for (unsigned j = 0; j < n; j++) {
                    assert(!prepared[t+1][first+j]);
                    stage(t+1, first+j);
                    prepared[t+1][first+j] = 1;
                    overlapped_preps++;
                }
            }
            assert(memcmp(snapshot, bank[cur].slab, sizeof(snapshot)) == 0);
        }
        for (unsigned row = 0; row < 8; row++) {
            int64_t ref = 0;
            for (unsigned s = 0; s < ns; s++)
                ref += t64_tile_reference_slab(src[t][s], x, row);
            assert(ref == got[row]);
            assert(ref >= INT32_MIN && ref <= INT32_MAX);
        }
        if (t + 1 < 8 && mode == T64_TILE_SERIAL)
            for (unsigned s = 0; s < ns; s++) {
                assert(!prepared[t+1][s]);
                stage(t+1, s);
                prepared[t+1][s] = 1;
            }
        assert(bank[0].before == 0x1234abcd && bank[0].after == 0x5a30cafe);
        assert(bank[1].before == 0x1234abcd && bank[1].after == 0x5a30cafe);
    }
    assert(overlapped_preps == (mode == T64_TILE_SERIAL ? 0u : 7u * ns));
}

static void test_result_decode(void)
{
    uint8_t raw[32] = {0};
    static const int32_t vals[8] = {0, -1, 1, 32768, -32769,
                                     0x1234567, -0x1234567, INT32_MIN};
    for (unsigned r = 0; r < 8; r++) {
        uint32_t bits = (uint32_t)vals[r];
        raw[2*r] = (uint8_t)(bits >> 24);
        raw[2*r+1] = (uint8_t)(bits >> 16);
        raw[16+2*r] = (uint8_t)(bits >> 8);
        raw[17+2*r] = (uint8_t)bits;
        assert(t64_tile_output_row(raw, r) == vals[r]);
    }
}

int main(void)
{
    for (unsigned c = 0; c < 128; c++) x[c] = (int16_t)((int)((c*17u) % 511u) - 255);
    for (unsigned t = 0; t < 8; t++)
        for (unsigned s = 0; s < 4; s++) t64_tile_pack(src[t][s], t, s);
    assert(memcmp(src[0][0], src[1][0], sizeof(src[0][0])) != 0);
    assert(memcmp(src[0][0], src[0][1], sizeof(src[0][0])) != 0);
    test_result_decode();
    for (unsigned d = 256; d <= 512; d *= 2)
        for (unsigned mode = T64_TILE_SERIAL; mode <= T64_TILE_STRIPED; mode++)
            simulate(d, (enum t64_tile_schedule)mode);
    puts("test_tile_overlap ok: d256/d512, 3 schedules, 64 outputs, bank immutability");
    return 0;
}
