/* Host reference for the Pebble-25M RSP tile GEMV v2 test ROM.
 *
 * Decodes the same T64TIL03 blocks and applies the same fixed-point contract
 * as the kernel (pebble_v2_tile.c), then prints the identical FNV-1a hash the
 * ROM prints.  No RSP, no hardware: HOST evidence.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "pebble_v2_fixture.h"
#include "pebble_v2_tile.h"

static uint32_t fnv1a(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 16777619u;
    }
    return h;
}

int main(void)
{
    int ok = 1;
    for (int i = 0; i < PEBBLE_V2_FIXTURE_COUNT; ++i) {
        const pebble_v2_fixture_t *f = &pebble_v2_fixtures[i];
        const int bb = pebble_v2_block_bytes(f->bits);
        const size_t out_count = (size_t)f->nblocks * f->ngroups * 8;
        int32_t out[PEBBLE_V2_FIXTURE_MAX_OUT];
        size_t mismatches = 0;
        for (uint32_t g = 0; g < f->ngroups; ++g)
            for (uint32_t b = 0; b < f->nblocks; ++b) {
                const uint8_t *blk = f->blocks + ((size_t)g * f->nblocks + b) * bb;
                int32_t row[8];
                pebble_v2_ref_block(f->bits, blk, f->x + 64 * g, row);
                memcpy(&out[((size_t)g * f->nblocks + b) * 8], row, sizeof row);
            }
        for (size_t k = 0; k < out_count; ++k)
            if (out[k] != f->expected[k])
                ++mismatches;
        const uint32_t h = fnv1a(out, out_count * sizeof(int32_t));
        printf("T64PB,MATRIX,name=%s,bits=%d,rows=%" PRIu32 ",cols=%" PRIu32
               ",groups=%" PRIu32 ",blocks=%" PRIu32 ",values=%zu,"
               "hash=%08" PRIx32 ",expected=%08" PRIx32 ",mismatches=%zu,"
               "out0=%" PRId32 ",out1=%" PRId32 ",out2=%" PRId32 ",out3=%" PRId32 "\n",
               f->name, f->bits, f->rows, f->cols, f->ngroups, f->nblocks,
               out_count, h, fnv1a(f->expected, out_count * sizeof(int32_t)),
               mismatches, out[0], out[1], out[2], out[3]);
        if (mismatches != 0)
            ok = 0;
    }
    printf("T64PB,HOST,DONE,ok=%d\n", ok);
    return ok ? 0 : 1;
}
