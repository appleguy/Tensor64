/* Host-only sector reuse experiment, not the guest implementation or a timing
 * claim. Exercises the production SOL11 row decoder with synthetic sectors.
 * A real integration must retain raw evidence rows before buffer reuse, fence
 * PI/cache ownership, and keep the Engram vector live until its last consumer. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../heldout_x5_v6/x5v6_engram_real.h"

enum { LOOKUPS = 8, SECTOR = 512, WIDTH = 64 };
struct result {
    float vector[LOOKUPS * WIDTH];
    uint8_t evidence[LOOKUPS][X5R_ROW_BYTES];
    unsigned rewritten;
};

/* Simulated serial reads: each sector is consumed before its buffer can be
 * reused. Two buffers do not claim asynchronous read/compute overlap. */
static void decode(unsigned count, const uint8_t src[LOOKUPS][SECTOR],
                   const unsigned ent[LOOKUPS], struct result *out) {
    uint8_t buffers[LOOKUPS][SECTOR];
    memset(out, 0, sizeof(*out));
    for (unsigned j = 0; j < LOOKUPS; ++j) {
        assert(ent[j] < X5R_PER_SECTOR);
        uint8_t *sector = buffers[j % count];
        memcpy(sector, src[j], SECTOR);
        const uint8_t *row = sector + ent[j] * X5R_ENTRY_STRIDE;
        memcpy(out->evidence[j], row, X5R_ROW_BYTES);
        x5r_decode_row(row, out->vector + j * WIDTH, &out->rewritten);
    }
}

int main(void) {
    uint8_t sectors[LOOKUPS][SECTOR];
    unsigned entries[LOOKUPS];
    struct result reference, one, two;
    /* Cover every legal entry including the last, all FP16 input bit patterns,
     * and varied nibble order. The same raw row snapshots must survive reuse. */
    for (unsigned e = 0; e < X5R_PER_SECTOR; ++e) {
        for (unsigned scale = 0; scale < 65536; ++scale) {
            for (unsigned j = 0; j < LOOKUPS; ++j) {
                for (unsigned i = 0; i < SECTOR; ++i)
                    sectors[j][i] = (uint8_t)(i * 13u + j * 31u + scale);
                entries[j] = (e + j) % X5R_PER_SECTOR;
                uint8_t *row = sectors[j] + entries[j] * X5R_ENTRY_STRIDE;
                row[32] = (uint8_t)(scale >> 8);
                row[33] = (uint8_t)scale;
            }
            decode(8, sectors, entries, &reference);
            decode(1, sectors, entries, &one);
            decode(2, sectors, entries, &two);
            assert(memcmp(reference.vector, one.vector, sizeof(one.vector)) == 0);
            assert(memcmp(reference.vector, two.vector, sizeof(two.vector)) == 0);
            assert(memcmp(reference.evidence, one.evidence, sizeof(one.evidence)) == 0);
            assert(memcmp(reference.evidence, two.evidence, sizeof(two.evidence)) == 0);
            assert(reference.rewritten == one.rewritten && reference.rewritten == two.rewritten);
        }
    }
    puts("host sector reuse: 1/2/8 production row decode and evidence bytes match");
}
