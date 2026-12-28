#include <assert.h>
#include <stdio.h>
#include "fixture.h"

/* Model only the completed RSP output. Decode the actual tile pack,
   apply the centering/sum term used by the vector overlay, and encode
   the two output planes consumed by the production unpacker. */
static void emulate_command(unsigned rows)
{
    for (unsigned row = 0; row < rows; ++row) {
        int64_t acc = 0;
        for (unsigned g = 0; g < GROUPS; ++g) {
            const unsigned tile = g*(rows/8) + row/8;
            int32_t product = 0;
            for (unsigned j = 0; j < 64; ++j) {
                const uint16_t w = weights.codes[tile*128 + (j/4)*8 + row%8];
                product += ((w >> (4*(j%4))) & 15) * (int32_t)weights.act[g*64+j];
            }
            const int64_t q15 = (int64_t)(product - 8*weights.sums[g]) * weights.scales[tile];
            acc += q15 >= 0 ? q15/512 : -1 - ((-1-q15)/512);
        }
        const unsigned index = 16*(row/8) + row%8;
        output.raw[index] = (uint32_t)acc & 0xffff;
        output.raw[index+8] = (uint32_t)acc >> 16;
    }
}

int main(void)
{
    unsigned dots = 0, scores = 0;
    for (unsigned id = 0; id < CASES; ++id) {
        const plan p = make_plan(id);
        assert(p.rows == (id/8 ? 224 : 32));
        assert(p.live == (id/4%2 ? 32 : 16));
        assert(p.overlap == ((id+1)/2%2 != 0));
        prepare_inputs(p.rows);
        for (unsigned rep = 0; rep < REPS; ++rep) {
            prepare_outputs();
            if (p.overlap)
                attention(p.live);
            emulate_command(p.rows);
            if (!p.overlap)
                attention(p.live);
            unpack_dots(output.raw, p.rows, cpu.dots);
            scale_output(p.rows);
            const check r = verify_outputs(p, &output);
            assert(!(r.dot_bad || r.scale_bad || r.score_bad || r.guards));
            dots += p.rows;
            scores += p.live;
        }
        output.lo[63] ^= 1;
        cpu.dots[0] ^= 1;
        cpu.scaled[p.rows-1] = 20001;
        cpu.scores[p.live-1] = 20002;
        cpu.scores[p.live] = 0;
        const check bad = verify_outputs(p, &output);
        assert(bad.dot_bad == 1 && bad.scale_bad == 1 && bad.score_bad == 1 && bad.guards == 5);
    }
    printf("SUBMIT,HOST,cases=%u,samples=%u,dots=%u,scores=%u,corruption=ok\n",
           CASES, CASES*REPS, dots, scores);
}
