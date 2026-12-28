#include <stdio.h>
#include "fixture.h"

int main(void)
{
    unsigned bad = 0, checked = 0;
    for (uint32_t seed = 0; seed < 4; ++seed) {
        for (unsigned j = 0; j < sizeof(live_cases) / sizeof(*live_cases); ++j) {
            const int live = live_cases[j];
            for (int cap = live; cap <= CAP; cap += CAP - live ? CAP - live : 1) {
                prepare(cap, 0x527d8b13u ^ seed);
                if (seed & 1)
                    for (int i = 0; i < OUT; ++i)
                        query[i] *= 0x1p5f;  /* Exercise the softmax cutoff. */
                oracle(query, keys, values, cap, live, want, scores);
                tb_v6_scalar(query, keys, values, cap, live, result, scores);
                bad += mismatches();
                tb_v6_grouped(query, keys, values, cap, live, result, scores);
                bad += mismatches();
                checked += 2 * OUT;
            }
        }
    }
    printf("ATTN,HOST,outputs=%u,bad=%u\n", checked, bad);
    return bad != 0;
}
