#include <stdio.h>
#include "fixture.h"

int main(void)
{
    static const struct { uint32_t input; uint16_t half; uint32_t expanded; } vectors[] = {
        {0x00000000,0x0000,0x00000000}, {0x80000000,0x8000,0x80000000},
        {0x33000000,0x0000,0x00000000}, {0xb3000000,0x8000,0x80000000},
        {0x33000001,0x0001,0x33800000}, {0xb3000001,0x8001,0xb3800000},
        {0x387fc000,0x03ff,0x387fc000}, {0xb87fc000,0x83ff,0xb87fc000},
        {0x38800000,0x0400,0x38800000}, {0xb8800000,0x8400,0xb8800000},
        {0x3f801000,0x3c00,0x3f800000}, {0x3f803000,0x3c02,0x3f804000},
        {0x47800000,0x7bff,0x477fe000}, {0xc7800000,0xfbff,0xc77fe000},
    };
    for (unsigned i = 0; i < sizeof vectors/sizeof *vectors; ++i) {
        memset(incoming,0,sizeof incoming);
        incoming[1][3][63] = from_bits(vectors[i].input);
        for (int pos = 63; pos <= 64; ++pos) {
            append_h(pos);
            if (arena.data.half[1][3][pos][63] != vectors[i].half)
                return 1;
            append_f(pos);
            const block_kv *dst = pos < BLOCK ? &arena.data.wide.low : &arena.data.wide.high;
            if (bits_of((*dst)[1][3][pos%BLOCK][63]) != vectors[i].expanded)
                return 1;
        }
    }

    unsigned cases = 0;
    for (unsigned fixture = 0; fixture < 4; ++fixture, seed += 0x276bae11u) {
        set_query();
        if (fixture == 3)
            for (int i = 0; i < OUT; ++i)
                query[i] *= 128.0f;
        for (unsigned j = 0; j < sizeof live_cases/sizeof *live_cases; ++j) {
            const int live = live_cases[j];
            const char *arms = "hfu";
            void (*const read[])(int) = {lean_h,lean_f,lean_u};
            make_oracle(live);
            tb_v6_scalar(query,&arena.data.half[0][0][0][0],&arena.data.half[1][0][0][0],
                         CAP,live,result,scores);
            if (check_result())
                return 1;
            ++cases;
            for (unsigned arm = 0; arms[arm]; ++arm) {
                install_history(arms[arm],live-1);
                input_row(live-1);
                append(arms[arm],live-1);
                read[arm](live);
                if (check_kv(arms[arm],live) || check_result())
                    return 1;
                ++cases;
            }
        }
    }
    printf("V6KA,HOST,cases=%u,outputs=%u,edges=%zu,ok=1\n",cases,cases*OUT,
           sizeof vectors/sizeof *vectors);
    return 0;
}
