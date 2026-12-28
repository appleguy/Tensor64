#include "fixture.h"

int main(void)
{
    for (unsigned h = 0; h <= UINT16_MAX; ++h) {
        if ((h & 0x7fffu) >= 0x7c00u)
            continue;
        const float want = oracle_expand(h);
        if (bits_of(from_half(h)) != bits_of(want) || to_half(want) != h)
            return 1;
    }
    if (to_half(from_bits(1)) != 0 || to_half(from_bits(0x80000001)) != 0x8000)
        return 2;
    init_frequency();
    unsigned cases = 0;
    for (unsigned i = 0; i < sizeof positions / sizeof *positions; ++i)
        for (int q = 1; q >= 0; --q)
            for (unsigned a = 0; arms[a]; ++a) {
                const int pos = positions[i];
                const char arm = arms[a];
                const bool fp32 = arm == 's' || arm == 'f';
                const append_fn push = select_append(arm);
                prepare(pos, fp32);
                for (int l = 0; l < LAYERS; ++l) {
                    prepare_input(l, pos);
                    if (!l || arm == 'r')
                        build_phase(pos);
                    transform(l, pos, has_query(l, q), push);
                }
                if (!ok(verify(pos, fp32, q)))
                    return 3;
                cache[0].pre[1] ^= 1;
                if (verify(pos, fp32, q).guard != 1)
                    return 4;
                ++cases;
            }
    printf("V6PA,HOST,cases=%u,finite_half=63488,ok=1\n", cases);
    return cases != CASES;
}
