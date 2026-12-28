#include <assert.h>
#include <stdio.h>

static void map(const placement *m)
{
    unsigned seen[DMEM_BYTES / 4] = {0};
    for (unsigned b = 0; b < m->banks; ++b) {
        const unsigned bases[] = {m->a[b],m->w[b],m->o[b]};
        const unsigned sizes[] = {m->act,m->tile,m->out};
        for (unsigned i = 0; i < 3; ++i) {
            assert((bases[i] & 15) == 0 && (sizes[i] & 15) == 0);
            assert(bases[i]+sizes[i] <= CONST_AT);
            for (unsigned off = bases[i]; off < bases[i]+sizes[i]; off += 4)
                assert(seen[off/4]++ == 0 && owned(m,off));
        }
    }
    for (unsigned off = 0; off < CONST_AT; off += 4)
        assert(owned(m,off) == (seen[off/4] != 0));
    assert(owned(m,CONST_AT) && owned(m,CONFIG_AT) && !owned(m,0xffc));
}

static void plan(unsigned slabs)
{
    unsigned stages = 1, writes = 0, reads = 1, reduced = 0;
    const unsigned n = slabs * ROW_TILES;
    for (unsigned i = 0; i < n; ++i) {
        if (i+1 < n) {
            assert(weight_bank(i) != weight_bank(i+1));
            ++reads;
            if ((i+1)%ROW_TILES == 0) {
                assert(act_bank(i) != act_bank(i+1));
                ++stages;
            }
        }
        if (i) {
            assert(weight_bank(i) != weight_bank(i-1));
            ++writes;
        }
        if (i >= 2) {
            assert(reduced == i-2 && reduced < writes-1);
            ++reduced;
        }
    }
    ++writes;
    reduced += 2;
    assert(stages == slabs && reads == n && writes == n && reduced == n);
}

int main(void)
{
    map(&single4);
    map(&dual4);
    map(&single6);
    plan(2);
    plan(3);
    puts("V6S,HOST_MAP,maps=3,dual_shapes=2,ok=1");
    return 0;
}
