int main(void)
{
    for (unsigned f = 0; f < 3; ++f) {
        fixture_pack(f);
        memset(&raw,0xa5,sizeof raw);
        memset(&out,0xa5,sizeof out);
        prepare_act();
        for (unsigned s = 0; s < STRIPS; ++s)
            for (unsigned t = 0; t < TILES; ++t)
                for (unsigned g = 0; g < GROUPS; ++g)
                    for (unsigned l = 0; l < LANES; ++l) {
                        int32_t dot = 0;
                        for (unsigned c = 0; c < GROUP; ++c) {
                            const unsigned i = g*GROUP+c;
                            dot += weight[s][t][i][l]*act[s][i];
                        }
                        /* Scalar model of the two RSP accumulator stores. */
                        const uint64_t acc = (uint64_t)(int64_t)dot<<24;
                        raw.tiles[s][t][g].hi[l] = (uint16_t)(acc>>32);
                        raw.tiles[s][t][g].mid[l] = (uint16_t)(acc>>16);
                    }
        rank_hint();
        const Errors bad = verify(f);
        printf("V6J,HOST,fixture=%u,act_bad=%u,partial_bad=%u,dot_bad=%u,score_bad=%u,rank_bad=%u,guard_bad=%u,ok=%u\n",
               f,bad.act,bad.partial,bad.dot,bad.score,bad.rank,bad.guard,passed(bad));
        if (!passed(bad))
            return 1;
    }
    return 0;
}
