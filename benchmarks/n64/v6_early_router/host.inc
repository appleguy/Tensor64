int main(void)
{
    unsigned checked = 0;
    if (WBYTES != 76800)
        return 1;
    for (unsigned f = 0; f < 2; ++f) {
        prepare(f != 0);
        oracle();
        for (unsigned r = 0; f && r < EXPERTS; ++r)
            if (want_rank[r] != r)
                return 2;
        for (unsigned a = 0; a < sizeof arms-1; ++a) {
            norm_exact();
            const bool post = arms[a] == 'p';
            const unsigned k = post ? POST : EARLY;
            (arms[a] == 'o' ? scores_interleaved : scores_exact)();
            select_exact(k);
            if (post)
                probabilities();
            errors bad = verify(k,post);
            if (bad.norm || bad.scores || bad.rank || bad.prob)
                return 3;
            ++checked;
        }
    }
    printf("V6E,HOST,cases=%u,be_bytes=%u,top8_tie=0/1/2/3/4/5/6/7,ok=1\n",checked,WBYTES);
    return checked != CASES;
}
