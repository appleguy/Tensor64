/* Compare every live value and every poison word in both physical planes
 * against the contiguous scalar half-precision oracle, including position 65. */
static void seed_history(block_kv *kv,int first_pos)
{
    memset(kv,0xa5,sizeof *kv);
    for (int side=0;side<2;++side)
        for (int h=0;h<KV;++h)
            for (int i=0;i<KV_BLOCK && i+first_pos<live_rows-1;++i)
                for (int j=0;j<WIDTH;++j)
                    (*kv)[side][h][i][j]=from_half(prior_half(side,h,first_pos+i,j));
}

static unsigned history_bad(const block_kv *kv,int first_pos)
{
    unsigned bad=0;
    for (int side=0;side<2;++side)
        for (int h=0;h<KV;++h)
            for (int i=0;i<KV_BLOCK;++i)
                for (int j=0;j<WIDTH;++j) {
                    const int pos=first_pos+i;
                    const uint32_t expect=pos<live_rows ? bits(from_half(half_history[side][h][pos][j])) :
                                                         UINT32_C(0xa5a5a5a5);
                    bad+=bits((*kv)[side][h][i][j])!=expect;
                }
    return bad;
}
