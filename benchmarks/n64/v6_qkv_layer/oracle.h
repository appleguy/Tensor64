static _Alignas(64) uint16_t half_history[2][KV][CAP][WIDTH];
static _Alignas(64) float q_ref[D],k_ref[KV*WIDTH],v_ref[KV*WIDTH],attn_ref[D],o_ref[D];
static _Alignas(16) float score_ref[3*CAP];

static uint16_t prior_half(unsigned side,unsigned head,unsigned pos,unsigned col)
{
    const unsigned key=(side*1337+head*4231+pos*373+col*587)^((pos+1)*(col+173)*5181);
    if ((key&127)==0)
        return (key&128) ? 0x8001u : 0x0001u;
    return (uint16_t)((key&0x8000)|0x2c00|(key&0x3ff));
}

static void oracle_layer(void)
{
    const shape p=shapes[0];
    for (unsigned b=0;b<N_QK;++b) {
        k_fixture(p,b);
        reference(p);
        float *dst=b<12 ? q_ref+b*ROWS : k_ref+(b-12)*ROWS;
        memcpy(dst,expected,ROWS*sizeof(float));
    }
    for (unsigned b=V0;b<=V3;++b)
        for (unsigned r=0;r<ROWS;++r) {
            uint8_t native_row[STRIDE];
            for (unsigned j=0;j<STRIDE;++j)
                native_row[j]=train_v_byte(r,j,b);
            v_ref[(b-V0)*ROWS+r]=oracle_row(native_row,vmap.x);
        }
    rotate(q_ref,D);
    rotate(k_ref,KV*WIDTH);
    for (int side=0;side<2;++side)
        for (int h=0;h<KV;++h)
            for (int pos=0;pos<LIVE;++pos)
                for (int j=0;j<WIDTH;++j)
                    half_history[side][h][pos][j]=pos<LIVE-1 ? prior_half(side,h,pos,j) :
                        to_half((side ? v_ref : k_ref)[h*WIDTH+j]);
    tb_v6_scalar(q_ref,half_history[0][0][0],half_history[1][0][0],CAP,LIVE,attn_ref,score_ref);
    for (unsigned b=0;b<12;++b) {
        k_fixture(p,O0+b);
        output_reference(p,(const float (*)[K])attn_ref);
        memcpy(o_ref+b*ROWS,expected,ROWS*sizeof(float));
    }
}

static unsigned float_bad(const float *actual0,const float *expected0,unsigned n)
{
    unsigned bad=0;
    for (unsigned i=0;i<n;++i)
        bad+=bits(actual0[i])!=bits(expected0[i]);
    return bad;
}

static void seed_history(block_kv *kv)
{
    memset(kv,0xa5,sizeof *kv);
    for (int side=0;side<2;++side)
        for (int h=0;h<KV;++h)
            for (int pos=0;pos<LIVE-1;++pos)
                for (int j=0;j<WIDTH;++j)
                    (*kv)[side][h][pos][j]=from_half(prior_half(side,h,pos,j));
}

static unsigned history_bad(const block_kv *kv)
{
    unsigned bad=0;
    for (int side=0;side<2;++side)
        for (int h=0;h<KV;++h)
            for (int pos=0;pos<KV_BLOCK;++pos)
                for (int j=0;j<WIDTH;++j) {
                    const uint32_t expect=pos<LIVE ? bits(from_half(half_history[side][h][pos][j])) :
                                                   UINT32_C(0xa5a5a5a5);
                    bad+=bits((*kv)[side][h][pos][j])!=expect;
                }
    return bad;
}

#ifndef N64
static int host_layer(void)
{
    static block_kv kv;
    float q[D],keys[KV*WIDTH],out[D],score[3*CAP];
    init_frequency();
    build_phase(LIVE-1);
    k_fixture(shapes[0],0);
    set_value_fixture();
    oracle_layer();
    for (unsigned b=0;b<N_QK;++b) {
        k_fixture(shapes[0],b);
        reference(shapes[0]);
        float *dst=b<12 ? q+b*ROWS : keys+(b-12)*ROWS;
        memcpy(dst,expected,ROWS*sizeof(float));
    }
    seed_history(&kv);
    rotate(q,D);
    rotate(keys,KV*WIDTH);
    append_rounded(keys,v_ref,&kv);
    reader_t(q,&kv,out,score);
    if (float_bad(q,q_ref,D) || float_bad(keys,k_ref,KV*WIDTH) || history_bad(&kv) ||
        float_bad(out,attn_ref,D))
        return 1;
    for (unsigned b=0;b<12;++b) {
        const shape p=shapes[0];
        k_fixture(p,O0+b);
        prepare_from(p,(const float (*)[K])out);
        selective_scale=true;
        unsigned exceptions_seen;
        if (!classify_band(p,2,&exceptions_seen) || exceptions_seen)
            return 2;
        poison();
        for (unsigned t=0;t<tile_count(p);++t) {
            model_tile(p,t);
            reduce(p,t);
        }
        if (float_bad(actual,o_ref+b*ROWS,ROWS))
            return 3;
    }
    puts("V6QL,HOST_LAYER,live=34,reader=768,out=768,ok=1");
    return 0;
}
#endif
