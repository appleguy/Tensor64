static int carrier(void)
{
    static uint8_t image[0x142000+Q_BYTES-TRAIN_ASSET];
    for (unsigned b=0; b<N_BAND; ++b) {
        if (!is_v(b))
            k_fixture(shapes[0],b);
        for (unsigned i=first[b]; i<first[b+1]; ++i) {
            const cut p=cuts[i];
            for (unsigned j=0; j<p.n; ++j)
                image[p.src-TRAIN_ASSET+j]=expected_byte(b,p.off+j);
        }
    }
    return fwrite(image,1,sizeof image,stdout)!=sizeof image;
}

int main(int argc,char **argv)
{
    const shape p=shapes[0];
    if (!geometry())
        return 1;
    if (argc==2 && !strcmp(argv[1],"carrier"))
        return carrier();
    for (unsigned b=0; b<N_QK; ++b) {
        unsigned exceptions_seen;
        k_fixture(p,b);
        if (!classify_band(p,2,&exceptions_seen))
            return 2;
        selective_scale=true;
        prepare(p);
        reference(p);
        poison();
        for (unsigned tile=0; tile<tile_count(p); ++tile) {
            model_tile(p,tile);
            reduce(p,tile);
        }
        checks c=verify(p);
        if (c.raw || c.logits || c.guards)
            return 3;
    }
    set_value_fixture();
    for (unsigned b=V0; b<=V3; ++b) {
        uint8_t weights[V_BYTES];
        for (unsigned i=0; i<V_BYTES; ++i)
            weights[i]=v_byte(i,b);
        for (unsigned s=0; s<2; ++s)
            project_stripe(weights+s*V_BYTES/2,vmap.out+s*STRIPE);
        if (verify_v(b,vmap.out))
            return 4;
        for (unsigned s=0; s<2; ++s)
            for (unsigned g=0; g<24; g+=8)
                project_groups(weights+s*V_BYTES/2,vmap.out+s*STRIPE,g);
        if (verify_v(b,vmap.out))
            return 5;
    }
    puts("V6QT,HOST,raw=6144,qk_out=1024,v_out=512,cuts=24,bytes=611328,ok=1");
    return 0;
}
