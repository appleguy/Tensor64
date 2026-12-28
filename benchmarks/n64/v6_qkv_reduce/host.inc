static int host_strip(void)
{
    const shape p=shapes[0];
    const uint16_t edges[]={0,0x8000,0x0001,0x83ff,0xbc00,0x7bff};
    for (unsigned b=0;b<N_QK;++b) {
        k_fixture(p,b);
        prepare(p);
        reference(p);
        if (!normal_metadata(packed.q4))
            return 1;
        poison();
        memset(actual,0,ROWS*sizeof(float));
        for (unsigned i=0;i<QK_STRIP_TILES;++i)
            model_tile(p,i);
        reduce_normal_strip(actual,returned,packed.q4,alpha);
        const checks got=verify(p);
        if (got.raw || got.logits || got.guards)
            return 2;
    }
    for (unsigned e=0;e<sizeof edges/sizeof *edges;++e) {
        const uint16_t edge=edges[e];
        k_fixture(p,0);
        prepare(p);
        packed.q4[1].halves[Q4_DMA/2+2]=edge;
        if (normal_metadata(packed.q4)!=(edge==0x7bff) ||
            bits(exact_half(edge))!=bits(oracle_half(edge)))
            return 3;
    }
    puts("V6QR,HOST_STRIP,bands=16,tiles=384,edges=6,ok=1");
    return 0;
}
