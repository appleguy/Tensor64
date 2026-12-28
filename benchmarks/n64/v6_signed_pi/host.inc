static int carrier(void)
{
    static const uint8_t pad[PI_PAGE];
    for (unsigned k = 0; k < LAYOUTS; ++k) {
        const layout l = layouts[k];
        const shape p = shapes[l.shape_id];
        const unsigned bytes = packed_bytes(p);
        make_packet(l,true);
        repack(p);
        prepare(p);
        if (!valid_geometry(k,bytes) || !select_format(p,l.fixed))
            return 1;
        for (unsigned i = 0; i < tile_count(p); ++i) {
            if (fwrite(packed.q6[i].bytes,1,Q6_DMA,stdout) != Q6_DMA)
                return 1;
            for (unsigned j = Q6_DMA/2; j < sizeof(tile6)/2; ++j) {
                const unsigned h = packed.q6[i].halves[j];
                fputc(h>>8,stdout);
                fputc(h&255,stdout);
            }
        }
        if (k+1 < LAYOUTS && fwrite(pad,1,PI_PAGE-bytes,stdout) != PI_PAGE-bytes)
            return 1;
    }
    return ferror(stdout) != 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return carrier();
    unsigned cases = 0;
    unsigned nchecks = 0;
    uint32_t bridge[MAX_ROWS] = {0};
    if (core_main())
        return 1;
    for (unsigned k = 0; k < LAYOUTS; ++k) {
        const layout l = layouts[k];
        const shape p = shapes[l.shape_id];
        const unsigned bytes = packed_bytes(p);
        unsigned balance[2][2] = {{0}};
        if (!valid_geometry(k,bytes) || valid_geometry(k,bytes+8))
            return 1;
        for (unsigned j = 0; arms(l)[j]; ++j) {
            ++cases;
            ++balance[bank_at(l,j) == 'd'][arms(l)[j] == 'a'];
        }
        if (balance[0][0] != balance[0][1] || balance[1][0] != balance[1][1] ||
            balance[0][0] != (l.dual_only ? 0u : 4u) || balance[1][0] != 4u)
            return 1;
        for (unsigned next = 0; next < 2; ++next) {
            make_packet(l,next);
            repack(p);
            prepare(p);
            reference(p);
            if (!select_format(p,l.fixed))
                return 1;
            poison();
            for (unsigned i = 0; i < tile_count(p); ++i) {
                model_tile(p,i);
                reduce(p,i);
            }
            checks c = verify(p);
            if (c.raw || c.logits || c.guards)
                return 1;
            if (!l.edge && next == 0) {
                for (unsigned r = 0; r < p.rows; ++r) {
                    if (l.fixed)
                        bridge[r] = bits(actual[r]);
                    else if (bridge[r] != bits(actual[r]))
                        return 1;
                }
            }
            ++nchecks;
        }
    }
    if (cases != CASES)
        return 1;
    printf("V6X,HOST,cases=%u,packets=%u,bridge=104,ok=1\n",cases,nchecks);
    return 0;
}
