static int carrier(void)
{
    static const unsigned char pad[PI_PAGE];
    const shape p = shapes[2];
    for (unsigned id = 0; id < 2; ++id) {
        fixture_salt = id*0x7423109u;
        make_fixture(p);
        repack(p);
        for (unsigned i = 0; i < tile_count(p); ++i) {
            if (fwrite(packed.q6[i].bytes,1,Q6_DMA,stdout) != Q6_DMA)
                return 1;
            for (unsigned j = Q6_DMA/2; j < sizeof(tile6)/2; ++j) {
                const uint16_t h = packed.q6[i].halves[j];
                fputc(h>>8,stdout);
                fputc(h&255,stdout);
            }
        }
        if (id == 0 && fwrite(pad,1,PI_PAGE-HEAD_BYTES,stdout) != PI_PAGE-HEAD_BYTES)
            return 1;
    }
    return ferror(stdout) != 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return carrier();
    if (donor_main())
        return 1;
    unsigned sz[REGIONS];
    workspace(32,sz);
    assert(workspace_total(sz) == 1237760);
    workspace(43,sz);
    assert(workspace_total(sz) == 1533632);
    assert(target(0) == 0x600040 && target(1) == 0x620040);
    assert(slot_start(1)-slot_start(0)-SLOT_BYTES == 50304);
    printf("V6L,HOST,workspace32=1237760,workspace43=1533632,slots=2,ok=1\n");
    return 0;
}
