static int carrier(void)
{
    static const uint8_t pad[PI_PAGE];
    for (unsigned k = 0; k < SHAPES; ++k) {
        shape p = shapes[k];
        fixture_salt = salt_case(k,true);
        make_fixture(p);
        repack(p);
        if (!valid_geometry(k,packed_bytes(p)))
            return 1;
        for (unsigned i = 0; i < tile_count(p); ++i) {
            unsigned n = p.q6 ? Q6_DMA : Q4_DMA;
            const uint8_t *bytes = p.q6 ? packed.q6[i].bytes : packed.q4[i].bytes;
            const uint16_t *meta = p.q6 ? packed.q6[i].halves : packed.q4[i].halves;
            fwrite(bytes,1,n,stdout);
            for (unsigned j = n/2; j < (p.q6 ? sizeof(tile6) : sizeof(tile4))/2; ++j) {
                unsigned h = meta[j];
                fputc(h>>8,stdout);
                fputc(h&255,stdout);
            }
        }
        if (k+1 < SHAPES)
            fwrite(pad,1,PI_PAGE-lengths[k],stdout);
    }
    return ferror(stdout) != 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return carrier();
    for (unsigned k = 0; k < SHAPES; ++k)
        if (!valid_geometry(k,packed_bytes(shapes[k])) || valid_geometry(k,lengths[k]+8))
            return 1;
    return core_main();
}
