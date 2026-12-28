static int carrier(void)
{
    static uint8_t image[SEAM+SUFFIX-ASSET];
    fixture(false);
    for (unsigned j = 0; j < CAPACITY; ++j)
        image[PREV_SRC-ASSET+j] = packet_byte(j);
    fixture(true);
    for (unsigned j = 0; j < CAPACITY; ++j)
        image[PREFIX_SRC-ASSET+j] = packet_byte(j);
    return fwrite(image,1,sizeof image,stdout) != sizeof image;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return carrier();
    if (!try_suffix(0) || !try_suffix(8) || try_suffix(1) ||
        try_suffix(2) || try_suffix(4))
        return 1;
    shape p = shapes[0];
    for (unsigned next = 0; next < 2; ++next) {
        fixture(next != 0);
        prepare(p);
        reference(p);
        for (unsigned sliced = 0; sliced < 2; ++sliced) {
            unsigned visited = 0;
            poison();
            unsigned first = 0;
            while (first < ROW_TILES_GATE) {
                const unsigned n = !sliced ? ROW_TILES_GATE :
                    first == 0 ? FIRST_TILES : ROW_TILES_GATE-FIRST_TILES;
                for (unsigned i = 0; i < n*p.slabs; ++i) {
                    const unsigned tile = tile_index(first,n,i);
                    if (sliced && tile != (first ? last_rows : first_rows)[i])
                        return 2;
                    if (visited&(1u<<tile) ||
                        (tile >= ROW_TILES_GATE && !(visited&(1u<<(tile-ROW_TILES_GATE)))))
                        return 2;
                    visited |= 1u<<tile;
                    model_tile(p,tile);
                    reduce(p,tile);
                }
                first += n;
            }
            const checks c = verify(p);
            if (visited != 0xffffffu || c.raw || c.logits || c.guards)
                return 3;
        }
    }
    puts("V6G48,HOST,raw=1536,logits=256,paths=2,packets=2,ok=1");
    return 0;
}
