
static int carrier(void)
{
    static const uint8_t padding[SEAM-LOW-ASSET];
    make_packet(true);
    if (!select_format(shapes[0],true) ||
        fwrite(padding,1,sizeof padding,stdout) != sizeof padding)
        return 1;
    for (unsigned i = 0; i < tile_count(shapes[0]); ++i) {
        if (fwrite(packed.q6[i].bytes,1,Q6_DMA,stdout) != Q6_DMA)
            return 1;
        for (unsigned j = Q6_DMA/2; j < sizeof(tile6)/2; ++j) {
            const unsigned h = packed.q6[i].halves[j];
            fputc(h>>8,stdout);
            fputc(h&255,stdout);
        }
    }
    return ferror(stdout) != 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return carrier();
    if (strcmp(arms,"scsccscsscuu") || core_main() || !try_low(8) || !try_low(0) ||
        try_low(1) || try_low(2) || try_low(4))
        return 1;
    unsigned count_model = 0;
    uint8_t resident[CAPACITY];
    for (unsigned successor = 0; successor < 2; ++successor) {
        unsigned visited = 0;
        const shape p = shapes[0];
        make_packet(successor);
        reference(p);
        if (!select_format(p,true))
            return 1;
        if (successor) {
            if (!memcmp(resident,packed.q6,LOW) ||
                !memcmp(resident+LOW,(const uint8_t *)packed.q6+LOW,HIGH))
                return 1;
        } else {
            memcpy(resident,packed.q6,sizeof resident);
        }
        poison();
        for (unsigned half = 0; half < 2; ++half) {
            for (unsigned i = 0; i < HALF_SWEEP; ++i) {
                const unsigned tile = half_tile(half,i);
                if (visited&(1u<<tile) || (tile >= 8 && !(visited&(1u<<(tile-8)))))
                    return 1;
                visited |= 1u<<tile;
                model_tile(p,tile);
                reduce(p,tile);
            }
        }
        const checks c = verify(p);
        if (visited != 0xffff || c.raw || c.logits || c.guards)
            return 1;
        count_model += 16*LANES;
    }
    printf("V6CP,HOST,raw=%u,logits=128,paths=2,packets=2,ok=1\n",count_model);
    return 0;
}
