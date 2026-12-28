
static int carrier(void)
{
    static const uint8_t pad[PI_PAGE];
    size_t position = ASSET;
    for (unsigned r = 0; r < RANKS; ++r) {
        const size_t gap = source(r)-position;
        packet(r);
        if (!select_format(shapes[0],true) || fwrite(pad,1,gap,stdout) != gap)
            return 1;
        for (unsigned i = 0; i < TILES; ++i) {
            if (fwrite(packed.q6[i].bytes,1,Q6_DMA,stdout) != Q6_DMA)
                return 1;
            for (unsigned j = Q6_DMA/2; j < sizeof(tile6)/2; ++j) {
                const unsigned h = packed.q6[i].halves[j];
                fputc(h>>8,stdout);
                fputc(h&255,stdout);
            }
        }
        position = source(r)+PACKET;
    }
    return ferror(stdout) != 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return carrier();
    if (core_main() || select_order(depths,420) != 99 || target(2) == target(1))
        return 1;
    static planes p[2];
    static float out[2][ROWS], ref[RANKS][BAND];
    unsigned order_sensitive = 0;
    for (unsigned arm = 0; arm < 2; ++arm) {
        const unsigned order = arm ? select_order(depths,420) : 228;
        for (unsigned service = 0; service < RANKS; ++service) {
            const unsigned r = arm ? logical(order,service) : service;
            packet(r);
            reference(shapes[0]);
            if (!select_format(shapes[0],true))
                return 1;
            poison();
            for (unsigned t = 0; t < TILES; ++t) {
                model_tile(shapes[0],t);
                reduce(shapes[0],t);
            }
            const checks c = verify(shapes[0]);
            if (c.raw || c.logits || c.guards)
                return 1;
            for (unsigned i = 0; i < ROWS; ++i)
                p[arm].plane[r][i] = actual[i%BAND];
            memcpy(ref[r],expected,sizeof ref[r]);
        }
        for (unsigned i = 0; i < ROWS; ++i)
            out[arm][i] = start_residual(i);
        combine(out[arm],&p[arm]);
        for (unsigned i = 0; i < ROWS; ++i)
            if (bits(out[arm][i]) != bits(oracle_score(ref,i)))
                return 1;
    }
    for (unsigned i = 0; i < ROWS; ++i) {
        float sum = 0.0f;
        for (unsigned s = 0; s < RANKS; ++s) {
            const unsigned r = logical(99,s);
            sum += prob[r]*p[0].plane[r][i];
        }
        order_sensitive += bits(start_residual(i)+sum) != bits(out[0][i]);
    }
    if (!order_sensitive || memcmp(p[0].plane,p[1].plane,sizeof p[0].plane) ||
        memcmp(out[0],out[1],sizeof out[0]))
        return 1;
    printf("V6LO,HOST,raw=1024,planes=6144,out=1536,order_sensitive=%u,ok=1\n",order_sensitive);
    return 0;
}
