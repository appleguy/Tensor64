static int carrier(void)
{
    shape p = shapes[0];
    build_next_band(p);
    if (!valid_geometry(0,packed_bytes(p)))
        return 1;
    for (unsigned i = 0; i < tile_count(p); ++i) {
        fwrite(packed.q4[i].bytes,1,Q4_DMA,stdout);
        for (unsigned j = Q4_DMA/2; j < sizeof(tile4)/2; ++j) {
            const unsigned h = packed.q4[i].halves[j];
            fputc(h>>8,stdout);
            fputc(h&255,stdout);
        }
    }
    return ferror(stdout) != 0;
}

static bool equal(float x, float y)
{
    return bits(x) == bits(y) || (isnan(x) && isnan(y));
}

static bool lift_check(shape p)
{
    for (unsigned i = 0; i < tile_count(p); ++i) {
        if (!(exact_tiles & (UINT32_C(1) << i)))
            continue;
        const uint16_t *meta = packed.q4[i].halves+Q4_DMA/2;
        const float a = alpha[i/tile_rows(p)];
        for (unsigned l = 0; l < 8; ++l) {
            const float d = oracle_half(meta[l]), m = oracle_half(meta[8+l]);
            const float p_dot = value(&returned[i],0,l), n_dot = value(&returned[i],1,l);
            const float before = a*(d*p_dot - m*n_dot);
            const float after = (a*0.5f)*((2.0f*d)*p_dot - (2.0f*m)*n_dot);
            if (d*2.0f < 0x1p-14f || m*2.0f < 0x1p-14f ||
                d*2.0f > 65504.0f || m*2.0f > 65504.0f || !equal(before,after))
                return false;
        }
    }
    return true;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1],"carrier"))
        return carrier();
    for (unsigned h = 0; h <= UINT16_MAX; ++h) {
        float want = oracle_half(h);
#if defined(__FLT16_MANT_DIG__)
        const uint16_t word = h;
        _Float16 half;
        memcpy(&half,&word,sizeof half);
        want = (float)half;
#endif
        if (!equal(exact_half(h),want) || !equal(oracle_half(h),want))
            return 2;
    }
    unsigned total = 0;
    for (unsigned k = 0; k < SHAPES; ++k) {
        const shape p = shapes[k];
        unsigned count;
        if (!build_current_band(p,k,&count) || !valid_geometry(k,packed_bytes(p)) ||
            valid_geometry(k,packed_bytes(p)+8))
            return 3;
        total += count;
        prepare(p);
        reference(p);
        for (unsigned mode = 0; mode < 2; ++mode) {
            selective_scale = mode != 0;
            poison();
            for (unsigned i = 0; i < tile_count(p); ++i) {
                model_tile(p,i);
                reduce(p,i);
            }
            checks c = verify(p);
            if (c.raw || c.logits || c.guards || !lift_check(p))
                return 4;
        }
    }
    if (total != 10)
        return 5;
    printf("V6D,HOST,fields=65536,bands=3,paths=2,exceptions=%u,lift=1,ok=1\n",total);
    return 0;
}
