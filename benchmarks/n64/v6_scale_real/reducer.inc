typedef void (*reducer)(float *, const slot *, const uint16_t *, float);

#define FIXED_ADD(l) dst[l] = t64_q6_scale_add(dst[l],value(out,0,l),signed_meta[l],a);
static void __attribute__((noinline)) reduce_fixed(float *dst, const slot *out,
                                                     const uint16_t *meta, float a)
{
    /* C permits access through the corresponding signed type. The tile's
     * uint16_t array provides the required alignment. */
    const int16_t *signed_meta = (const int16_t *)meta;
    LANES8(FIXED_ADD)
}
#undef FIXED_ADD

static float coefficient[MAX_SLABS];
static reducer reduce_tile;

static bool select_format(shape p, bool fixed)
{
    reduce_tile = fixed ? reduce_fixed : reduce6;
    for (unsigned s = 0; s < p.slabs; ++s) {
        coefficient[s] = alpha[s];
        if (fixed && !t64_q6_scale_prepare_vr4300(alpha[s],&coefficient[s]))
            return false;
        for (unsigned r = 0; r < p.rows; ++r) {
            const uint8_t *block = native + (r*p.slabs+s)*210;
            uint16_t *meta = packed.q6[s*tile_rows(p)+r/LANES].halves + Q6_DMA/2+r%LANES;
            if (fixed) {
                int16_t units;
                if (!t64_q6_scale_pack_le(block+208,&units))
                    return false;
                memcpy(meta,&units,sizeof units);
            } else {
                *meta = read16(block+208);
            }
        }
    }
    return true;
}

static void reduce(shape p, unsigned i)
{
    const unsigned rows = tile_rows(p);
    reduce_tile(actual + i%rows*LANES, &returned[i],
                packed.q6[i].halves + Q6_DMA/2, coefficient[i/rows]);
}
