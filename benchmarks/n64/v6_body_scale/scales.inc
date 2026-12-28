/* Frozen positions and binary16 words from body-planes.json. Slab-major
 * launch index is slab*8 + row/8 for this 64 by 768 band. */
typedef struct { unsigned fixture, row, slab; uint16_t bits; } scale_exception;
static const scale_exception exceptions[] = {
    {0,0,1,876}, {0,0,2,939},
    {1,1,1,994}, {1,2,1,976}, {1,3,0,919}, {1,3,2,1023},
    {1,7,0,941}, {1,7,1,854}, {1,7,2,1007}, {1,12,2,951},
};

static unsigned fixture_class;
static uint32_t exact_tiles;
static bool selective_scale;

static uint16_t outer(unsigned r, unsigned s)
{
    for (unsigned i = 0; i < sizeof exceptions/sizeof *exceptions; ++i) {
        const scale_exception e = exceptions[i];
        if (e.fixture == fixture_class && e.row == r && e.slab == s)
            return e.bits;
    }
    return 0x2400 | (pattern(r,s,0,3)&1023);
}

/* Reconstruct binary32 using integer normalization for half subnormals.
 * No subnormal binary32 operand is needed for any finite half value. */
static inline float exact_half(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h&0x8000u) << 16;
    const unsigned exp = (h >> 10)&31, frac = h&1023;
    if (exp)
        return from_bits(sign | ((exp == 31 ? 255 : exp+112) << 23) | frac << 13);
    if (!frac)
        return from_bits(sign);
    const unsigned shift = __builtin_clz(frac)-21;
    return from_bits(sign | ((113-shift) << 23) | (((frac << shift)&1023) << 13));
}

/* Independent arithmetic decoding for the finite reference path. */
static float oracle_half(uint16_t h)
{
    const int exp = (h >> 10)&31, frac = h&1023;
    const float magnitude = exp == 31 ? (frac ? NAN : INFINITY)
        : ldexpf((float)(frac + (exp ? 1024 : 0)),exp ? exp-25 : -24);
    return (h&0x8000) ? -magnitude : magnitude;
}
