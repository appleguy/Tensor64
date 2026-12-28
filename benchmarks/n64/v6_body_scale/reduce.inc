#define EXACT_ADD(l) dst[l] += a * (exact_half(meta[l])*(float)value(out,0,l) - \
                                    exact_half(meta[8+l])*(float)value(out,1,l));
static void __attribute__((noinline)) reduce_exact(float *dst, const slot *out,
                                                    const uint16_t *meta, float a)
{
    LANES8(EXACT_ADD)
}
#undef EXACT_ADD
