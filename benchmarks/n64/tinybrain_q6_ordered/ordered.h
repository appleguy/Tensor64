/* Native GGUF layout. Each pair handles two successive g16 groups with
 * identical bit shifts. The four sums still advance in native column order. */
static inline float tb_q6_fixed(const uint8_t *row, const float *in, int cols)
{
    float a = 0.0f, b = 0.0f, c = 0.0f, e = 0.0f;
    for (; cols > 0; cols -= 256, row += 210, in += 256) {
        const float d = scale_of(row + 208);
        const uint8_t *lo = row, *hi = row + 128;
        const signed char *s = (const signed char *)row + 192;
        const float *x = in;
        for (int half = 0; half < 2; ++half, lo += 64, hi += 32) {
#define Q6_CODE(i, ls, hs) (((l[i] >> (ls)) & 15) + ((h[i] >> (hs)) & 3) * 16 - 32)
#define Q6_PAIR(lo_plane, ls, hs) do {                                        \
    const uint8_t *l = lo + (lo_plane), *h = hi;                              \
    for (int group = 0; group < 2; ++group, ++s, l += 16, h += 16, x += 16) { \
        const float scale = d * *s;                                          \
        for (int j = 0; j < 16; j += 4) {                                    \
            a += x[j]     * (scale * Q6_CODE(j,     ls, hs));                 \
            b += x[j + 1] * (scale * Q6_CODE(j + 1, ls, hs));                 \
            c += x[j + 2] * (scale * Q6_CODE(j + 2, ls, hs));                 \
            e += x[j + 3] * (scale * Q6_CODE(j + 3, ls, hs));                 \
        }                                                                    \
    }                                                                        \
} while (0)
            Q6_PAIR(0, 0, 0);
            Q6_PAIR(32, 0, 2);
            Q6_PAIR(0, 4, 4);
            Q6_PAIR(32, 4, 6);
#undef Q6_PAIR
#undef Q6_CODE
        }
    }
    return (a + b) + (c + e);
}
