/* The dot uses the exact same eight accumulators and operand order as V6VB.
 * The assembly's destinations are early-clobber: none of the temporaries or
 * recurrences may alias a live input while the 32-code block is in progress. */
#ifdef N64
static inline __attribute__((always_inline)) void add_scheduled_pair(
    const uint8_t *w, const float *in, float *out0, float *out1)
{
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    float x, p, q;
    unsigned i, j;
    __asm__ volatile (
        ".set push\n\t.set noreorder\n\t"
        "v6x32_dot_begin:\n\t"
        SCHEDULE
        "v6x32_dot_end:\n\t"
        ".set pop"
        : [a0] "+&f"(a0), [a1] "+&f"(a1), [a2] "+&f"(a2), [a3] "+&f"(a3),
          [b0] "+&f"(b0), [b1] "+&f"(b1), [b2] "+&f"(b2), [b3] "+&f"(b3),
          [x] "=&f"(x), [p] "=&f"(p), [q] "=&f"(q), [i] "=&r"(i), [j] "=&r"(j)
        : [w] "r"(w), [in] "r"(in), [lut] "r"(byte_float)
        : "memory");
    *out0 += ((a0 + a1) + (a2 + a3)) * scale_of(w);
    *out1 += ((b0 + b1) + (b2 + b3)) * scale_of(w + BLOCK);
}
#else
static inline void add_scheduled_pair(const uint8_t *w, const float *in,
                                      float *out0, float *out1)
{
    /* Portable mirror for format, recurrence and independent oracles. Ares
     * exercises the actual assembly with the same generated input. */
    float acc[2][4] = {{0}};
    for (unsigned k = 0; k < GROUP; ++k) {
        acc[0][k % 4] += in[k] * byte_float[w[2 + k]];
        acc[1][k % 4] += in[k] * byte_float[w[BLOCK + 2 + k]];
    }
    for (unsigned row = 0; row < 2; ++row) {
        const float *accum = acc[row];
        float *out = row ? out1 : out0;
        *out += ((accum[0] + accum[1]) + (accum[2] + accum[3])) * scale_of(w + row * BLOCK);
    }
}
#endif

