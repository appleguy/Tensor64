/* One decoded weight per code, two independent FP32 product/add chains.
 * The original epilogue applies the same decoded half to both block sums. */
#ifdef N64
static inline __attribute__((always_inline)) void schedule_prompt_block(
    const uint8_t *w, const float *in0, const float *in1, float *out0, float *out1)
{
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    float x0, x1, weight, p, q;
    unsigned index;
    __asm__ volatile (
        ".set push\n\t.set noreorder\n\t"
        "v6xp_dot_begin:\n\t"
        SCHEDULE
        "v6xp_dot_end:\n\t"
        ".set pop"
        : [a0] "+&f"(a0), [a1] "+&f"(a1), [a2] "+&f"(a2), [a3] "+&f"(a3),
          [b0] "+&f"(b0), [b1] "+&f"(b1), [b2] "+&f"(b2), [b3] "+&f"(b3),
          [x0] "=&f"(x0), [x1] "=&f"(x1), [weight] "=&f"(weight),
          [p] "=&f"(p), [q] "=&f"(q), [index] "=&r"(index)
        : [w] "r"(w), [in0] "r"(in0), [in1] "r"(in1), [lut] "r"(byte_float)
        : "memory");
    const float scale = scale_of(w);
    *out0 += ((a0 + a1) + (a2 + a3)) * scale;
    *out1 += ((b0 + b1) + (b2 + b3)) * scale;
}
#else
static inline void schedule_prompt_block(const uint8_t *w, const float *in0,
                                         const float *in1, float *out0, float *out1)
{
    float acc[2][4] = {{0}};
    for (unsigned k = 0; k < GROUP; ++k) {
        const float weight = byte_float[w[2 + k]];
        acc[0][k % 4] += in0[k] * weight;
        acc[1][k % 4] += in1[k] * weight;
    }
    const float scale = scale_of(w);
    *out0 += ((acc[0][0] + acc[0][1]) + (acc[0][2] + acc[0][3])) * scale;
    *out1 += ((acc[1][0] + acc[1][1]) + (acc[1][2] + acc[1][3])) * scale;
}
#endif

