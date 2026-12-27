static inline uint32_t issue_packet_bits(int block, int lane)
{
    uint32_t bits;
    const unsigned char *p = (const unsigned char *)&sums[block];
    memcpy(&bits, p + lane * sizeof(bits), sizeof(bits));
    return bits;
}

static inline float issue_packet_dot(int block, int lane)
{
    float biased;
#ifdef __mips__
    /* The packet is word-aligned and big-endian. Force the direct FPU
     * load rather than letting GCC route the bitcast through a GPR. */
    typedef float __attribute__((may_alias)) packet_float;
    const packet_float *words = (const packet_float *)&sums[block];
    __asm__("lwc1 %0,%1" : "=f"(biased) : "m"(words[lane]));
#else
    uint32_t bits = issue_packet_bits(block, lane);
    memcpy(&biased, &bits, sizeof(biased));
#endif
    return biased - 12582912.0f;
}

#ifndef Q8_FULL_PACKET
static inline float issue_slice_dot(int block, int lane)
{
    int16_t high;
    memcpy(&high, &sums[block].high[lane], sizeof(high));
    return (float)((int32_t)high * 256 + (sums[block].middle[lane] >> 8));
}

#endif

#ifndef __mips__
static void issue_host_packet(void)
{
    for (int b = 0; b < SLAB; ++b) {
        uint32_t words[LANES];
        for (int l = 0; l < LANES; ++l)
            words[l] = (uint32_t)(0x4b400000 + unpack_sum(b, l));
        memcpy(&sums[b], words, sizeof(words));
    }
}
#endif
