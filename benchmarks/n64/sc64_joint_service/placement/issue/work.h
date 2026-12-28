/* The loop body is 14 scalar instructions including the backedge and its
   delay slot. The host exercises an independent unsigned C recurrence. */
#ifdef __mips__
__attribute__((noinline, noclone))
static uint32_t alu_block(uint32_t x)
{
    uint32_t y = x ^ UINT32_C(0xad926a0d), t, u;
    unsigned n = ITERATIONS;
    const uint32_t step = UINT32_C(0x9e3779b1);
    __asm__ volatile(
        ".set push\n\t"
        ".set noreorder\n\t"
        "1: addu %[x], %[x], %[step]\n\t"
        "sll %[t], %[x], 7\n\t"
        "srl %[u], %[x], 25\n\t"
        "or %[t], %[t], %[u]\n\t"
        "xor %[y], %[y], %[t]\n\t"
        "addu %[y], %[y], %[step]\n\t"
        "sll %[t], %[y], 11\n\t"
        "srl %[u], %[y], 21\n\t"
        "or %[t], %[t], %[u]\n\t"
        "xor %[x], %[x], %[t]\n\t"
        "addu %[x], %[x], %[y]\n\t"
        "addiu %[n], %[n], -1\n\t"
        "bnez %[n], 1b\n\t"
        "xor %[y], %[y], %[x]\n\t"
        ".set pop"
        : [x] "+&r"(x), [y] "+&r"(y), [n] "+&r"(n), [t] "=&r"(t), [u] "=&r"(u)
        : [step] "r"(step));
    return x ^ y;
}
#else
static uint32_t alu_block(uint32_t x)
{
    uint32_t y = x ^ UINT32_C(0xad926a0d);
    for (unsigned i = 0; i < ITERATIONS; ++i) {
        x += UINT32_C(0x9e3779b1);
        y ^= (x << 7) | (x >> 25);
        y += UINT32_C(0x9e3779b1);
        x ^= (y << 11) | (y >> 21);
        x += y;
        y ^= x;
    }
    return x ^ y;
}
#endif

#define DIGEST UINT32_C(0xf08404f9)
