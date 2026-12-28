typedef void (*value_project)(const uint8_t *,float *,unsigned,unsigned);

static inline __attribute__((always_inline)) void
add_wide(const uint8_t *weights,const float *input,float *out)
{
    float sums[4];
#ifdef __mips__
    asm volatile(
        ".set push\n\t"
        ".set noreorder\n\t"
        /* DOT_ASM */
        ".set pop"
        : [s0] "=&f"(sums[0]), [s1] "=&f"(sums[1]),
          [s2] "=&f"(sums[2]), [s3] "=&f"(sums[3])
        : [weights] "r"(weights), [input] "r"(input), [lut] "r"(byte_float)
        : "$8", "$9", "$10", "$11", "$12", "$13", "$14", "$15",
          "$f0", "$f1", "$f2", "$f3", "$f4", "$f5", "$f6", "$f7",
          "$f8", "$f9", "$f10", "$f11", "$f12", "$f13", "$f14", "$f15",
          "$f16", "$f17", "$f18", "$f19", "$f20", "$f21", "$f22", "$f23",
          "$f24", "$f25", "memory");
#else
    float acc[4][4]={{0}};
    for (unsigned k=0; k<GROUP; ++k)
        for (unsigned row=0; row<4; ++row)
            acc[row][k%4]+=input[k]*byte_float[weights[row*BLOCK+2+k]];
    for (unsigned row=0; row<4; ++row)
        sums[row]=(acc[row][0]+acc[row][1])+(acc[row][2]+acc[row][3]);
#endif
    for (unsigned row=0; row<4; ++row)
        out[row]+=sums[row]*scale_of(weights+row*BLOCK);
}

static void __attribute__((noinline))
project_wide(const uint8_t *restrict w,float *restrict out,unsigned first_group,unsigned groups)
{
    if (!first_group)
        memset(out,0,STRIPE*sizeof(float));
    w+=first_group*STRIPE*BLOCK;
    for (unsigned g=first_group; g<first_group+groups; ++g) {
        const float *x=vmap.x+g*GROUP;
        for (unsigned row=0; row<STRIPE; row+=4,w+=4*BLOCK)
            add_wide(w,x,out+row);
    }
}
