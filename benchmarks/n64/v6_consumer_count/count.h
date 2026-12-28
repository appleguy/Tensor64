/* Inserted before the .24.10 wrapper. The SP consumer is unchanged. */
typedef struct { unsigned start, work_start, tail_start, end; } raw_count;

/* A fixed hand-scheduled gap keeps even the first dependent use four
 * instructions clear of MFC0. Named boundaries are audited in the ELF. */
#define SNAPSHOT(name) ({ \
    unsigned _stamp; \
    __asm__ volatile ( \
        ".set push\n.set noreorder\n" \
        ".globl v6_count_" #name "\nv6_count_" #name ":\n" \
        "mfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop" \
        : "=r"(_stamp) :: "memory"); \
    _stamp; \
})

typedef struct { unsigned raw, early, late; } sample;

#define TEST_GAP(gap, pre) \
static __attribute__((noinline,noclone)) sample gap_##gap##_##pre(unsigned anchor) \
{ \
    sample s; \
    __asm__ volatile ( \
        ".set push\n.set noreorder\n" \
        ".rept " #pre "\nnop\n.endr\n" \
        "mfc0 %0,$9\n.rept " #gap "\nnop\n.endr\n" \
        "subu %1,%0,%3\nnop\nnop\nsubu %2,%0,%3\n.set pop" \
        : "=&r"(s.raw), "=&r"(s.early), "=&r"(s.late) : "r"(anchor) : "memory"); \
    return s; \
}

TEST_GAP(0,0)
TEST_GAP(0,1)
TEST_GAP(1,0)
TEST_GAP(1,1)
TEST_GAP(2,0)
TEST_GAP(2,1)
TEST_GAP(4,0)
TEST_GAP(4,1)

static void count_microcheck(void)
{
    const unsigned gaps[] = {0,1,2,4};
    sample (*const probes[][2])(unsigned) = {
        {gap_0_0,gap_0_1}, {gap_1_0,gap_1_1},
        {gap_2_0,gap_2_1}, {gap_4_0,gap_4_1},
    };
    unsigned prid;
    __asm__ volatile ("mfc0 %0,$15\nnop\nnop\nnop\nnop" : "=r"(prid));
    debugf("V6P,COUNT_CPU,prid=0x%08x\n",prid);
    for (unsigned g = 0; g < 4; ++g) {
        unsigned minus1 = 0, equal = 0, plus1 = 0, other = 0;
        for (unsigned i = 0; i < 128; ++i) {
            const unsigned anchor = 0x13579bdfu + 0x9e37u*i;
            const sample s = probes[g][i & 1u](anchor);
            const unsigned delta = s.late-s.early;
            if (s.late != s.raw-anchor)
                ++other;
            else if (delta == 0)
                ++equal;
            else if (delta == 1)
                ++plus1;
            else if (delta == ~0u)
                ++minus1;
            else
                ++other;
        }
        debugf("V6P,COUNT,nops=%u,samples=128,minus1=%u,equal=%u,plus1=%u,other=%u\n",
               gaps[g],minus1,equal,plus1,other);
    }
}
