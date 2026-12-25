#include <libdragon.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline uint32_t read_prid(void) {
    uint32_t x;
    asm volatile("mfc0 %0,$15" : "=r"(x));
    return x;
}

static inline uint32_t read_cfc0(uint32_t reg) {
    uint32_t x;
    asm volatile("cfc1 %0,$%1" : "=r"(x) : "i"(reg));
    return x;
}

static inline uint32_t read_fcr0(void) { return read_cfc0(0); }
static inline uint32_t read_fcr31(void) { return read_cfc0(31); }

/* Compare an isolated multiply against a back-to-back multiply pair.
 * Every arithmetic input is passed as raw IEEE-754 bits. */
static int test_fp_pair(uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                        uint32_t *ref_first_out, uint32_t *got_first_out,
                        uint32_t *ref_second_out, uint32_t *got_second_out) {
    uint32_t ref_first, ref_second, got_first, got_second;
    asm volatile(
        ".set push\n"
        ".set noreorder\n"
        "mtc1 %[a], $f2\n"
        "mtc1 %[b], $f3\n"
        "mtc1 %[c], $f4\n"
        "mtc1 %[d], $f5\n"
        "nop\nnop\nnop\nnop\n"
        "mul.s $f10,$f4,$f5\n"
        "nop\nnop\nnop\nnop\n"
        "mul.s $f11,$f2,$f3\n"
        "nop\nnop\nnop\nnop\n"
        "mul.s $f0,$f2,$f3\n"
        "mul.s $f1,$f4,$f5\n"
        "nop\nnop\nnop\nnop\n"
        "mfc1 %[rf],$f11\n"
        "mfc1 %[gf],$f0\n"
        "mfc1 %[rs],$f10\n"
        "mfc1 %[gs],$f1\n"
        "nop\nnop\n"
        ".set pop\n"
        : [rf] "=&r"(ref_first), [gf] "=&r"(got_first),
          [rs] "=&r"(ref_second), [gs] "=&r"(got_second)
        : [a] "r"(a), [b] "r"(b), [c] "r"(c), [d] "r"(d)
        : "$f0", "$f1", "$f2", "$f3", "$f4", "$f5", "$f10", "$f11");
    *ref_first_out = ref_first;
    *got_first_out = got_first;
    *ref_second_out = ref_second;
    *got_second_out = got_second;
    return (ref_first != got_first) || (ref_second != got_second);
}

static int test_fp_then_mult(uint32_t a, uint32_t b, uint32_t x, uint32_t y,
                             uint32_t *ref_out, uint32_t *got_out) {
    uint32_t ref, got;
    int32_t sx = (int32_t)x, sy = (int32_t)y;
    asm volatile(
        ".set push\n"
        ".set noreorder\n"
        "mtc1 %[a], $f2\n"
        "mtc1 %[b], $f3\n"
        "nop\nnop\nnop\nnop\n"
        "mult %[x],%[y]\n"
        "nop\nnop\nnop\nnop\n"
        "mflo %[ref]\n"
        "nop\n"
        "mul.s $f0,$f2,$f3\n"
        "mult %[x],%[y]\n"
        "nop\nnop\nnop\nnop\n"
        "mflo %[got]\n"
        "nop\n"
        ".set pop\n"
        : [ref] "=&r"(ref), [got] "=&r"(got)
        : [a] "r"(a), [b] "r"(b), [x] "r"(sx), [y] "r"(sy)
        : "$f0", "$f2", "$f3", "hi", "lo");
    *ref_out = ref;
    *got_out = got;
    return ref != got;
}

static int test_fp_then_multu(uint32_t a, uint32_t b, uint32_t x, uint32_t y,
                              uint32_t *ref_out, uint32_t *got_out) {
    uint32_t ref, got;
    asm volatile(
        ".set push\n"
        ".set noreorder\n"
        "mtc1 %[a], $f2\n"
        "mtc1 %[b], $f3\n"
        "nop\nnop\nnop\nnop\n"
        "multu %[x],%[y]\n"
        "nop\nnop\nnop\nnop\n"
        "mflo %[ref]\n"
        "nop\n"
        "mul.s $f0,$f2,$f3\n"
        "multu %[x],%[y]\n"
        "nop\nnop\nnop\nnop\n"
        "mflo %[got]\n"
        "nop\n"
        ".set pop\n"
        : [ref] "=&r"(ref), [got] "=&r"(got)
        : [a] "r"(a), [b] "r"(b), [x] "r"(x), [y] "r"(y)
        : "$f0", "$f2", "$f3", "hi", "lo");
    *ref_out = ref;
    *got_out = got;
    return ref != got;
}

static uint32_t rng_state = 0x6a09e667u;
static uint32_t next_rand(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

int main(void) {
    static const uint32_t special[] = {
        0x00000000u, /* +0 */
        0x80000000u, /* -0 */
        0x7f800000u, /* +Inf */
        0xff800000u, /* -Inf */
    };
    static const uint32_t values[] = {
        0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u,
        0x3f800000u, 0xbf800000u, 0x3f000000u, 0x40000000u,
        0x40400000u, 0x3fc00000u, 0x7f7fffffu, 0x00800000u,
    };
    const unsigned nspecial = sizeof(special) / sizeof(special[0]);
    const unsigned nvalues = sizeof(values) / sizeof(values[0]);

    debug_init(DEBUG_FEATURE_LOG_USB | DEBUG_FEATURE_LOG_EMU);
    timer_init();

    uint32_t prid = read_prid();
    uint32_t fcr0 = read_fcr0();
    uint32_t fcr31 = read_fcr31();
    debugf("CPU_DIAG,START,prid=0x%08lx,rev=0x%02lx,fcr0=0x%08lx,fcr31=0x%08lx\n",
           (unsigned long)prid, (unsigned long)(prid & 0xffu),
           (unsigned long)fcr0, (unsigned long)fcr31);
    /* Disable FP exceptions and enable flush-to-zero (FS bit 24) so
       denormal results return default values instead of raising the
       non-maskable unimplemented-operation exception. */
    uint32_t fcsr = 1u << 24;
    asm volatile("ctc1 %0,$31\nnop\nnop\nnop\nnop\n" :: "r"(fcsr) : "memory");

    unsigned fp_pairs = 0, fp_mismatch = 0;
    unsigned first_mismatch = 0;
    int printed = 0;
    for (unsigned ai = 0; ai < nspecial; ai++) {
        for (unsigned bi = 0; bi < nvalues; bi++) {
            uint32_t a = special[ai], b = values[bi];
            for (unsigned ci = 0; ci < nvalues; ci++) {
                for (unsigned di = 0; di < nvalues; di++) {
                    uint32_t c = values[ci], d = values[di];
                    uint32_t rf, gf, rs, gs;
                    int bad = test_fp_pair(a, b, c, d, &rf, &gf, &rs, &gs);
                    fp_pairs++;
                    if (bad) {
                        fp_mismatch++;
                        if (rf != gf) first_mismatch++;
                        if (printed < 8) {
                            debugf("CPU_DIAG,FP_MISMATCH,idx=%u,a=%08lx,b=%08lx,c=%08lx,d=%08lx,"
                                   "rf=%08lx,gf=%08lx,rs=%08lx,gs=%08lx\n",
                                   fp_pairs - 1,
                                   (unsigned long)a, (unsigned long)b,
                                   (unsigned long)c, (unsigned long)d,
                                   (unsigned long)rf, (unsigned long)gf,
                                   (unsigned long)rs, (unsigned long)gs);
                            printed++;
                        }
                    }
                }
            }
        }
    }

    unsigned rand_pairs = 0, rand_mismatch = 0;
    for (unsigned iter = 0; iter < 200000u; iter++) {
        uint32_t ra = next_rand(), rb = next_rand();
        uint32_t rc = next_rand(), rd = next_rand();
        /* Keep finite normal operands to avoid VR4300 unimplemented-op
           traps for denormal/NaN operands. */
        uint32_t ra_n = (ra & 0x807fffffu) | ((110u + (ra % 36u)) << 23);
        uint32_t rb_n = (rb & 0x807fffffu) | ((110u + (rb % 36u)) << 23);
        uint32_t rc_n = (rc & 0x807fffffu) | ((110u + (rc % 36u)) << 23);
        uint32_t rd_n = (rd & 0x807fffffu) | ((110u + (rd % 36u)) << 23);
        uint32_t a = (iter & 1u) ? special[next_rand() % nspecial] : ra_n;
        uint32_t b = (iter & 2u) ? special[next_rand() % nspecial] : rb_n;
        uint32_t c = rc_n;
        uint32_t d = rd_n;
        if ((iter % 7u) == 0) c = values[next_rand() % nvalues];
        if ((iter % 11u) == 0) d = values[next_rand() % nvalues];
        uint32_t rf, gf, rs, gs;
        int bad = test_fp_pair(a, b, c, d, &rf, &gf, &rs, &gs);
        rand_pairs++;
        if (bad) {
            rand_mismatch++;
            if (printed < 16) {
                debugf("CPU_DIAG,RAND_MISMATCH,idx=%u,a=%08lx,b=%08lx,c=%08lx,d=%08lx,"
                       "rf=%08lx,gf=%08lx,rs=%08lx,gs=%08lx\n",
                       iter, (unsigned long)a, (unsigned long)b,
                       (unsigned long)c, (unsigned long)d,
                       (unsigned long)rf, (unsigned long)gf,
                       (unsigned long)rs, (unsigned long)gs);
                printed++;
            }
        }
    }

    unsigned int_tests = 0, int_mismatch = 0;
    static const uint32_t int_vals[] = {
        0x00000000u, 0x00000001u, 0x00000002u, 0x00000003u,
        0x0000ffffu, 0x00010000u, 0x12345678u, 0x7fffffffu,
    };
    const unsigned nints = sizeof(int_vals) / sizeof(int_vals[0]);
    for (unsigned ai = 0; ai < nspecial; ai++) {
        for (unsigned bi = 0; bi < nvalues; bi++) {
            uint32_t a = special[ai], b = values[bi];
            for (unsigned xi = 0; xi < nints; xi++) {
                for (unsigned yi = 0; yi < nints; yi++) {
                    uint32_t x = int_vals[xi], y = int_vals[yi];
                    uint32_t ref, got;
                    int_tests++;
                    if (test_fp_then_mult(a, b, x, y, &ref, &got)) {
                        int_mismatch++;
                        if (printed < 24) {
                            debugf("CPU_DIAG,MULT_MISMATCH,a=%08lx,b=%08lx,x=%08lx,y=%08lx,ref=%08lx,got=%08lx\n",
                                   (unsigned long)a, (unsigned long)b,
                                   (unsigned long)x, (unsigned long)y,
                                   (unsigned long)ref, (unsigned long)got);
                            printed++;
                        }
                    }
                    if (test_fp_then_multu(a, b, x, y, &ref, &got)) {
                        int_mismatch++;
                        if (printed < 24) {
                            debugf("CPU_DIAG,MULTU_MISMATCH,a=%08lx,b=%08lx,x=%08lx,y=%08lx,ref=%08lx,got=%08lx\n",
                                   (unsigned long)a, (unsigned long)b,
                                   (unsigned long)x, (unsigned long)y,
                                   (unsigned long)ref, (unsigned long)got);
                            printed++;
                        }
                    }
                }
            }
        }
    }

    debugf("CPU_DIAG,RESULT,prid=0x%08lx,rev=0x%02lx,fcr0=0x%08lx,"
           "fp_pairs=%u,fp_mismatch=%u,first_mismatch=%u,"
           "rand_pairs=%u,rand_mismatch=%u,int_tests=%u,int_mismatch=%u\n",
           (unsigned long)prid, (unsigned long)(prid & 0xffu),
           (unsigned long)fcr0, fp_pairs, fp_mismatch, first_mismatch,
           rand_pairs, rand_mismatch, int_tests, int_mismatch);
    debugf("SAVE_DMA_COMPLETE,DIAG,DONE\n");
    for (;;) wait_ms(1000);
}
