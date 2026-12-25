#include <libdragon.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t start, end;
    uint64_t fp;
    uint32_t integer;
} sample;

_Static_assert(offsetof(sample, fp) == 8 && offsetof(sample, integer) == 16,
               "CPU probe assembly stores use these offsets");

typedef void (*kernel)(sample *, unsigned, const uint64_t *);
typedef struct {
    const char *name;
    kernel run[2];
    const uint64_t *operands;
    uint64_t fp;
    bool integer;
} test_case;

#define DECLARE(name) \
    extern void name##_32(sample *, unsigned, const uint64_t *); \
    extern void name##_64(sample *, unsigned, const uint64_t *);
#define DECLARE_VARIANTS(op, fmt) \
    DECLARE(fpu_##op##_##fmt##_ind) \
    DECLARE(fpu_##op##_##fmt##_dep) \
    DECLARE(fpu_##op##_##fmt##_ind_int) \
    DECLARE(fpu_##op##_##fmt##_dep_int) \
    DECLARE(fpu_##op##_##fmt##_waw)

DECLARE(fpu_integer)
DECLARE_VARIANTS(add, s)
DECLARE_VARIANTS(mul, s)
DECLARE_VARIANTS(div, s)
DECLARE_VARIANTS(add, d)
DECLARE_VARIANTS(mul, d)
DECLARE_VARIANTS(div, d)
DECLARE(fpu_mul_s_pow2)
DECLARE(fpu_mul_d_pow2)

/* Start at 1.5; alternate +1.25 and -1.25, or 1.25 and rounded 0.8.
 * The chain stays normal and close to 1.5. No generic MUL operand is
 * a power of two. Separate controls use 2.0 for the second multiply. */
static const uint64_t add_s[] = {0x3fc00000, 0x3fa00000, 0xbfa00000};
static const uint64_t mul_s[] = {0x3fc00000, 0x3fa00000, 0x3f4ccccd};
static const uint64_t add_d[] = {0x3ff8000000000000, 0x3ff4000000000000, 0xbff4000000000000};
static const uint64_t mul_d[] = {0x3ff8000000000000, 0x3ff4000000000000, 0x3fe999999999999a};
static const uint64_t pow2_s[] = {0x3fc00000, 0x40000000, 0x40000000};
static const uint64_t pow2_d[] = {0x3ff8000000000000, 0x4000000000000000, 0x4000000000000000};

/* Expected IEEE-754 round-to-nearest bits at both tested trip counts. */
#define CASE(label, name, operand, expected, integer_count) \
    {label, {name##_32, name##_64}, operand, expected, integer_count}
#define VARIANTS(op, fmt, operands, ind, dep) \
    CASE(#op "." #fmt ".ind", fpu_##op##_##fmt##_ind, operands, ind, false), \
    CASE(#op "." #fmt ".dep", fpu_##op##_##fmt##_dep, operands, dep, false), \
    CASE(#op "." #fmt ".ind_int", fpu_##op##_##fmt##_ind_int, operands, ind, true), \
    CASE(#op "." #fmt ".dep_int", fpu_##op##_##fmt##_dep_int, operands, dep, true), \
    CASE(#op "." #fmt ".waw", fpu_##op##_##fmt##_waw, operands, ind, false)

static const test_case cases[] = {
    CASE("integer", fpu_integer, NULL, 0, true),
    VARIANTS(add, s, add_s, 0x3e800000, 0x3fc00000),
    VARIANTS(mul, s, mul_s, 0x3f99999a, 0x3fc00000),
    VARIANTS(div, s, mul_s, 0x3ff00000, 0x3fc00000),
    VARIANTS(add, d, add_d, 0x3fd0000000000000, 0x3ff8000000000000),
    VARIANTS(mul, d, mul_d, 0x3ff3333333333334, 0x3ff8000000000000),
    VARIANTS(div, d, mul_d, 0x3ffe000000000000, 0x3ff7fffffffffffe),
    CASE("mul.s.pow2", fpu_mul_s_pow2, pow2_s, 0x40400000, false),
    CASE("mul.d.pow2", fpu_mul_d_pow2, pow2_d, 0x4008000000000000, false),
};

enum { LOOPS = 128, REPEATS = 5 };

void planner_fpu_measure(void) {
    unsigned prid, fcr0, fcsr;
    asm volatile("mfc0 %0,$15" : "=r"(prid));
    asm volatile("cfc1 %0,$0" : "=r"(fcr0));
    asm volatile("cfc1 %0,$31" : "=r"(fcsr));
    const unsigned n = sizeof cases / sizeof cases[0];
    unsigned errors = 0;
    debugf("PM,fpu_config,1,%u,%u,%u,%08x,%08x,%08x\n", n, REPEATS, LOOPS, prid, fcr0, fcsr);
    for (unsigned rep = 0; rep < REPEATS; ++rep) {
        for (unsigned i = 0; i < n; ++i) {
            const test_case *test = &cases[(i * 7 + rep) % n];
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned arm = (rep + j) % 2;
                const unsigned width = 32 * (arm + 1);
                sample s;
                disable_interrupts();
                test->run[arm](&s, LOOPS, test->operands);
                test->run[arm](&s, LOOPS, test->operands);
                enable_interrupts();
                const unsigned expected_int = test->integer ? width * LOOPS : 0;
                const bool bad = s.fp != test->fp || s.integer != expected_int;
                errors += bad;
                debugf("PM,fpu_sample,%s,%u,%u,%u,%u,%08lx%08lx,%u,%u\n",
                       test->name, rep, width, (unsigned)s.start, (unsigned)s.end,
                       (unsigned long)(s.fp >> 32), (unsigned long)(s.fp & UINT32_MAX),
                       (unsigned)s.integer, (unsigned)bad);
            }
        }
    }
    debugf("PM,fpu_end,%u,%u\n", n * REPEATS * 2, errors);
}
