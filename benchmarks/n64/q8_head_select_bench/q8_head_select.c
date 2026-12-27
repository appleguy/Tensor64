#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __mips__
#include <libdragon.h>
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
#define REPORT debugf
#else
#define REPORT printf
#endif

enum { BAND = 128, BANDS = 250, ROWS = BAND * BANDS };
static const float cutoff = 0.05f;
static _Alignas(64) float logits[ROWS];

struct candidate {
    float value;
    int id;
};

struct leaders {
    struct candidate first, second;
    float gap;
    bool rescore;
};

/* Each band and the bands themselves are visited in increasing token ID.
 * Strict comparison therefore preserves the earlier ID on score ties. */
__attribute__((noinline))
struct candidate q8_select_top_one(const float *values)
{
    struct candidate best = {values[0], 0};
    for (int first = 0; first < ROWS; first += BAND) {
        struct candidate local = {values[first], first};
        for (int id = first + 1; id < first + BAND; ++id) {
            float value = values[id];
            if (value > local.value)
                local = (struct candidate){value, id};
        }
        if (first == 0 || local.value > best.value)
            best = local;
    }
    return best;
}

__attribute__((noinline))
struct leaders q8_select_top_two(const float *values)
{
    struct candidate best = {values[0], 0};
    struct candidate next = {values[1], 1};
    for (int first = 0; first < ROWS; first += BAND) {
        struct candidate local = {values[first], first};
        struct candidate second = {values[first + 1], first + 1};
        if (second.value > local.value) {
            struct candidate swap = local;
            local = second;
            second = swap;
        }
        for (int id = first + 2; id < first + BAND; ++id) {
            float value = values[id];
            if (value > local.value) {
                second = local;
                local = (struct candidate){value, id};
            } else if (value > second.value) {
                second = (struct candidate){value, id};
            }
        }
        if (first == 0) {
            best = local;
            next = second;
        } else if (local.value > best.value) {
            next = best;
            best = local;
            if (second.value > next.value)
                next = second;
        } else if (local.value > next.value) {
            next = local;
        }
    }
    float gap = best.value - next.value;
    return (struct leaders){best, next, gap, gap <= cutoff};
}

static uint32_t value_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static bool same_candidate(struct candidate a, struct candidate b)
{
    return a.id == b.id && value_bits(a.value) == value_bits(b.value);
}

static bool same_leaders(struct leaders a, struct leaders b)
{
    return same_candidate(a.first, b.first) && same_candidate(a.second, b.second) &&
           value_bits(a.gap) == value_bits(b.gap) && a.rescore == b.rescore;
}

/* Two full scalar argmax scans give an independent reference without any
 * band seeds or pair-merging logic. */
static struct candidate oracle_best(int exclude)
{
    struct candidate best = {-INFINITY, ROWS};
    for (int id = ROWS - 1; id >= 0; --id) {
        float value = logits[id];
        if (id != exclude && value >= best.value)
            best = (struct candidate){value, id};
    }
    return best;
}

static struct leaders oracle(void)
{
    struct candidate first = oracle_best(-1);
    struct candidate second = oracle_best(first.id);
    float gap = (float)((double)first.value - (double)second.value);
    return (struct leaders){first, second, gap, gap <= cutoff};
}

static unsigned check(const char *name, struct leaders expected, int first, int second, bool gate)
{
    struct candidate one = q8_select_top_one(logits);
    struct leaders two = q8_select_top_two(logits);
    unsigned errors = !same_candidate(one, expected.first) || !same_leaders(two, expected) ||
                      two.first.id != first || two.second.id != second || two.rescore != gate;
    REPORT("Q8_SELECT,CHECK,fixture=%s,first=%d,second=%d,gap_bits=%08lx,rescore=%u,errors=%u\n",
           name, two.first.id, two.second.id, (unsigned long)value_bits(two.gap),
           (unsigned)two.rescore, errors);
    return errors;
}

static void fill_constant(float value)
{
    for (int id = 0; id < ROWS; ++id)
        logits[id] = value;
}

static unsigned check_edges(void)
{
    fill_constant(-2.0f);
    unsigned errors = check("all_ties", oracle(), 0, 1, true);
    logits[127] = logits[128] = logits[31872] = -1.0f;
    errors += check("cross_band_ties", oracle(), 127, 128, true);
    logits[ROWS - 1] = 0.0f;
    errors += check("demote_earlier", oracle(), ROWS - 1, 127, false);
    fill_constant(-2.0f);
    logits[0] = -0.0f;
    logits[1] = +0.0f;
    logits[128] = +0.0f;
    errors += check("signed_zero_ties", oracle(), 0, 1, true);
    logits[0] = nextafterf(cutoff, 0.0f);
    errors += check("below_cutoff", oracle(), 0, 1, true);
    logits[0] = nextafterf(cutoff, 1.0f);
    errors += check("above_cutoff", oracle(), 0, 1, false);
    return errors;
}

#ifdef __mips__
static uint32_t select_count(void)
{
    uint32_t count;
    __asm__ volatile("mfc0 %0, $9" : "=r"(count) : : "memory");
    return count;
}

static __attribute__((noinline)) unsigned time_fixture(const char *name, struct leaders expected)
{
    static const bool top_two[] = {false, true, true, false, true, false, false, true};
    uint32_t counts[sizeof(top_two) / sizeof(top_two[0])];
    unsigned errors = 0;
    for (unsigned pass = 0; pass < sizeof(top_two) / sizeof(top_two[0]); ++pass) {
        if (top_two[pass]) {
            uint32_t start = select_count();
            struct leaders result = q8_select_top_two(logits);
            counts[pass] = select_count() - start;
            errors += !same_leaders(result, expected);
        } else {
            uint32_t start = select_count();
            struct candidate result = q8_select_top_one(logits);
            counts[pass] = select_count() - start;
            errors += !same_candidate(result, expected.first);
        }
    }
    for (unsigned pass = 0; pass < sizeof(top_two) / sizeof(top_two[0]); ++pass)
        REPORT("Q8_SELECT,COUNT,fixture=%s,arm=%s,pass=%u,total=%lu\n",
               name, top_two[pass] ? "top_two" : "top_one", pass, (unsigned long)counts[pass]);
    return errors;
}
#endif

static unsigned run_fixtures(void)
{
    unsigned errors = check_edges();
    uint32_t state = 0x50524131u;
    for (int id = 0; id < ROWS; ++id) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        logits[id] = -1.0f - (state >> 16) * 0x1p-16f;
    }
    logits[128] = 0.0f;
    logits[31901] = cutoff;
    struct leaders expected = oracle();
    errors += check("scrambled", expected, 31901, 128, true);
#ifdef __mips__
    errors += time_fixture("scrambled", expected);
#endif
    for (int id = 0; id < ROWS; ++id)
        logits[id] = id * 0x1p-10f;
    expected = oracle();
    errors += check("ascending", expected, ROWS - 1, ROWS - 2, true);
#ifdef __mips__
    errors += time_fixture("ascending", expected);
#endif
    return errors;
}

int main(void)
{
#ifdef __mips__
    t64_crash_recovery_install();
    t64_status_init("q8_head_select", T64_BUILD_SHA);
    debug_init_emulog();
#endif
    unsigned errors = run_fixtures();
#ifdef __mips__
    t64_status_update(&(t64_status_data){
        .phase = "Done", .verification = errors ? "FAIL" : "PASS",
    });
#endif
    REPORT("Q8_SELECT,END,bands=%d,rows_per_band=%d,errors=%u\n", BANDS, BAND, errors);
#ifdef __mips__
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
#else
    return errors != 0;
#endif
}
