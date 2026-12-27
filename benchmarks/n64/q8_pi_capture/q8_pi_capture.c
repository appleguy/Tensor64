#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

enum {
    ROM_WEIGHTS = 0x60000, WEIGHTS_BYTES = 96 * 1024,
    ROM_SCALES = ROM_WEIGHTS + WEIGHTS_BYTES, SCALES_BYTES = 6 * 1024,
    BAND_BYTES = WEIGHTS_BYTES + SCALES_BYTES,
    TRACE_FIRST = 0x0800, TRACE_LIMIT = 0x1c00,
    TRACE_HALFWORDS = TRACE_LIMIT - TRACE_FIRST,
};

static unsigned mismatches(const volatile uint8_t *data, unsigned bytes, uint32_t seed)
{
    unsigned bad = 0;
    for (unsigned i = 0; i < bytes; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        bad += data[i] != (uint8_t)seed;
    }
    return bad;
}

#if defined(Q8PI_IMAGE_C) || !defined(__mips__)
typedef struct {
    unsigned events;
    bool enabled, lost, full, valid;
} trace_status;

static trace_status decode_status(unsigned raw)
{
    unsigned next = raw & 0x1fff;
    bool in_range = next >= TRACE_FIRST && next <= TRACE_LIMIT;
    unsigned events = in_range ? (next - TRACE_FIRST) / 2 : 0;
    return (trace_status) {
        .events = events, .enabled = (raw & 0x8000) != 0,
        .lost = (raw & 0x4000) != 0, .full = (raw & 0x2000) != 0,
        .valid = in_range && !(next & 1) && events != 0,
    };
}

static bool trace_ok(trace_status s)
{
    return s.enabled && s.valid && !s.lost && !s.full && s.events < TRACE_HALFWORDS / 2;
}
#endif

#if defined(Q8PI_PHASE_CONTROL) || !defined(__mips__)
typedef struct {
    const char *name;
    bool active, on;
    uint16_t target;
} phase_case;

#ifndef Q8PI_PHASE_DITHER
static const phase_case phase_cases[] = {
#ifdef Q8PI_MIXED_PHASE
    {"a2b0", true, false, 0}, {"b2a0", false, false, 0},
    {"b2a1", false, true, 0}, {"a2b1", true, true, 0},
    {"a2b2", true, true, 0},  {"b2a2", false, true, 0},
    {"b2a3", false, false, 0}, {"a2b3", true, false, 0},
#else
    {"active0", true, false, 0}, {"blank0", false, false, 0},
    {"blank1", false, true, 0},  {"active1", true, true, 0},
    {"active2", true, true, 0},  {"blank2", false, true, 0},
    {"blank3", false, false, 0}, {"active3", true, false, 0},
#endif
};
#endif

#if defined(Q8PI_PHASE_DITHER) || !defined(__mips__)
enum { LOW_TARGET = 128, HIGH_TARGET = 132 };
static const phase_case dither_cases[] = {
    {"low0",  false, false, LOW_TARGET},  {"high0", false, false, HIGH_TARGET},
    {"high1", false, true,  HIGH_TARGET}, {"low1",  false, true,  LOW_TARGET},
    {"low2",  false, true,  LOW_TARGET},  {"high2", false, true,  HIGH_TARGET},
    {"high3", false, false, HIGH_TARGET}, {"low3",  false, false, LOW_TARGET},
};
#ifdef Q8PI_PHASE_DITHER
#define phase_cases dither_cases
#endif
#endif

typedef struct {
    unsigned start, end, active_target, blank_target;
    bool valid;
} vi_window;

static vi_window decode_window(uint32_t v_video, unsigned v_sync)
{
    vi_window window = { .start = (v_video >> 16) & 0x3ff, .end = v_video & 0x3ff };
    /* VI_CURRENT bit 0 selects the field. Poll at the available even position. */
    if (window.start >= 112 && window.end <= v_sync) {
        window.active_target = (window.start + 33u) & ~1u;
        window.blank_target = (window.start - 112u) & ~1u;
        window.valid = window.active_target < window.end;
    }
    return window;
}

#if !defined(Q8PI_MIXED_PHASE) || !defined(__mips__)
static bool in_phase(const vi_window *window, bool active, unsigned in, unsigned out)
{
    in &= 0x3fe;
    out &= 0x3fe;
    return in <= out && (active ? in >= window->start && out < window->end : out < window->start);
}
#endif

#if defined(Q8PI_MIXED_PHASE) || !defined(__mips__)
enum { MIXED_V_SYNC = 525 };
typedef struct {
    unsigned in, mid, out;
} mixed_sample;

static vi_window mixed_window(uint32_t video, unsigned sync)
{
    vi_window window = decode_window(video, sync);
    window.valid &= sync == MIXED_V_SYNC && window.start == 146 && window.end == 402;
    window.active_target = 370;
    window.blank_target = 112;
    return window;
}

static bool valid_mixed_sample(unsigned target, unsigned sync, mixed_sample phase)
{
    unsigned in = phase.in & 0x3fe, mid = phase.mid & 0x3fe, out = phase.out & 0x3fe;
    /* A valid receipt may disagree with the predicted phase boundary crossing. */
    return in == target && in <= mid && mid <= out && out < sync;
}

#if defined(Q8PI_PHASE_ANCHOR) || !defined(__mips__)
static vi_window anchor_window(uint32_t video, unsigned sync, unsigned lead)
{
    vi_window window = mixed_window(video, sync);
    window.active_target = 402 - lead;
    window.blank_target = 146 - lead;
    return window;
}

static bool enters_line(unsigned prev, unsigned raw, unsigned target)
{
    /* Reject an already-active target, a skipped line or a field wrap. */
    return (raw & 0x3fe) == target && (prev & 0x3fe) == target - 2 &&
           (prev & 1) == (raw & 1);
}
#endif
#endif
#endif

#ifndef __mips__
#include <assert.h>

int main(int argc, char **argv)
{
    static uint8_t payload[BAND_BYTES];
    assert(argc == 2);
    FILE *input = fopen(argv[1], "rb");
    assert(input != NULL);
    assert(fread(payload, 1, sizeof(payload), input) == sizeof(payload));
    assert(fgetc(input) == EOF && !ferror(input));
    assert(fclose(input) == 0);
    assert(mismatches(payload, WEIGHTS_BYTES, 0x9e3779b9u) == 0);
    assert(mismatches(payload + WEIGHTS_BYTES, SCALES_BYTES, 0x50524131u) == 0);
    payload[WEIGHTS_BYTES - 1] ^= 1;
    payload[WEIGHTS_BYTES] ^= 1;
    assert(mismatches(payload, WEIGHTS_BYTES, 0x9e3779b9u) == 1);
    assert(mismatches(payload + WEIGHTS_BYTES, SCALES_BYTES, 0x50524131u) == 1);
    assert(trace_ok(decode_status(0x8802)));
    assert(decode_status(0x8803).events == 1);
    assert(!trace_ok(decode_status(0x8803)));
    assert(!trace_ok(decode_status(0x8800)));
    assert(!trace_ok(decode_status(0x87ff)));
    assert(!trace_ok(decode_status(0x9c02)));
    assert(!trace_ok(decode_status(0x0802)));
    assert(!trace_ok(decode_status(0xc802)));
    assert(!trace_ok(decode_status(0xa802)));
    assert(!trace_ok(decode_status(0x9c00)));
    assert(decode_status(0xbc00).events == 2560);
    puts("Q8PI,HOST,bytes=104448,corrupt_bytes_detected=2,trace_status=ok");
    vi_window window = decode_window((210u << 16) | 338u, 525);
    assert(window.valid && window.active_target == 242 && window.blank_target == 98);
    assert(in_phase(&window, true, 243, 337));
    assert(in_phase(&window, false, 99, 209));
    assert(!in_phase(&window, true, 242, 338));
    assert(!in_phase(&window, false, 98, 210));
    assert(!in_phase(&window, false, 98, 2));
    assert(!decode_window((37u << 16) | 511u, 525).valid);
    assert(!decode_window((210u << 16) | 242u, 525).valid);
    assert(!decode_window((210u << 16) | 526u, 525).valid);
    unsigned count[2][2] = {{0}};
    for (unsigned i = 0; i < sizeof(phase_cases) / sizeof(phase_cases[0]); ++i)
        ++count[phase_cases[i].active][phase_cases[i].on];
    assert(count[0][0] == 2 && count[0][1] == 2 && count[1][0] == 2 && count[1][1] == 2);
    puts("Q8PI,HOST,phase_pairs=8,phase_boundaries=ok");
    window = mixed_window(0x00920192, 525);
    assert(window.valid && window.active_target == 370 && window.blank_target == 112);
    assert(!mixed_window(0x00920192, 625).valid);
    assert(!mixed_window(0x00920194, 525).valid);
    assert(valid_mixed_sample(370, 525, (mixed_sample){370, 432, 436}));
    assert(valid_mixed_sample(112, 525, (mixed_sample){113, 174, 179}));
    assert(valid_mixed_sample(112, 525, (mixed_sample){112, 140, 144}));
    assert(!valid_mixed_sample(370, 525, (mixed_sample){372, 432, 436}));
    assert(!valid_mixed_sample(370, 525, (mixed_sample){370, 432, 2}));
    assert(!valid_mixed_sample(370, 525, (mixed_sample){370, 522, 526}));
    puts("Q8PI,HOST,mixed_targets=2,mixed_boundaries=ok");
    window = anchor_window(0x00920192, 525, 12);
    assert(window.valid && window.active_target == 390 && window.blank_target == 134);
    assert(enters_line(388, 390, 390) && enters_line(133, 135, 134));
    window = anchor_window(0x00920192, 525, 16);
    assert(window.valid && window.active_target + 16 == window.end);
    assert(window.blank_target + 16 == window.start);
    assert(!anchor_window(0x00920194, 525, 16).valid);
    assert(enters_line(384, 386, 386) && enters_line(129, 131, 130));
    assert(!enters_line(386, 386, 386) && !enters_line(383, 387, 386));
    assert(!enters_line(385, 386, 386) && !enters_line(524, 130, 130));
    puts("Q8PI,HOST,anchor_targets=2,transition_checks=ok");
    assert(window.start - LOW_TARGET == 18 && window.start - HIGH_TARGET == 14);
    unsigned dither_count[2][2] = {{0}};
    for (unsigned i = 0; i < sizeof(dither_cases) / sizeof(dither_cases[0]); ++i) {
        const phase_case *test = &dither_cases[i];
        assert(!test->active && test->target == (i % 4 == 0 || i % 4 == 3 ? LOW_TARGET : HIGH_TARGET));
        assert(test->on == (i >= 2 && i < 6));
        assert(enters_line(test->target - 2, test->target, test->target));
        ++dither_count[test->target == HIGH_TARGET][test->on];
    }
    assert(dither_count[0][0] == 2 && dither_count[0][1] == 2 &&
           dither_count[1][0] == 2 && dither_count[1][1] == 2);
    puts("Q8PI,HOST,dither_targets=2,dither_pairs=8,dither_balance=ok");
    return 0;
}

#else

#include <libdragon.h>
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"

#define ROM_PI 0x10000000u
enum { GUARD_BYTES = 4096, PI_BUSY = 3, PI_ERROR = 4 };
static _Alignas(4096) uint8_t destination[BAND_BYTES + 2 * GUARD_BYTES];

typedef struct {
    uint32_t start, end;
    bool ok;
} span;

/* Keep the first consumer at least two issue slots from MFC0. */
static inline uint32_t count_read(void)
{
    uint32_t stamp;
    __asm__ volatile(
        ".set push\n\t.set noreorder\n\tmfc0 %0,$9\n\tnop\n\tnop\n\t.set pop"
        : "=r"(stamp) :: "memory");
    return stamp;
}

#define COUNT_PAIR(prefix, suffix)                                             \
    __asm__ volatile(                                                          \
        ".set push\n\t.set noreorder\n\tmove %[raw], %[seed]\n\t"               \
        "mfc0 %[raw],$9\n\t" prefix "move %[first], %[raw]\n\t" suffix          \
        "move %[kept], %[raw]\n\t.set pop"                                      \
        : [raw] "=&r"(raw), [first] "=&r"(first), [kept] "=&r"(kept)             \
        : [seed] "r"(sentinel) : "memory")

static void count_check(bool padded)
{
    unsigned bad = 0;
    uint32_t first_bad = 0, kept_bad = 0;
    for (unsigned i = 0; i < 256; ++i) {
        uint32_t raw, first, kept;
        uint32_t sentinel = 0xa5a50000u | i;
        if (padded)
            COUNT_PAIR("nop\n\tnop\n\t", "nop\n\t");
        else
            COUNT_PAIR("", "nop\n\tnop\n\tnop\n\t");
        if (first != kept && bad++ == 0) {
            first_bad = first;
            kept_bad = kept;
        }
    }
    debugf("Q8PI,COUNT_CHECK,arm=%s,pairs=256,mismatches=%u,first_bad=%lu,kept_bad=%lu\n",
           padded ? "padded" : "immediate", bad, (unsigned long)first_bad, (unsigned long)kept_bad);
}

static bool pi_idle(void)
{
    uint32_t start = count_read();
    while (*PI_STATUS & PI_BUSY) {
        if (count_read() - start >= TICKS_FROM_MS(50))
            return false;
    }
    return true;
}

#ifdef Q8PI_PHASE_CONTROL
#define VI_REG(offset) (*(volatile uint32_t *)(0xa4400000u + (offset)))

static unsigned vi_current(void)
{
    return VI_REG(0x10) & 0x3ff;
}
#endif

#ifdef Q8PI_PHASE_ANCHOR
typedef struct {
    uint32_t lo, hi;
    unsigned prev, raw;
    bool ok;
} vi_edge;

typedef struct {
    uint32_t vi_lo, vi_hi, len_lo, len_hi;
    unsigned vi_raw;
} pi_launch;

typedef struct {
    vi_edge ref_target, ref_edge, request;
    pi_launch launch;
} anchor_sample;
#endif

#ifdef Q8PI_MIXED_PHASE
static inline span read_span_sample(volatile void *dst, uint32_t cart, unsigned bytes,
                                    unsigned *vi_before, unsigned *vi_after
#ifdef Q8PI_PHASE_ANCHOR
                                    , pi_launch *launch
#endif
                                    )
#else
static span read_span(volatile void *dst, uint32_t cart, unsigned bytes)
#endif
{
    if (!pi_idle())
        return (span){0};

#ifdef Q8PI_MIXED_PHASE
#ifdef Q8PI_PHASE_ANCHOR
    if (launch) {
        launch->vi_lo = count_read();
        launch->vi_raw = vi_current();
        launch->vi_hi = count_read();
        *vi_before = launch->vi_raw;
    } else
#endif
    if (vi_before)
        *vi_before = vi_current();
#endif
    uint32_t start = count_read();
    *PI_DRAM_ADDR = (uintptr_t)dst & 0x1fffffffu;
    *PI_CART_ADDR = cart;
    MEMORY_BARRIER();
#ifdef Q8PI_PHASE_ANCHOR
    if (launch)
        launch->len_lo = count_read();
#endif
    *PI_WR_LEN = bytes - 1;
#ifdef Q8PI_PHASE_ANCHOR
    if (launch)
        launch->len_hi = count_read();
#endif
    bool idle = pi_idle();
    uint32_t end = count_read();
    bool ok = idle && !(*PI_STATUS & PI_ERROR);
    /* Clear PI interrupt, and reset only on a failed test transfer. */
    *PI_STATUS = ok ? 2 : 3;
#ifdef Q8PI_MIXED_PHASE
    if (vi_after)
        *vi_after = vi_current();
#endif
    return (span) { .start = start, .end = end, .ok = ok };
}

#ifdef Q8PI_MIXED_PHASE
static span read_span(volatile void *dst, uint32_t cart, unsigned bytes)
{
    return read_span_sample(dst, cart, bytes, NULL, NULL
#ifdef Q8PI_PHASE_ANCHOR
                            , NULL
#endif
                            );
}
#endif

static unsigned report_band(const char *name, const volatile uint8_t *buf, const span *s)
{
    const volatile uint8_t *band = buf + GUARD_BYTES;
    unsigned bad_weights = mismatches(band, WEIGHTS_BYTES, 0x9e3779b9u);
    unsigned bad_scales = mismatches(band + WEIGHTS_BYTES, SCALES_BYTES, 0x50524131u);
    unsigned bad_guard = 0;
    for (unsigned i = 0; i < GUARD_BYTES; ++i) {
        bad_guard += buf[i] != 0xa5;
        bad_guard += band[BAND_BYTES + i] != 0xa5;
    }
    if (!s[0].ok || !s[1].ok)
        debugf("Q8PI,DMA_ERROR,%s,weights_ok=%d,scales_ok=%d\n", name, s[0].ok, s[1].ok);
    if (bad_guard)
        debugf("Q8PI,GUARD_ERROR,%s,bad=%u\n", name, bad_guard);
    static const char *const names[] = {"weights", "scales"};
    const unsigned bytes[] = {WEIGHTS_BYTES, SCALES_BYTES};
    const unsigned bad[] = {bad_weights, bad_scales};
    for (unsigned i = 0; i < 2; ++i) {
        debugf("PI,%s,dataset=%s,bytes=%u,start=%lu,end=%lu,count=%lu,bad=%u\n",
               name, names[i], bytes[i], (unsigned long)s[i].start, (unsigned long)s[i].end,
               (unsigned long)(s[i].end - s[i].start), bad[i]);
    }
    return bad_weights + bad_scales + bad_guard + !s[0].ok + !s[1].ok;
}

static void fill_guards(volatile uint8_t *buf)
{
    for (unsigned i = 0; i < sizeof(destination); ++i)
        buf[i] = 0xa5;
}

#ifdef Q8PI_IMAGE_C
enum { TRACE_CTL = 0x1fff001c, TRACE_DATA = 0x1ffe1000, FAST_CTL = 0x1fff0040 };
#define PI_REG(offset) (*(volatile uint32_t *)(0xa4600000u + (offset)))
#define CART_REG(addr) (*(volatile uint32_t *)(0xa0000000u + (addr)))

static uint32_t boot_timing[4];
static bool case_armed, trace_armed;
static _Alignas(16) uint16_t trace_words[TRACE_HALFWORDS];
static const unsigned tags[] = {0x6101, 0x6102, 0x6103, 0x6104};

#ifdef Q8PI_PHASE_CONTROL
static vi_window read_vi_window(void)
{
    uint32_t video = VI_REG(0x28);
    unsigned sync = VI_REG(0x18) & 0x3ff;
#ifdef Q8PI_PHASE_ANCHOR
#ifdef Q8PI_HOLDOUT
    vi_window window = anchor_window(video, sync, 12);
#else
    vi_window window = anchor_window(video, sync, 16);
#endif
#elif defined(Q8PI_MIXED_PHASE)
    vi_window window = mixed_window(video, sync);
#else
    vi_window window = decode_window(video, sync);
#endif
    debugf("Q8PI,VI_CONFIG,v_video=0x%08lx,v_sync=%u,start=%u,end=%u,active_target=%u,blank_target=%u\n",
           (unsigned long)video, sync, window.start, window.end, window.active_target, window.blank_target);
#ifdef Q8PI_PHASE_DITHER
    debugf("Q8PI,DITHER_CONFIG,low_target=%u,high_target=%u,edge=%u\n", LOW_TARGET, HIGH_TARGET, window.start);
#endif
    return window;
}

static bool wait_for_phase(unsigned target)
{
    uint32_t start = count_read();
    do {
        if ((vi_current() & 0x3fe) == target)
            return true;
    } while (count_read() - start < TICKS_FROM_MS(60));
    return false;
}

static unsigned target_for(const vi_window *window, const phase_case *test)
{
#ifdef Q8PI_PHASE_DITHER
    (void)window;
    return test->target;
#else
    return test->active ? window->active_target : window->blank_target;
#endif
}

#ifdef Q8PI_PHASE_ANCHOR
static vi_edge bracket_line(unsigned target)
{
    uint32_t start = count_read(), prev_lo = start;
    unsigned prev = 0x400;
    vi_edge edge;
    do {
        uint32_t lo = count_read();
        unsigned raw = vi_current();
        uint32_t hi = count_read();
        edge = (vi_edge){.lo = prev_lo, .hi = hi, .prev = prev, .raw = raw,
                         .ok = enters_line(prev, raw, target)};
        if (edge.ok)
            break;
        prev = raw;
        prev_lo = lo;
    } while (edge.hi - start < TICKS_FROM_MS(60));
    return edge;
}

static unsigned edge_for(const vi_window *window, bool active)
{
    return active ? window->end : window->start;
}

static bool sample_reference(anchor_sample *anchor, unsigned target, unsigned edge)
{
    anchor->ref_target = bracket_line(target);
    if (!anchor->ref_target.ok)
        return false;
    anchor->ref_edge = bracket_line(edge);
    return anchor->ref_edge.ok && (anchor->ref_target.raw & 1) == (anchor->ref_edge.raw & 1) &&
           anchor->ref_edge.hi - anchor->ref_target.lo < TICKS_FROM_MS(3);
}

static bool adjacent_request(const anchor_sample *anchor)
{
    uint32_t field = anchor->request.hi - anchor->ref_target.hi;
    return anchor->request.ok && field > TICKS_FROM_MS(10) && field < TICKS_FROM_MS(24);
}

static bool valid_launch(const pi_launch *launch, const span *pi, unsigned target)
{
    return (launch->vi_raw & 0x3fe) == target && pi->start - launch->vi_lo < TICKS_FROM_MS(1) &&
           launch->vi_hi - launch->vi_lo <= pi->start - launch->vi_lo &&
           launch->len_lo - pi->start <= launch->len_hi - pi->start &&
           launch->len_hi - pi->start <= pi->end - pi->start;
}

static void report_vi_edge(const char *name, const char *kind, unsigned target, vi_edge edge)
{
    debugf("Q8PI,VI_EDGE,%s,kind=%s,target=%u,prev=%u,raw=%u,lo=%lu,hi=%lu,ok=%d\n",
           name, kind, target, edge.prev, edge.raw, (unsigned long)edge.lo, (unsigned long)edge.hi, edge.ok);
}

static void report_anchor(const char *name, const anchor_sample *anchor, unsigned target, unsigned edge)
{
    report_vi_edge(name, "ref_target", target, anchor->ref_target);
    report_vi_edge(name, "ref_edge", edge, anchor->ref_edge);
    report_vi_edge(name, "request", target, anchor->request);
}
#endif

#ifdef Q8PI_MIXED_PHASE
static void report_mixed_phase(const char *record, const phase_case *test, unsigned target,
                               mixed_sample phase, bool ok)
{
    debugf("Q8PI,%s,%s,phase=%s,on=%d,target=%u,vi_in=%u,vi_mid=%u,vi_out=%u,ok=%d\n",
           record, test->name, test->active ? "a2b" : "b2a", test->on, target,
           phase.in, phase.mid, phase.out, ok);
}
#else
static void report_phase(const char *record, const phase_case *test, unsigned target,
                         unsigned in, unsigned out, bool ok)
{
    debugf("Q8PI,%s,%s,phase=%s,on=%d,target=%u,vi_in=%u,vi_out=%u,ok=%d\n",
           record, test->name, test->active ? "active" : "blank", test->on, target, in, out, ok);
}
#endif

static unsigned probe_phases(const vi_window *window)
{
    unsigned errors = 0;
    for (unsigned i = 0; i < sizeof(phase_cases) / sizeof(phase_cases[0]); ++i) {
        const phase_case *test = &phase_cases[i];
        unsigned target = target_for(window, test);
        disable_interrupts();
#ifdef Q8PI_PHASE_ANCHOR
        anchor_sample anchor = {0};
        unsigned edge = edge_for(window, test->active);
        bool reached = window->valid && sample_reference(&anchor, target, edge);
        if (reached)
            anchor.request = bracket_line(target);
        unsigned in = anchor.request.raw;
        enable_interrupts();
        bool ok = reached && adjacent_request(&anchor);
        report_mixed_phase("MIXED_PROBE", test, target, (mixed_sample){in, in, in}, ok);
        report_anchor(test->name, &anchor, target, edge);
#else
        bool reached = window->valid && wait_for_phase(target);
#ifdef Q8PI_MIXED_PHASE
        unsigned in = vi_current();
        enable_interrupts();
        mixed_sample phase = {in, in, in};
        bool ok = reached && valid_mixed_sample(target, MIXED_V_SYNC, phase);
        report_mixed_phase("MIXED_PROBE", test, target, phase, ok);
#else
        unsigned in = vi_current(), out = vi_current();
        enable_interrupts();
        bool ok = reached && in_phase(window, test->active, in, out);
        report_phase("PHASE_PROBE", test, target, in, out, ok);
#endif
#endif
        errors += !ok;
    }
    return errors;
}
#endif

static bool set_timing(const uint32_t timing[4])
{
    if (!pi_idle())
        return false;
    for (unsigned i = 0; i < 4; ++i)
        PI_REG(0x14 + i * 4) = timing[i];
    return true;
}

static bool cart_write(uint32_t addr, uint32_t value)
{
    if (!pi_idle())
        return false;
    CART_REG(addr) = value;
    return pi_idle();
}

static bool cart_read(uint32_t addr, uint32_t *value)
{
    if (!pi_idle())
        return false;
    *value = CART_REG(addr);
    return pi_idle();
}

static bool disarm(void)
{
    if (!case_armed)
        return true;
    if (!set_timing(boot_timing))
        return false;
    bool trace_off = !trace_armed || cart_write(TRACE_CTL, 0x54000000u);
    bool fast_off = cart_write(FAST_CTL, 0x53430000u);
    trace_armed = !trace_off;
    case_armed = !trace_off || !fast_off;
    return !case_armed;
}

static void recovery_disarm(void)
{
    if (!disarm()) {
        *PI_STATUS = 3;
        disarm();
    }
}

static bool cart_has_recorder(void)
{
    uint32_t fast, trace;
    return sc64aux_ready() && cart_read(FAST_CTL, &fast) && (fast >> 16) == 0x5b00 &&
           cart_read(TRACE_CTL, &trace) && (trace >> 16) == 0x0800;
}

static bool write_mark(unsigned tag, span *mark)
{
    mark->start = count_read();
    mark->ok = cart_write(TRACE_CTL, tag);
    mark->end = count_read();
    return mark->ok;
}

#ifdef Q8PI_MIXED_PHASE
static bool run_pair(volatile uint8_t *dst, span marks[4], span pi[2], uint32_t timing[2][4],
                     mixed_sample *phase
#ifdef Q8PI_PHASE_ANCHOR
                     , pi_launch *launch
#endif
                     )
#elif defined(Q8PI_PHASE_CONTROL)
static bool run_pair(volatile uint8_t *dst, span marks[4], span pi[2], uint32_t timing[2][4])
#else
static bool run_pair(volatile uint8_t *dst, span marks[4], span pi[2])
#endif
{
    static const uint32_t tuned_timing[] = {0x28, 0, 15, 0};
    static const unsigned offsets[] = {ROM_WEIGHTS, ROM_SCALES};
    static const unsigned sizes[] = {WEIGHTS_BYTES, SCALES_BYTES};
    for (unsigned i = 0; i < 2; ++i) {
        if (!write_mark(tags[2 * i], &marks[2 * i]) || !set_timing(tuned_timing))
            return false;
#ifdef Q8PI_PHASE_CONTROL
        bool timing_ok = true;
        for (unsigned j = 0; j < 4; ++j) {
            timing[i][j] = PI_REG(0x14 + j * 4);
            timing_ok &= timing[i][j] == tuned_timing[j];
        }
        if (!timing_ok)
            return false;
#endif
#ifdef Q8PI_MIXED_PHASE
        pi[i] = read_span_sample(dst, ROM_PI + offsets[i], sizes[i],
                                 i == 0 ? &phase->in : NULL, i == 0 ? &phase->mid : &phase->out
#ifdef Q8PI_PHASE_ANCHOR
                                 , i == 0 ? launch : NULL
#endif
                                 );
#else
        pi[i] = read_span(dst, ROM_PI + offsets[i], sizes[i]);
#endif
        if (!set_timing(boot_timing) || !write_mark(tags[2 * i + 1], &marks[2 * i + 1])
            || !pi[i].ok)
            return false;
        dst += sizes[i];
    }
    return true;
}

static void print_events(const volatile uint16_t *words, unsigned events)
{
    enum { EVENTS_PER_LINE = 12 };
    for (unsigned i = 0; i < events; ) {
        char line[256];
        int len = snprintf(line, sizeof(line), "TE");
        unsigned end = i + EVENTS_PER_LINE;
        for (; i < events && i < end; ++i) {
            unsigned first = words[2 * i];
            len += snprintf(line + len, sizeof(line) - len, " %u:%u:%u",
                            first >> 13, first & 0x1fff, words[2 * i + 1]);
        }
        debugf("%s\n", line);
    }
}

#ifdef Q8PI_PHASE_CONTROL
static unsigned recorder_case(const phase_case *test, const vi_window *window, volatile uint8_t *buf)
#else
static unsigned recorder_case(const char *name, bool on, volatile uint8_t *buf)
#endif
{
#ifdef Q8PI_PHASE_CONTROL
    const char *name = test->name;
    bool on = test->on;
#endif
    fill_guards(buf);
    span marks[4] = {0}, pi[2] = {0};
    uint32_t status = 0, fast;
    volatile uint16_t *words = UncachedAddr(trace_words);

    disable_interrupts();
    bool supported = cart_has_recorder();
#ifdef Q8PI_PHASE_CONTROL
    unsigned target = target_for(window, test);
#ifdef Q8PI_PHASE_ANCHOR
    anchor_sample anchor = {0};
    unsigned edge = edge_for(window, test->active);
    bool reached = window->valid && sample_reference(&anchor, target, edge) && wait_for_phase(target - 2);
#else
#ifdef Q8PI_MIXED_PHASE
    unsigned arm_phase = target - 2;
#else
    unsigned arm_phase = target;
#endif
    bool reached = window->valid && wait_for_phase(arm_phase);
#endif
    case_armed = supported && reached;
#else
    case_armed = supported;
#endif
    bool ready = case_armed && cart_write(FAST_CTL, 0x53430006u)
                 && cart_read(FAST_CTL, &fast) && (fast >> 16) == 0x5b06;
    if (ready && on) {
        trace_armed = true;
        ready = cart_write(TRACE_CTL, 0x54150000u);
    }
#ifdef Q8PI_MIXED_PHASE
    /* End the deliberate wait before the first recorder mark and PI span. */
#ifdef Q8PI_PHASE_ANCHOR
    if (ready)
        anchor.request = bracket_line(target);
    bool launch_ready = ready && adjacent_request(&anchor);
#else
    bool launch_ready = ready && wait_for_phase(target);
#endif
    mixed_sample phase = {0};
    uint32_t timing[2][4] = {{0}};
    uint32_t before = count_read();
#ifdef Q8PI_PHASE_ANCHOR
    bool pair_ok = launch_ready && run_pair(buf + GUARD_BYTES, marks, pi, timing, &phase, &anchor.launch);
    bool anchor_ok = pair_ok && valid_launch(&anchor.launch, &pi[0], target) &&
                     anchor.launch.vi_lo - anchor.request.lo < TICKS_FROM_MS(1);
#else
    bool pair_ok = launch_ready && run_pair(buf + GUARD_BYTES, marks, pi, timing, &phase);
#endif
    bool short_pair = count_read() - before < TICKS_FROM_MS(8);
    bool phase_ok = pair_ok && short_pair && valid_mixed_sample(target, MIXED_V_SYNC, phase);
#ifdef Q8PI_PHASE_ANCHOR
    phase_ok &= anchor_ok;
#endif
#elif defined(Q8PI_PHASE_CONTROL)
    uint32_t timing[2][4] = {{0}};
    uint32_t before = count_read();
    unsigned vi_in = vi_current();
    bool pair_ok = ready && run_pair(buf + GUARD_BYTES, marks, pi, timing);
    unsigned vi_out = vi_current();
    /* Reject an entire hidden revolution, even if both raw endpoints match. */
    bool short_pair = count_read() - before < TICKS_FROM_MS(8);
    bool phase_ok = reached && pair_ok && short_pair && in_phase(window, test->active, vi_in, vi_out);
#else
    bool pair_ok = ready && run_pair(buf + GUARD_BYTES, marks, pi);
#endif
    bool status_ok = false;
    if (on && trace_armed && set_timing(boot_timing)) {
        wait_ticks(TICKS_FROM_US(6));
        status_ok = cart_read(TRACE_CTL, &status);
    }
    bool off = disarm();
    if (!off)
        recovery_disarm();
    trace_status trace = decode_status(status >> 16);
    bool dump_ok = status_ok && off && trace.events != 0 &&
                   read_span(words, TRACE_DATA, (4 * trace.events + 15u) & ~15u).ok;
    enable_interrupts();

#ifdef Q8PI_PHASE_CONTROL
#ifdef Q8PI_MIXED_PHASE
    report_mixed_phase("MIXED", test, target, phase, phase_ok);
#ifdef Q8PI_PHASE_ANCHOR
    report_anchor(name, &anchor, target, edge);
    debugf("Q8PI,PI_LAUNCH,%s,vi_raw=%u,vi_lo=%lu,vi_hi=%lu,len_lo=%lu,len_hi=%lu,ok=%d\n",
           name, anchor.launch.vi_raw, (unsigned long)anchor.launch.vi_lo, (unsigned long)anchor.launch.vi_hi,
           (unsigned long)anchor.launch.len_lo, (unsigned long)anchor.launch.len_hi, anchor_ok);
#endif
    if (!phase_ok)
        debugf("Q8PI,MIXED_ERROR,%s,reason=%s\n", name,
               !window->valid ? "invalid_vi_window" : !reached || (ready && !launch_ready) ? "scanline_timeout" :
               !pair_ok ? "pair_failed" : "launch_or_field_mismatch");
#else
    report_phase("PHASE", test, target, vi_in, vi_out, phase_ok);
    if (!phase_ok)
        debugf("Q8PI,PHASE_ERROR,%s,reason=%s\n", name,
               !window->valid ? "invalid_vi_window" : !reached ? "scanline_timeout" :
               !pair_ok ? "pair_failed" : "phase_exit");
#endif
    for (unsigned i = 0; i < 2; ++i)
        debugf("Q8PI,DATA_TIMING,%s,dataset=%s,latency=%lu,pulse=%lu,page=%lu,release=%lu\n",
               name, i == 0 ? "weights" : "scales", (unsigned long)timing[i][0],
               (unsigned long)timing[i][1], (unsigned long)timing[i][2], (unsigned long)timing[i][3]);
#endif
    for (unsigned i = 0; i < 4 && marks[i].ok; ++i)
        debugf("MARK,%s,tag=0x%04x,lo=%lu,hi=%lu\n",
               name, tags[i], (unsigned long)marks[i].start, (unsigned long)marks[i].end);
    unsigned errors = report_band(name, buf, pi);
#ifdef Q8PI_PHASE_CONTROL
    errors += !phase_ok;
#endif
    if (!pair_ok || !off) {
        debugf("Q8PI,CASE_ERROR,%s,signature_ok=%d,arm_ok=%d,pi_pair_ok=%d,disarmed=%d\n",
               name, supported, ready, pair_ok, off);
        ++errors;
    }
    if (on) {
        debugf("TRC,%s,events=%u,lost=%d,full=%d,control=0x15\n",
               name, trace.events, trace.lost, trace.full);
        if (dump_ok)
            print_events(words, trace.events);
        if (!dump_ok || !trace_ok(trace)) {
            debugf("Q8PI,TRACE_ERROR,%s,status=0x%04lx,status_ok=%d,dump_ok=%d\n",
                   name, (unsigned long)(status >> 16), status_ok, dump_ok);
            ++errors;
        }
    }
    return errors;
}
#endif

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("q8_pi_capture", T64_BUILD_SHA);
    debug_init_emulog();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){ .phase = "PI capture in progress" });
    debugf("Q8PI,BEGIN,weights_offset=0x60000,scales_offset=0x78000\n");
    count_check(false);
    count_check(true);
    data_cache_hit_writeback_invalidate(destination, sizeof(destination));
    volatile uint8_t *buf = UncachedAddr(destination);
    unsigned cases = 0, errors = 0;
    const char *mode = "fallback";

#ifdef Q8PI_PHASE_CONTROL
    vi_window window = read_vi_window();
#endif
#ifdef Q8PI_IMAGE_C
    for (unsigned i = 0; i < 4; ++i)
        boot_timing[i] = PI_REG(0x14 + i * 4);
    if (cart_has_recorder()) {
        mode = "image_c";
        t64_crash_recovery_set_pre_crash_hook(recovery_disarm);
        sc64aux_set_reboot_hook(recovery_disarm);
#ifdef Q8PI_PHASE_CONTROL
        for (; cases < sizeof(phase_cases) / sizeof(phase_cases[0]); ) {
            const phase_case *test = &phase_cases[cases++];
            errors += recorder_case(test, &window, buf);
            if (errors)
                break;
        }
#else
        static const char *const names[] = {"off0", "on1", "on2", "off3"};
        for (; cases < 4; ) {
            unsigned i = cases++;
            errors += recorder_case(names[i], i == 1 || i == 2, buf);
            if (errors)
                break;
        }
#endif
    } else
#endif
    {
#ifdef Q8PI_IMAGE_C
        debugf("Q8PI,UNSUPPORTED,reason=sc64_recorder_signature\n");
#else
        debugf("Q8PI,UNSUPPORTED,reason=operator_build_required\n");
#endif
#ifdef Q8PI_PHASE_CONTROL
        errors += probe_phases(&window);
#endif
        for (; cases < 4; ) {
            char name[16];
            snprintf(name, sizeof(name), "fallback%u", cases++);
            fill_guards(buf);
            disable_interrupts();
#ifdef Q8PI_PHASE_ANCHOR
            pi_launch launch = {0};
            unsigned vi_before;
            span pi[2] = {read_span_sample(buf + GUARD_BYTES, ROM_PI + ROM_WEIGHTS, WEIGHTS_BYTES,
                                           &vi_before, NULL, &launch)};
            bool launch_ok = pi[0].ok && valid_launch(&launch, &pi[0], vi_before & 0x3fe);
#else
            span pi[2] = {read_span(buf + GUARD_BYTES, ROM_PI + ROM_WEIGHTS, WEIGHTS_BYTES)};
#endif
            if (pi[0].ok)
                pi[1] = read_span(buf + GUARD_BYTES + WEIGHTS_BYTES, ROM_PI + ROM_SCALES, SCALES_BYTES);
            enable_interrupts();
            errors += report_band(name, buf, pi);
#ifdef Q8PI_PHASE_ANCHOR
            errors += !launch_ok;
#endif
            if (errors)
                break;
        }
    }
    t64_status_update(&(t64_status_data){
        .phase = errors ? "PI capture failed" : "PI capture complete",
    });
    debugf("Q8PI,END,mode=%s,cases=%u,errors=%u\n", mode, cases, errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
#endif
