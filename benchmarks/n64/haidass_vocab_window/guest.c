#include <float.h>
#include <libdragon.h>
#include <rsp.h>
#include <rspq.h>
#include "window.h"
#include "sdk/crash_recovery.h"
#include "sdk/common/t64_status.h"
#include "sdk/sc64aux.h"
#include "profile.inc"

static bool owned, saved_pi_irq;
static pipe_profile profile;
#include "recovery.inc"
#include "guard.inc"
#include "w8.inc"

typedef struct {
    unsigned begin, len0, len1, join0, busy_lo, idle, first, last;
} pi_span;
typedef struct { unsigned begin, queued, flush, done, end; } w_span;
typedef struct { unsigned begin, end; } f_span;
typedef struct {
    pi_span pi[3];
    w_span w[2];
    f_span f[2];
    pipe_profile state;
    unsigned end, window, restored, ok, winner;
    unsigned raw_bad, score_bad, band_bad, act_bad, guard_bad;
    float best;
} receipt;
static receipt cases[CASES];

static inline void *cached(unsigned addr)
{
    return (void *)(uintptr_t)(0x80000000u | addr);
}

static void reserve(void)
{
    unsigned vi = *(volatile uint32_t *)0xa4400004u;
    if (get_memory_size() != 8388608 || !vi || vi > BASE - GUARD - 320u * 512u * 4u)
        failure("memory");
    unsigned size = 0x6f0000;
    void *lease = malloc_uncached_aligned(GUARD, size);
    if (!lease || PhysicalAddr(lease) > BASE - GUARD ||
        PhysicalAddr(lease) + size < SCORE + SCORE_BYTES + GUARD)
        failure("lease");
}

static void issue(pi_span *s, cut q)
{
    s->begin = count_read();
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    *PI_DRAM_ADDR = BASE + q.offset;
    *PI_CART_ADDR = 0x10000000u + CART0 + q.offset;
    MEMORY_BARRIER();
    s->len0 = count_read();
    *PI_WR_LEN = q.bytes - 1;
    MEMORY_BARRIER();
    s->len1 = count_read();
}

/* No PI observations while W or F are running. The last busy observation
 * bounds completion only if busy_lo is nonzero. first/last are join status. */
static void drain(pi_span *s)
{
    s->join0 = count_read();
    unsigned lo = s->join0;
    s->first = *PI_STATUS;
    for (unsigned value = s->first;; value = *PI_STATUS) {
        unsigned hi = count_read();
        if ((value & 4u) || hi - s->begin > TICKS_FROM_MS(250))
            failure("pi_join");
        if (!(value & 3u)) {
            s->idle = hi;
            s->last = value;
            return;
        }
        s->busy_lo = lo;
        lo = hi;
    }
}

static void prepare(void)
{
    data_cache_hit_writeback_invalidate(cached(BASE), 3 * BAND);
    data_cache_hit_writeback_invalidate(cached(RAW), 2 * RAW_BYTES);
    data_cache_hit_writeback_invalidate(cached(SCORE), SCORE_BYTES);
    seed(BASE - GUARD, NULL, GUARD + 3 * BAND + GUARD);
    seed(RAW - GUARD, NULL, GUARD + 2 * RAW_BYTES + GUARD);
    seed(ACT - GUARD, NULL, GUARD);
    seed(ACT + ACT_BYTES, NULL, GUARD);
    seed(SCORE - GUARD, NULL, GUARD + SCORE_BYTES + GUARD);
    int16_t *act = cached(ACT);
    for (unsigned c = 0; c < COLS; c++)
        act[c] = activation(c);
    /* Ordinary boot profile, off-clock. This copy is the resident b39 band0. */
    pi_span preload = {0};
    issue(&preload, (cut){0, BAND});
    drain(&preload);
    *PI_STATUS = 2;
    MEMORY_BARRIER();
}

/* The W8 overlay walks 32-column groups. A guard is between legs' arena and
 * neighbors, and between the input classes, with no padding in the PI ring. */
static __attribute__((noinline, noclone)) void w8_band(w_span *s, unsigned band)
{
    s->begin = count_read();
    if (!band)
        data_cache_hit_writeback(cached(ACT), ACT_BYTES);
    const uint8_t *base = cached(BASE + band * BAND);
    const int16_t *act = cached(ACT);
    int32_t *out = cached(RAW + band * RAW_BYTES);
    for (unsigned g = 0; g < GROUPS; g++)
        gemv_w8_submit(base + g * ROWS * GROUP, act + g * GROUP, out + g * ROWS, ROWS);
    rspq_syncpoint_t fence = rspq_syncpoint_new();
    s->queued = count_read();
    rspq_flush();
    s->flush = count_read();
    while (!rspq_syncpoint_check(fence))
        if (count_read() - s->begin > TICKS_FROM_MS(250))
            failure("w8_timeout");
    s->done = count_read();
    data_cache_hit_invalidate(out, RAW_BYTES);
    s->end = count_read();
}

static __attribute__((noinline, noclone)) void finish(receipt *v, unsigned band)
{
    f_span *s = v->f + band;
    s->begin = count_read();
    scaled_rows(cached(RAW + band * RAW_BYTES), cached(BASE + band * BAND + CODES),
                cached(SCORE + band * ROWS * 4), band, &v->winner, &v->best);
    s->end = count_read();
}

static void inspect(receipt *v)
{
    data_cache_hit_writeback(cached(SCORE), SCORE_BYTES);
    v->guard_bad = diff(BASE - GUARD, NULL, GUARD) + diff(END, NULL, GUARD)
        + diff(RAW - GUARD, NULL, GUARD) + diff(RAW + 2 * RAW_BYTES, NULL, GUARD)
        + diff(ACT - GUARD, NULL, GUARD) + diff(ACT + ACT_BYTES, NULL, GUARD)
        + diff(SCORE - GUARD, NULL, GUARD) + diff(SCORE + SCORE_BYTES, NULL, GUARD);
    for (unsigned i = 0; i < 3 * BAND; i++)
        v->band_bad += unc(BASE)[i] != expected_byte(i);
    const volatile int16_t *act = (const volatile int16_t *)unc(ACT);
    for (unsigned i = 0; i < COLS; i++)
        v->act_bad += act[i] != activation(i);
    float best = -FLT_MAX;
    unsigned winner = 0;
    for (unsigned b = 0; b < 2; b++) {
        const volatile int32_t *raw = (const volatile int32_t *)unc(RAW + b * RAW_BYTES);
        const float *score = cached(SCORE + b * ROWS * 4);
        for (unsigned r = 0; r < ROWS; r++) {
            int32_t dot = 0;
            for (unsigned g = 0; g < GROUPS; g++) {
                int32_t d = ref_group(b, r, g);
                v->raw_bad += raw[g * ROWS + r] != 256 * d;
                dot += d;
            }
            float weight = fp32(scale_bits(b, r));
            float want = (float)dot * (weight * ACT_SCALE);
            v->score_bad += memcmp(score + r, &want, sizeof(want)) != 0;
            if (want > best) {
                best = want;
                winner = b * ROWS + r;
            }
        }
    }
    v->ok = v->restored && !(v->guard_bad | v->band_bad | v->act_bad | v->raw_bad |
                             v->score_bad) && winner == v->winner;
}

static void measure(unsigned i)
{
    receipt *v = cases + i;
    if (owned || !profile_pi_idle() || t64_pi_read() != profile_boot)
        failure("pi_idle");
    profile = (pipe_profile){0};
    saved_pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    owned = true;
    prepare();
    unsigned start = count_read();
    if (!pipe_profile_enter(&profile))
        failure("profile_enter");
    unsigned arm = arm_index(arms[i]);
    v->best = -FLT_MAX;
    for (unsigned p = 0; p < 3; p++) {
        unsigned tasks = work[arm][p];
        issue(v->pi + p, cuts[arm == 2][p]);
        if (tasks & W0)
            w8_band(v->w, 0);
        if (tasks & F0)
            finish(v, 0);
        if (tasks & W1)
            w8_band(v->w + 1, 1);
        if (tasks & F1)
            finish(v, 1);
        drain(v->pi + p);
    }
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    v->end = count_read();
    v->restored = restore_profile();
    v->window = count_read() - start;
    v->state = profile;
    if (!v->restored || v->window > TICKS_FROM_MS(250))
        failure("profile_return");
    inspect(v);
}

static void report(unsigned i)
{
    const receipt *v = cases + i;
    const pipe_profile *p = &v->state;
    debugf("HVW,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
        i, pipe_profile_mode(), (unsigned)profile_boot, (unsigned)p->data, (unsigned)p->restored,
        (unsigned)p->fast_on, (unsigned)p->fast_end, (unsigned)p->fast_off, v->window, v->restored);
    debugf("HVW,CASE,id=%u,arm=%c,warmup=%u,wall0=%u,wall1=%u,wall=%u\n",
        i, arms[i], i < 3, v->pi[0].begin, v->end, v->end - v->pi[0].begin);
    for (unsigned j = 0; j < 3; j++) {
        const pi_span *s = v->pi + j;
        debugf("HVW,PI,id=%u,piece=%u,begin=%u,len0=%u,len1=%u,join0=%u,busy_lo=%u,idle=%u,first=0x%08x,last=0x%08x\n",
            i, j, s->begin, s->len0, s->len1, s->join0, s->busy_lo, s->idle, s->first, s->last);
    }
    for (unsigned b = 0; b < 2; b++) {
        const w_span *w = v->w + b;
        const f_span *f = v->f + b;
        debugf("HVW,W,id=%u,band=%u,begin=%u,queued=%u,flush=%u,done=%u,end=%u\n",
            i, b, w->begin, w->queued, w->flush, w->done, w->end);
        debugf("HVW,F,id=%u,band=%u,begin=%u,end=%u\n", i, b, f->begin, f->end);
    }
    debugf("HVW,CHECK,id=%u,dots=4096,scores=256,raw_bad=%u,score_bad=%u,band_bad=%u,act_bad=%u,guard_bad=%u,winner=%u,ok=%u\n",
        i, v->raw_bad, v->score_bad, v->band_bad, v->act_bad, v->guard_bad, v->winner, v->ok);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_vocab_window", "hvw28r1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Haidass vocabulary"});
    rspq_init();
    gemv_w8_init();
    if (!pipe_profile_init())
        failure("profile_init");
    debugf("HVW,BOOT,build=hvw28r1,memory=%u,schema=1,cases=12\n", (unsigned)get_memory_size());
    reserve();
    debugf("HVW,PLAN,arms=%s,rows=128,k=512,band=66048,preload=%u,cart_delta=%u\n",
        arms, BASE, CART_DELTA);
    for (unsigned j = 0; j < 2; j++)
        for (unsigned k = 0; k < 3; k++) {
            cut q = cuts[j][k];
            debugf("HVW,CUT,mode=%s,piece=%u,cart=%u,dest=%u,bytes=%u\n",
                j ? "group" : "old", k, CART0 + q.offset, BASE + q.offset, q.bytes);
        }
    unsigned errors = 0, restored = 1;
    for (unsigned i = 0; i < CASES; i++) {
        measure(i);
        errors += !cases[i].ok;
        restored &= cases[i].restored;
    }
    for (unsigned i = 0; i < CASES; i++)
        report(i);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HVW,END,mode=%s,cases=12,errors=%u,restored=%u\n", pipe_profile_mode(), errors, restored);
    hold();
}
