#include <float.h>
#include <libdragon.h>
#include <rsp.h>
#include <rspq.h>
#include "schedule.h"
#include "support.inc"

typedef struct {
    unsigned begin, len0, len1, busy_lo, idle, first, last;
} pi_span;
typedef struct {
    unsigned ready0, ready1, submit, queued, flush, wait, done, inv, f0, f1;
} band_span;
typedef struct {
    unsigned raw_bad, score_bad, band_bad, act_bad, guard_bad, winner, ok;
} check;
typedef struct {
    pi_span pi[PIPE_WIRES];
    band_span band[PIPE_BANDS];
    unsigned wall0, wall1, tail0, tail1, window, restored;
    pipe_profile profile;
    check result;
} receipt;
typedef struct {
    pi_span *spans;
    unsigned next, limit, retired;
    bool active, seen;
} pi_queue;
typedef struct { float best; unsigned winner; } score_state;

static receipt sample;

static inline void *cached(unsigned addr)
{
    return (void *)(uintptr_t)(0x80000000u | addr);
}

static void reserve(void)
{
    unsigned vi = *(volatile uint32_t *)0xa4400004u;
    if (get_memory_size() != 8388608 || !vi || vi > RING_LO - GUARD - 320u * 512u * 4u)
        failure("memory");
    unsigned size = 0x6f0000;
    void *lease = malloc_uncached_aligned(GUARD, size);
    if (!lease || PhysicalAddr(lease) > RING_LO - GUARD ||
        PhysicalAddr(lease) + size < SCORE + SCORE_BYTES + GUARD)
        failure("lease");
}

static void issue(pi_span *s, wire w)
{
    s->begin = count_read();
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    *PI_DRAM_ADDR = wire_dest(w);
    *PI_CART_ADDR = 0x10000000u + wire_cart(w);
    MEMORY_BARRIER();
    s->len0 = count_read();
    *PI_WR_LEN = w.bytes - 1;
    MEMORY_BARRIER();
    s->len1 = count_read();
}

static bool observe(pi_span *s, bool first)
{
    unsigned lo = count_read();
    unsigned status = *PI_STATUS;
    unsigned hi = count_read();
    if (first)
        s->first = status;
    if ((status & 4u) || hi - s->begin > TICKS_FROM_MS(250))
        failure("pi_join");
    if (status & 3u) {
        s->busy_lo = lo;
        return false;
    }
    s->idle = hi;
    s->last = status;
    return true;
}

/* One identical foreground policy. The active request must report idle,
 * then its successor can issue immediately within the one-band horizon. */
static __attribute__((noinline, noclone)) void pump(pi_queue *q)
{
    if (q->active) {
        bool ready = observe(q->spans + q->next, !q->seen);
        q->seen = true;
        if (!ready)
            return;
        q->next++;
        q->active = false;
    }
    if (q->next < PIPE_WIRES && wires[q->next].band <= q->limit) {
        if (q->retired < release[wires[q->next].band])
            failure("ring_release");
        issue(q->spans + q->next, wires[q->next]);
        q->active = true;
        q->seen = false;
    }
}

static void ready(pi_queue *q, unsigned band, unsigned *lo, unsigned *hi)
{
    *lo = count_read();
    while (q->next < PIPE_WIRES && wires[q->next].band <= band)
        pump(q);
    *hi = count_read();
}

static void boot_read(wire w)
{
    pi_span s = {0};
    issue(&s, w);
    bool first = true;
    while (!observe(&s, first))
        first = false;
    *PI_STATUS = 2;
    MEMORY_BARRIER();
}

static void prepare(void)
{
    data_cache_hit_writeback_invalidate(cached(RING_LO), RING_HI - RING_LO);
    data_cache_hit_writeback_invalidate(cached(RAW), 2 * RAW_BYTES);
    data_cache_hit_writeback_invalidate(cached(SCORE), SCORE_BYTES);
    seed(RING_LO - GUARD, NULL, GUARD + RING_HI - RING_LO + GUARD);
    seed(RAW - GUARD, NULL, GUARD + 2 * RAW_BYTES + GUARD);
    seed(ACT - GUARD, NULL, GUARD);
    seed(ACT + ACT_BYTES, NULL, GUARD);
    seed(SCORE - GUARD, NULL, GUARD + SCORE_BYTES + GUARD);
    int16_t *act = cached(ACT);
    for (unsigned i = 0; i < COLS; i++)
        act[i] = activation(i);
    boot_read((wire){0, 0, BAND});
}

static __attribute__((noinline, noclone))
rspq_syncpoint_t submit(unsigned i, band_span *s)
{
    s->submit = count_read();
    if (!i)
        data_cache_hit_writeback(cached(ACT), ACT_BYTES);
    const uint8_t *base = cached(landing[i]);
    const int16_t *act = cached(ACT);
    int32_t *out = cached(raw_addr(i));
    for (unsigned g = 0; g < GROUPS; g++)
        gemv_w8_submit(base + g * ROWS * GROUP, act + g * GROUP, out + g * ROWS, ROWS);
    rspq_syncpoint_t fence = rspq_syncpoint_new();
    s->queued = count_read();
    rspq_flush();
    s->flush = count_read();
    return fence;
}

static void join_w(pi_queue *q, rspq_syncpoint_t fence, unsigned i, band_span *s)
{
    s->wait = count_read();
    while (!rspq_syncpoint_check(fence)) {
        pump(q);
        if (count_read() - s->submit > TICKS_FROM_MS(250))
            failure("w_timeout");
    }
    s->done = count_read();
    data_cache_hit_invalidate(cached(raw_addr(i)), RAW_BYTES);
    s->inv = count_read();
}

/* Same arithmetic and order as HVW, with matched PI observation sites
 * between four-group fold chunks. No FPU scale math before the full fold. */
static __attribute__((noinline, noclone))
void finish(pi_queue *q, score_state *state, unsigned i, band_span *s)
{
    s->f0 = count_read();
    pump(q);
    const int32_t *raw = cached(raw_addr(i));
    int32_t sums[ROWS] = {0};
    for (unsigned g = 0; g < GROUPS; g += 4) {
        for (unsigned j = g; j < g + 4; j++)
            for (unsigned r = 0; r < ROWS; r++)
                sums[r] += raw[j * ROWS + r] >> 8;
        pump(q);
    }
    const float *scales = cached(landing[i] + CODES);
    float *out = cached(score_addr(i));
    for (unsigned r = 0; r < ROWS; r++) {
        float combined = scales[r] * ACT_SCALE;
        float score = (float)sums[r] * combined;
        out[r] = score;
        if (score > state->best) {
            state->best = score;
            state->winner = i * ROWS + r;
        }
    }
    q->retired++;
    s->f1 = count_read();
    pump(q);
}

static void mask_pi(void)
{
    if (owned || !profile_pi_idle() || t64_pi_read() != profile_boot)
        failure("pi_idle");
    profile = (pipe_profile){0};
    saved_pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    owned = true;
}

static void guard_check(check *v)
{
    v->guard_bad = diff(RING_LO - GUARD, NULL, GUARD) + diff(RING_HI, NULL, GUARD)
        + diff(RAW - GUARD, NULL, GUARD) + diff(RAW + 2 * RAW_BYTES, NULL, GUARD)
        + diff(ACT - GUARD, NULL, GUARD) + diff(ACT + ACT_BYTES, NULL, GUARD)
        + diff(SCORE - GUARD, NULL, GUARD) + diff(SCORE + SCORE_BYTES, NULL, GUARD);
    const volatile int16_t *act = (const volatile int16_t *)unc(ACT);
    for (unsigned i = 0; i < COLS; i++)
        v->act_bad += act[i] != activation(i);
}

static void check_output(check *v, unsigned b, score_state *reference)
{
    const volatile int32_t *raw = (const volatile int32_t *)unc(raw_addr(b));
    const float *score = cached(score_addr(b));
    for (unsigned r = 0; r < ROWS; r++) {
        int32_t dot = 0;
        for (unsigned g = 0; g < GROUPS; g++) {
            int d = ref_group(b, r, g);
            v->raw_bad += raw[g * ROWS + r] != 256 * d;
            dot += d;
        }
        float want = (float)dot * (fp32(scale_bits(b, r)) * ACT_SCALE);
        v->score_bad += memcmp(score + r, &want, sizeof(want)) != 0;
        if (reference && want > reference->best) {
            reference->best = want;
            reference->winner = b * ROWS + r;
        }
    }
}

static void check_band(check *v, unsigned b, unsigned start)
{
    const volatile uint8_t *data = unc(landing[b]);
    for (unsigned i = start; i < BAND; i++)
        v->band_bad += data[i] != expected_byte(b * BAND + i);
}

static bool checks_ok(const check *v)
{
    return !(v->raw_bad | v->score_bad | v->band_bad | v->act_bad | v->guard_bad);
}

/* Audit never arms Image C. Observe its boot state without issuing any
 * profile writes, then give PI IRQ ownership back exactly as acquired. */
static __attribute__((noinline, noclone)) void leave_boot_audit(boot_receipt *r)
{
    r->armed = profile_arming;
    r->tuple = t64_pi_read();
    r->pi_before = *PI_STATUS;
    r->irq_before = saved_pi_irq;
    if (!owned || r->armed || r->tuple != profile_boot || (r->pi_before & 15u))
        failure("audit_pi_before");
    r->reads_ok = !profile_supported
        || (profile_cart_read(PIPE_C_FAST, &r->fast)
            && profile_cart_read(PIPE_C_TRACE, &r->trace));
    r->pi_after = *PI_STATUS;
    if ((r->pi_after & 15u) || t64_pi_read() != profile_boot)
        failure("audit_pi_after");
    set_PI_interrupt(saved_pi_irq);
    MEMORY_BARRIER();
    r->irq_after = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    owned = false;
    r->ok = boot_audit_ok(r, profile_boot, profile_supported);
}

/* Sequential untimed audit uses the same functions and packet addresses.
 * Check each lease before reuse, including the final ready-only payload. */
static check audit(boot_receipt *handoff)
{
    check v = {0};
    score_state real = {-FLT_MAX, 0}, ref = real;
    pi_queue quiet = {.next = PIPE_WIRES};
    mask_pi();
    prepare();
    unsigned p = 0;
    for (unsigned b = 0; b < PIPE_READY; b++) {
        while (p < PIPE_WIRES && wires[p].band == b)
            boot_read(wires[p++]);
        check_band(&v, b, 0);
        if (b == PIPE_BANDS)
            break;
        band_span tmp;
        rspq_syncpoint_t fence = submit(b, &tmp);
        join_w(&quiet, fence, b, &tmp);
        finish(&quiet, &real, b, &tmp);
        check_output(&v, b, &ref);
    }
    v.winner = ref.winner;
    guard_check(&v);
    leave_boot_audit(handoff);
    v.ok = handoff->ok && checks_ok(&v) && real.winner == ref.winner;
    return v;
}

static void measure(receipt *v, bool overlap, unsigned winner)
{
    memset(v, 0, sizeof(*v));
    mask_pi();
    prepare();
    unsigned start = count_read();
    if (!pipe_profile_enter(&profile))
        failure("profile_enter");
    pi_queue q = {.spans = v->pi};
    score_state state = {-FLT_MAX, 0};
    v->wall0 = count_read();
    for (unsigned i = 0; i < PIPE_BANDS; i++) {
        band_span *s = v->band + i;
        ready(&q, i, &s->ready0, &s->ready1);
        q.limit = i + 1;
        pump(&q);
        rspq_syncpoint_t fence = submit(i, s);
        pump(&q);
        if (overlap && i)
            finish(&q, &state, i - 1, v->band + i - 1);
        join_w(&q, fence, i, s);
        pump(&q);
        if (!overlap)
            finish(&q, &state, i, s);
    }
    if (overlap)
        finish(&q, &state, PIPE_BANDS - 1, v->band + PIPE_BANDS - 1);
    ready(&q, PIPE_BANDS, &v->tail0, &v->tail1);
    if (q.retired != PIPE_BANDS || q.next != PIPE_WIRES || q.active)
        failure("incomplete");
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    v->wall1 = count_read();
    v->restored = restore_profile();
    v->window = count_read() - start;
    v->profile = profile;
    if (!v->restored)
        failure("profile_return");

    check *proof = &v->result;
    proof->winner = state.winner;
    for (unsigned i = 3; i < PIPE_READY; i++)
        check_band(proof, i, 0);
    /* Old band2's tail is never overwritten by the shifted ring. */
    check_band(proof, 2, landing[PIPE_READY - 1] + BAND - landing[2]);
    for (unsigned i = PIPE_BANDS - 2; i < PIPE_BANDS; i++)
        check_output(proof, i, NULL);
    guard_check(proof);
    proof->ok = checks_ok(proof) && state.winner == winner;
}

static void report(unsigned i, const receipt *v)
{
    const pipe_profile *p = &v->profile;
    debugf("HVP,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
        i, pipe_profile_mode(), (unsigned)profile_boot, (unsigned)p->data, (unsigned)p->restored,
        (unsigned)p->fast_on, (unsigned)p->fast_end, (unsigned)p->fast_off, v->window, v->restored);
    debugf("HVP,CASE,id=%u,arm=%c,warmup=%u,wall0=%u,wall1=%u,wall=%u\n",
        i, pipe_arms[i], i < 2, v->wall0, v->wall1, v->wall1 - v->wall0);
    for (unsigned j = 0; j < PIPE_WIRES; j++) {
        const pi_span *s = v->pi + j;
        debugf("HVP,PI,id=%u,piece=%u,begin=%u,len0=%u,len1=%u,busy_lo=%u,idle=%u,first=0x%08x,last=0x%08x\n",
            i, j, s->begin, s->len0, s->len1, s->busy_lo, s->idle, s->first, s->last);
    }
    for (unsigned b = 0; b < PIPE_BANDS; b++) {
        const band_span *s = v->band + b;
        debugf("HVP,BAND,id=%u,band=%u,ready0=%u,ready1=%u,submit=%u,queued=%u,flush=%u,wait=%u,done=%u,inv=%u,f0=%u,f1=%u\n",
             i, b, s->ready0, s->ready1, s->submit, s->queued, s->flush, s->wait, s->done, s->inv, s->f0, s->f1);
    }
    debugf("HVP,TAIL,id=%u,ready0=%u,ready1=%u\n", i, v->tail0, v->tail1);
    const check *c = &v->result;
    debugf("HVP,CHECK,id=%u,dots=4096,scores=256,raw_bad=%u,score_bad=%u,band_bad=%u,act_bad=%u,guard_bad=%u,winner=%u,ok=%u\n",
        i, c->raw_bad, c->score_bad, c->band_bad, c->act_bad, c->guard_bad, c->winner, c->ok);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("haidass_vocab_pipeline", "hvp28r2");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Haidass pipeline"});
    rspq_init();
    gemv_w8_init();
    if (!pipe_profile_init())
        failure("profile_init");
    debugf("HVP,BOOT,build=hvp28r2,memory=%u,schema=2,cases=8\n", (unsigned)get_memory_size());
    reserve();
    debugf("HVP,PLAN,arms=%s,bands=9,ready=10,rows=128,k=512,band=66048,cart_delta=%u\n",
        pipe_arms, CART_DELTA);
    for (unsigned i = 0; i < PIPE_WIRES; i++) {
        wire w = wires[i];
        debugf("HVP,CUT,piece=%u,band=%u,cart=%u,dest=%u,bytes=%u\n",
            i, w.band, wire_cart(w), wire_dest(w), w.bytes);
    }

    /* Preserve first use of W for the explicit warmup sample. The value
     * comes from the portable host oracle and the complete audit below. */
    const unsigned expected_winner = 1138;
    unsigned errors = 0, restored = 1;
    for (unsigned i = 0; i < PIPE_CASES; i++) {
        measure(&sample, pipe_arms[i] == 'p', expected_winner);
        errors += !sample.result.ok;
        restored &= sample.restored;
        report(i, &sample);
    }
    boot_receipt handoff = {0};
    check whole = audit(&handoff);
    whole.ok &= whole.winner == expected_winner;
    errors += !whole.ok;
    restored &= handoff.ok;
    debugf("HVP,AUDIT_RESTORE,mode=boot,tuple=0x%08x,pi_before=0x%08x,pi_after=0x%08x,armed=%u,fast=0x%08x,trace=0x%08x,pi_irq_before=%u,pi_irq_after=%u,ok=%u\n",
        (unsigned)handoff.tuple, (unsigned)handoff.pi_before, (unsigned)handoff.pi_after,
        handoff.armed, (unsigned)handoff.fast, (unsigned)handoff.trace,
        handoff.irq_before, handoff.irq_after, handoff.ok);
    debugf("HVP,AUDIT,bands=9,dots=18432,scores=1152,raw_bad=%u,score_bad=%u,band_bad=%u,act_bad=%u,guard_bad=%u,winner=%u,ok=%u\n",
        whole.raw_bad, whole.score_bad, whole.band_bad, whole.act_bad, whole.guard_bad, whole.winner, whole.ok);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("HVP,END,mode=%s,cases=8,errors=%u,restored=%u\n", pipe_profile_mode(), errors, restored);
    hold();
}
