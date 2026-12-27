/* Matched 8-job queue experiment. No USB while collecting the four
 * treatments. Keep every guest poll even when the HEAD did not move. */
#include <string.h>

typedef struct {
    engine_run run;
    span pubs[STREAM_JOBS];
    engine_poll poll[ENGINE_POLLS];
    uint16_t words[2 * ENGINE_EVENTS];
} stream_capture;

_Static_assert(sizeof(stream_capture) * STREAM_CASES <= BACKGROUND_BYTES,
               "preallocated uncached observation buffer must fit");
_Static_assert((unsigned)STREAM_BYTES == PI_LIMIT && CART_SCRATCH % PI_PAGE == 0,
               "one aligned verification burst");

static bool stream_record(unsigned n)
{
    unsigned pass = n / 4 % 4;
    return pass == 1 || pass == 2;
}

static unsigned stream_cadence(unsigned n)
{
#ifdef SDOV_PACE
    (void)n;
    return 4;
#else
    return n < 16 ? 4 : 50;
#endif
}

static unsigned stream_flags(unsigned n)
{
#ifdef SDOV_PACE
    return stream_arm(n) != 0;
#else
    return stream_arm(n);
#endif
}

/* Find one read-only range that leaves every slot different from the
 * expected result in both address treatments before *each* run. */
static unsigned stream_source(void)
{
    for (unsigned k = STREAM_JOBS; k + STREAM_JOBS <= JOBS; k += STREAM_JOBS) {
        bool ok = true;
        for (unsigned i = 0; i < STREAM_JOBS; ++i) {
            const uint8_t *p = oracle + (k + i) * JOB_BYTES;
            if (!memcmp(p, oracle, JOB_BYTES) || !memcmp(p, oracle + i*JOB_BYTES, JOB_BYTES)) {
                ok = false;
                break;
            }
        }
        if (ok)
            return k;
    }
    return 0;
}

static bool stream_prefill(uint32_t lba, unsigned first)
{
    return engine_stock_prepare(lba + first*JOB_SECTORS) &&
           cart_write(FW_ARG1, STREAM_JOBS*JOB_SECTORS) &&
           cart_write(FW_STATUS, 's') && engine_fw_wait() &&
           engine_verify(first*JOB_BYTES, STREAM_BYTES);
}

static bool stream_correct(bool adjacent)
{
    span check;
    /* expert still contains the different 64 KiB verified prefill. */
    if (!dma(expert, ROM_PI+CART_SCRATCH, STREAM_BYTES, true, false, &check))
        return false;
    for (unsigned i = 0; i < STREAM_JOBS; ++i)
        if (memcmp(expert + i*JOB_BYTES, oracle + (adjacent ? i*JOB_BYTES : 0), JOB_BYTES))
            return false;
    return true;
}

static bool stream_prepare(uint32_t lba, bool adjacent)
{
    if (!engine_arm())
        return false;
    volatile uint32_t *w = UncachedAddr(ring);
    for (unsigned i = 0; i < STREAM_JOBS; ++i) {
        w[i*4+0] = (JOB_SECTORS - 1) << 4 | 5;
        w[i*4+1] = CART_SCRATCH + i*JOB_BYTES;
        w[i*4+2] = JOB_BYTES;
        w[i*4+3] = lba + (adjacent ? i*JOB_SECTORS : 0);
    }
    MEMORY_BARRIER();
    span prep;
    return dma(w, SL_RING, 16*STREAM_JOBS, false, false, &prep);
}

static bool stream_issue(engine_run *r, span *pubs, bool paced, unsigned delay, unsigned gap)
{
    unsigned head = 0;
    do {
        if (head && gap)
            wait_ticks(gap);
        unsigned tail = paced ? head+1 : STREAM_JOBS;
        span *post = &pubs[head];
        post->start = stamp();
        if (!cart_write(SL_TAIL, tail))
            return false;
        post->end = stamp();
        if (!head)
            r->submit = *post;
        do {
            if (r->polls == ENGINE_POLLS)
                return false;
            engine_poll *p = &engine_log[r->polls++];
            p->interval.start = stamp();
            bool ok = cart_read(SL_CTL, &p->raw);
            p->interval.end = stamp();
            if (!ok || p->interval.end - r->submit.start > TICKS_FROM_MS(40) ||
                !stream_head(p->raw, head, tail, &head))
                return false;
            if (head != tail)
                wait_ticks(delay);
        } while (head != tail);
    } while (head < STREAM_JOBS);
    return true;
}

static bool stream_case(uint32_t lba, unsigned first, unsigned n, stream_capture *out)
{
    engine_run r = {0};
    span pubs[STREAM_JOBS] = {0};
    unsigned arm = stream_flags(n);
#ifdef SDOV_PACE
    unsigned gap = TICKS_FROM_US(pace_delay(stream_arm(n)));
#else
    unsigned gap = TICKS_FROM_US(50);
#endif
    bool record = stream_record(n);
    disable_interrupts();
    bool ok = stream_prefill(lba, first);
    r.setup.start = stamp();
    ok = ok && stream_prepare(lba, arm & 2);
    r.setup.end = stamp();
    ok = ok && engine_start(&r, record) &&
         stream_issue(&r, pubs, arm & 1, TICKS_FROM_US(stream_cadence(n)), gap);
    r.vi_out = engine_vi();
    ok = engine_finish(&r, record, ok && engine_mark(&r.mark[1], CLOSE_TAG));
    ok = ok && stream_correct(arm & 2);
    enable_interrupts();
    if (!ok) {
        debugf("SDOV,STREAM_ERROR,index=%u,polls=%u,vi=%u\n", n, r.polls, r.vi_in);
        return false;
    }
    /* Complete the same buffer stores in each arm, outside the wall. */
    out->run = r;
    memcpy(out->pubs, pubs, sizeof(pubs));
    memcpy(out->poll, engine_log, sizeof(engine_log));
    memcpy(out->words, UncachedAddr(engine_words), sizeof(engine_words));
    return true;
}

static void stream_dump(unsigned n, const stream_capture *saved)
{
    char name[8];
    snprintf(name, sizeof(name), "s%02u", n);
    const engine_run *r = &saved->run;
    bool paced = stream_flags(n) & 1, adjacent = stream_flags(n) & 2;
    debugf("SDOV,STREAM,case=%s,pass=%u,paced=%d,adjacent=%d,poll_us=%u,on=%d,"
           "vi_in=%u,vi_out=%u,setup_lo=%lu,setup_hi=%lu,start=%lu,polls=%u,"
#ifdef SDOV_PACE
           "reg=0x%04x,stable=%d,clear=1,delay_us=%u\n",
#else
           "reg=0x%04x,stable=%d,clear=1\n",
#endif
           name, n / 4 % 4, paced, adjacent, stream_cadence(n), stream_record(n),
           r->vi_in, r->vi_out, (unsigned long)r->setup.start, (unsigned long)r->setup.end,
           (unsigned long)r->submit.start, r->polls, r->reg, r->stable
#ifdef SDOV_PACE
           , pace_delay(stream_arm(n))
#endif
    );
    for (unsigned j = 0; j < (paced ? STREAM_JOBS : 1); ++j) {
        const span *p = &saved->pubs[j];
        debugf("SDOV,SUBMIT,case=%s,tail=%u,lo=%lu,hi=%lu\n", name,
               paced ? j+1 : STREAM_JOBS, (unsigned long)p->start, (unsigned long)p->end);
    }
    memcpy(engine_log, saved->poll, sizeof(engine_log));
    memcpy(UncachedAddr(engine_words), saved->words, sizeof(engine_words));
    engine_dump(name, r, stream_record(n));
}

static unsigned engine_suite(uint32_t lba, unsigned *cases)
{
    unsigned first = stream_source();
    if (!first)
        return 1;
    stream_capture *samples = (stream_capture *)background;
    data_cache_hit_writeback_invalidate(ring, sizeof(ring));
    data_cache_hit_writeback_invalidate(engine_words, sizeof(engine_words));
    if (!stream_case(lba, first, 0, samples))
        return 1;
    for (; *cases < STREAM_CASES; ++*cases)
        if (!stream_case(lba, first, *cases, &samples[*cases]))
            break;
    debugf("SDOV,STREAM_WARM,prefill_job=%u,bytes=%u,distinct=1\n", first, STREAM_BYTES);
    for (unsigned n = 0; n < *cases; ++n)
        stream_dump(n, &samples[n]);
    return *cases != STREAM_CASES;
}
