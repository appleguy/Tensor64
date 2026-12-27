/* Separation of SD data-engine state from guest-observed readiness.
 * Included by the dedicated q8_sd_engine build after SD and PI primitives. */
enum { ENGINE_POLLS = 2048, ENGINE_EVENTS = 2560, OPEN_TAG = 0x6201, CLOSE_TAG = 0x6202 };
typedef struct { span interval; uint32_t raw; } engine_poll;
typedef struct {
    span setup, mark[2], submit;
    unsigned polls, vi_in, vi_out, events, reg;
    bool stable;
} engine_run;

#if !defined(SDOV_WATCH) || defined(SDOV_SCAN)
static engine_poll engine_log[ENGINE_POLLS];
#endif
static _Alignas(16) uint16_t engine_words[2 * ENGINE_EVENTS];

static unsigned engine_vi(void)
{
    return *(volatile uint32_t *)0xa4400010u & 1023u;
}

#ifndef SDOV_CHAIN_WATCH
static bool engine_line(unsigned target)
{
    uint32_t begin = stamp();
    while ((engine_vi() & 1022) != target)
        if (stamp() - begin > TICKS_FROM_MS(40))
            return false;
    return true;
}
#endif

/* I selects a sector. s reads into a volatile SDRAM address. No list or
 * recorder is running when the MCU sector pointer is changed. */
static bool engine_fw_wait(void)
{
    uint32_t raw, start = stamp();
    do {
        if (!cart_read(FW_STATUS, &raw) || stamp()-start > TICKS_FROM_MS(250))
            return false;
    } while (raw & (1u << 31));
    return !(raw & (1u << 30));
}

#ifndef SDOV_WATCH
#ifndef SDOV_RESTART
static bool engine_stock_prepare(uint32_t lba)
{
    return !list_active && !engine_recording && engine_fw_wait() &&
           cart_write(FW_ARG0, lba) && cart_write(FW_ARG1, 0) &&
           cart_write(FW_STATUS, 'I') && engine_fw_wait() &&
           cart_write(FW_ARG0, ROM_PI + CART_SCRATCH) && cart_write(FW_ARG1, JOB_SECTORS);
}
#endif

static bool engine_arm(void)
{
    uint32_t fast;
    fast_armed = true;
    if (!cart_write(FAST_CTL, 0x53430006u) || !cart_read(FAST_CTL, &fast) ||
        fast >> 16 != 0x5b06 || !open_empty_list())
        return false;
    return true;
}

#if !defined(SDOV_STREAM) && !defined(SDOV_RESTART)
static bool engine_list_prepare(uint32_t lba, unsigned sectors)
{
    if (!engine_arm())
        return false;
    volatile uint32_t *words = UncachedAddr(ring);
    words[0] = (sectors - 1) << 4 | 5;
    words[1] = CART_SCRATCH;
    words[2] = sectors * SECTOR_BYTES;
    words[3] = lba;
    MEMORY_BARRIER();
    span prep;
    return dma(words, SL_RING, 16, false, false, &prep);
}
#endif
#endif

static bool engine_mark(span *s, unsigned tag)
{
    s->start = stamp();
    bool ok = cart_write(ENGINE_TRACE, tag);
    s->end = stamp();
    return ok;
}

#if !defined(SDOV_STREAM) && !defined(SDOV_WATCH) && !defined(SDOV_RESTART)
static bool engine_request(engine_run *r, bool stock)
{
    r->submit.start = stamp();
    if (!cart_write(stock ? FW_STATUS : SL_TAIL, stock ? 's' : 1))
        return false;
    r->submit.end = stamp();
    while (r->polls < ENGINE_POLLS) {
        engine_poll *p = &engine_log[r->polls++];
        p->interval.start = stamp();
        bool ok = cart_read(stock ? FW_STATUS : SL_CTL, &p->raw);
        p->interval.end = stamp();
        if (!ok || p->interval.end - r->submit.start > TICKS_FROM_MS(20))
            return false;
        int result = engine_status(stock, p->raw);
        if (result)
            return result == 1;
        wait_ticks(TICKS_FROM_US(4));
    }
    return false;
}
#endif

static bool engine_snapshot(engine_run *r)
{
    wait_ticks(TICKS_FROM_US(6));
    for (int tries = 0; tries < 8; ++tries) {
        uint32_t a, b;
        if (!cart_read(ENGINE_TRACE, &a) || !cart_read(ENGINE_TRACE, &b))
            return false;
        r->reg = b >> 16;
        if ((a >> 16) == r->reg && !(r->reg & 1)) {
            unsigned next = r->reg & 0x1fff;
            if (next < 0x800 || next > 0x1c00)
                return false;
            r->events = (next - 0x800)/2;
            r->stable = true;
            break;
        }
    }
    return true;
}

#if !defined(SDOV_WATCH) && !defined(SDOV_RESTART)
/* Explicitly replace the previous bytes in cart SDRAM with a different
 * contiguous part of the same file. Verify this fill before timing so that
 * a no-op read cannot pass by inheriting the preceding case. */
static bool engine_verify(unsigned offset, unsigned bytes)
{
    span read;
    for (unsigned i = 0; i < bytes; ++i)
        expert[i] = oracle[offset+i] ^ 0xff;
    if (!dma(expert, ROM_PI+CART_SCRATCH, bytes, true, false, &read))
        return false;
    for (unsigned i = 0; i < bytes; ++i)
        if (expert[i] != oracle[offset+i])
            return false;
    return true;
}

#ifndef SDOV_STREAM
static bool engine_prefill(uint32_t lba)
{
    bool ok = engine_stock_prepare(lba+JOB_SECTORS) && cart_write(FW_STATUS, 's') && engine_fw_wait();
    return ok && engine_verify(JOB_BYTES, JOB_BYTES);
}
#endif
#endif

static void engine_dump(const char *name, const engine_run *r, bool record)
{
    for (unsigned i = 0; i < 2; ++i)
        debugf("MARK,%s,tag=0x%04x,lo=%lu,hi=%lu\n", name, OPEN_TAG+i,
               (unsigned long)r->mark[i].start, (unsigned long)r->mark[i].end);
#if !defined(SDOV_WATCH) || defined(SDOV_SCAN)
    for (unsigned i = 0; i < r->polls; ++i) {
        const engine_poll *p = &engine_log[i];
        debugf("SDOV,POLL,case=%s,index=%u,lo=%lu,hi=%lu,status=0x%08lx\n", name, i,
               (unsigned long)p->interval.start, (unsigned long)p->interval.end, (unsigned long)p->raw);
    }
#endif
    if (!record)
        return;
    debugf("TRC,%s,events=%u,lost=%u,full=%u,control="
#ifdef SDOV_CHAIN_WATCH
           "0x0b"
#else
           "0x09"
#endif
           "\n", name, r->events, (r->reg>>14)&1, (r->reg>>13)&1);
    volatile uint16_t *w = UncachedAddr(engine_words);
    for (unsigned i = 0; i < r->events;) {
        char line[240] = "TE";
        unsigned len = 2, limit = i + 10;
        while (i < limit && i < r->events) {
            unsigned code = w[2*i], value = w[2*i+1];
            len += snprintf(line+len, sizeof(line)-len, " %u:%u:%u", code>>13, code&8191, value);
            ++i;
        }
        debugf("%s\n", line);
    }
}

static bool engine_finish(engine_run *r, bool record, bool ok)
{
    span dump;
    uint32_t after = 0;
    if (ok && record)
        ok = engine_snapshot(r);
    bool stopped = stop_and_disarm();
    if (!stopped)
        recovery_disarm();
    bool clear = stopped && cart_read(ENGINE_TRACE, &after) && (after >> 16) == 0x0800;
    if (ok && clear && r->events)
        ok = dma(UncachedAddr(engine_words), ENGINE_DATA, (r->events*4+15u)&~15u, true, false, &dump);
    if (!ok && !engine_fw_wait()) {
        uint32_t raw;
        /* Do not issue any further command while a prior MCU request owns SD. */
        if (!cart_read(FW_STATUS, &raw) || raw & (1u << 31))
            for (;;) wait_ms(10);
    }
    return ok && clear;
}

#ifndef SDOV_CHAIN_WATCH
static bool engine_start(engine_run *r, bool record)
{
    if (!engine_line(176))
        return false;
    if (record) {
        engine_recording = true;
        if (!cart_write(ENGINE_TRACE, 0x54090000u))
            return false;
    }
    if (!engine_line(178) || !engine_mark(&r->mark[0], OPEN_TAG))
        return false;
    r->vi_in = engine_vi();
    return (r->vi_in & 1022) == 178;
}
#endif

#ifdef SDOV_STREAM
#include "q8_sd_stream.inc"
#elif defined(SDOV_RESTART)
#include "q8_sd_restart.inc"
#elif !defined(SDOV_WATCH)
static bool engine_case(const char *name, uint32_t lba, bool stock, unsigned sectors,
                        bool record, bool warm)
{
    engine_run r = {0};
    disable_interrupts();
    bool ok = engine_prefill(lba);
    r.setup.start = stamp();
    ok = ok && (stock ? engine_stock_prepare(lba) : engine_list_prepare(lba, sectors));
    r.setup.end = stamp();
    bool started = ok && engine_start(&r, record);
    bool complete = started && engine_request(&r, stock);
    r.vi_out = engine_vi();
    bool clear = engine_finish(&r, record, complete && engine_mark(&r.mark[1], CLOSE_TAG));
    ok = clear && engine_verify(0, sectors * SECTOR_BYTES);
    enable_interrupts();
    if (!warm && ok) {
        debugf("SDOV,ENGINE,case=%s,stock=%d,sectors=%u,on=%d,vi_in=%u,vi_out=%u,"
               "setup_lo=%lu,setup_hi=%lu,start=%lu,posted=%lu,polls=%u,reg=0x%04x,stable=%d,clear=%d\n",
               name, stock, sectors, record, r.vi_in, r.vi_out,
               (unsigned long)r.setup.start, (unsigned long)r.setup.end,
               (unsigned long)r.submit.start, (unsigned long)r.submit.end, r.polls, r.reg, r.stable, clear);
        engine_dump(name, &r, record);
    }
    if (!ok)
        debugf("SDOV,ENGINE_ERROR,case=%s,warm=%d,started=%d,complete=%d,clear=%d,polls=%u,vi=%u\n",
               name, warm, started, complete, clear, r.polls, r.vi_in);
    return ok;
}

static unsigned engine_suite(uint32_t lba, unsigned *cases)
{
    static const char *const labels[][4] = {
        {"list16_0","list16_1","list16_2","list16_3"},
        {"stock16_0","stock16_1","stock16_2","stock16_3"},
        {"list1_0","list1_1","list1_2","list1_3"}
    };
    bool different = false;
    for (unsigned i = 0; i < SECTOR_BYTES; ++i)
        different |= oracle[i] != oracle[i+JOB_BYTES];
    if (!different)
        return 1;
    data_cache_hit_writeback_invalidate(ring, sizeof(ring));
    data_cache_hit_writeback_invalidate(engine_words, sizeof(engine_words));
    for (unsigned arm = 0; arm < 3; ++arm) {
        if (!engine_case(labels[arm][0], lba, arm == 1, arm == 2 ? 1 : 16, false, true))
            return 1;
    }
    debugf("SDOV,WARM,paths=3,distinct=1,bytes=8192\n");
    for (unsigned arm = 0; arm < 3; ++arm) {
        for (unsigned i = 0; i < 4; ++i) {
            ++*cases;
            if (!engine_case(labels[arm][i], lba, arm == 1, arm == 2 ? 1 : 16, i == 1 || i == 2, false))
                return 1;
        }
    }
    return 0;
}
#endif
