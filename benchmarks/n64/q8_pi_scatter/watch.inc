enum { SCATTER_TRACE_BASE = 0x1ffe1000 };
typedef struct {
    projection_span order, arm, mark[2], snap;
    unsigned reg, events, jobs;
    bool stable, clear, dumped, on, armed;
} scatter_watch;

static scatter_watch scatter_receipt;
static _Alignas(16) uint16_t scatter_trace[2 * SCATTER_CAPACITY];

static bool scatter_mark(projection_span *span, unsigned tag)
{
    span->lo = count_read();
    bool ok = mixed_write(PIPE_C_TRACE, tag);
    span->hi = count_read();
    return ok;
}

static bool scatter_arm(void)
{
    scatter_watch *w = &scatter_receipt;
    w->arm.lo = count_read();
    w->armed = true;
    bool ok = mixed_write(PIPE_C_TRACE, w->on ? 0x540b0000 : 0x54000000);
    w->arm.hi = count_read();
    return ok && scatter_mark(&w->mark[0], SCATTER_OPEN);
}

static bool scatter_disarm(void)
{
    scatter_watch *w = &scatter_receipt;
    if (!w->armed)
        return true;
    uint32_t raw;
    if (!projection_boot() || !mixed_write(PIPE_C_TRACE, 0x54000000) ||
        !profile_cart_read(PIPE_C_TRACE, &raw) || (raw >> 16) != 0x0800)
        return false;
    w->clear = true;
    w->armed = false;
    return true;
}

static bool scatter_snapshot(void)
{
    scatter_watch *w = &scatter_receipt;
    if (!scatter_mark(&w->mark[1], SCATTER_CLOSE))
        return false;
    w->snap.lo = count_read();
    wait_ticks(TICKS_FROM_US(6));
    for (unsigned i = 0; i < 8; ++i) {
        uint32_t a, b;
        if (!profile_cart_read(PIPE_C_TRACE, &a) || !profile_cart_read(PIPE_C_TRACE, &b))
            break;
        w->reg = b >> 16;
        if ((a >> 16) != w->reg || w->reg & 1)
            continue;
        unsigned next = w->reg & 0x1fff;
        w->stable = next >= 0x800 && next <= 0x1c00;
        if (w->stable)
            w->events = (next - 0x800) / 2;
        break;
    }
    bool ok = scatter_disarm();
    w->snap.hi = count_read();
    return ok;
}

static bool scatter_dump(void)
{
    scatter_watch *w = &scatter_receipt;
    if (!w->clear || !w->stable || w->armed)
        return false;
    if (!w->on)
        return w->reg == 0x0800 && !w->events;
    if (!w->events)
        return false;
    uint16_t *words = UncachedAddr(scatter_trace);
    w->dumped = mixed_dma(words, SCATTER_TRACE_BASE, (w->events * 4 + 15u) & ~15u, true);
    if (!w->dumped)
        return false;
    uint32_t span_ticks = 0;
    w->jobs = scatter_trace_jobs(words, w->events, &span_ticks);
    /* Check the summed delta stream against the independently wrapped Count
     * span. Allow clock drift here; the raw marker brackets remain available
     * for stricter endpoint alignment in Console's decoder. */
    uint32_t count_span = w->mark[1].lo - w->mark[0].lo, trace_span = 15 * span_ticks;
    uint32_t delta = count_span > trace_span ? count_span - trace_span : trace_span - count_span;
    return !(w->reg & 0x6000) && w->jobs == PROJ_CROSS && delta <= count_span / 200 + 60;
}

static void scatter_report_watch(unsigned pass, bool ok)
{
    const scatter_watch *w = &scatter_receipt;
    char name[3] = {scatter_policies[pass], '0' + pass, 0};
    REPORT("PROJ,WATCH,pass=%u,on=%d,arm_lo=%lu,arm_hi=%lu,snap_lo=%lu,snap_hi=%lu,"
           "reg=0x%04x,stable=%d,clear=%d,events=%u,jobs=%u,ok=%d\n", pass, w->on,
           (unsigned long)w->arm.lo, (unsigned long)w->arm.hi,
           (unsigned long)w->snap.lo, (unsigned long)w->snap.hi, w->reg,
           w->stable, w->clear, w->events, w->jobs, ok);
    for (unsigned i = 0; i < 2; ++i)
        REPORT("MARK,%s,tag=0x%04x,lo=%lu,hi=%lu\n", name, SCATTER_OPEN+i,
               (unsigned long)w->mark[i].lo, (unsigned long)w->mark[i].hi);
    if (!w->dumped)
        return;
    REPORT("TRC,%s,events=%u,lost=%u,full=%u,control=0x0b\n", name, w->events,
           (w->reg >> 14) & 1, (w->reg >> 13) & 1);
    const uint16_t *words = UncachedAddr(scatter_trace);
    for (unsigned i = 0; i < w->events;) {
        char line[240] = "TE";
        unsigned length = 2, limit = i + 10;
        while (i < limit && i < w->events) {
            unsigned h = words[2*i], value = words[2*i+1];
            length += snprintf(line + length, sizeof(line) - length, " %u:%u:%u", h>>13, h&8191, value);
            ++i;
        }
        REPORT("%s\n", line);
    }
}
