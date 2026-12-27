enum {
    SCATTER_FIRST = 1792,
    SCATTER_END = SCATTER_FIRST + PROJ_CROSS * PROJ_SECTORS,
    SCATTER_CAPACITY = 2560,
    SCATTER_OPEN = 0x6201, SCATTER_CLOSE = 0x6202,
};
_Static_assert(SCATTER_END == 17920 && SCATTER_END < 18160, "accepted N1 extent");
static const char scatter_policies[] = "ussuussu";
static const char scatter_record[] = "01011010";

typedef struct {
    uint8_t rank;
    uint16_t word;
} scatter_job;

/* Map the 63 live job IDs to dense ranks. The sorted policy places each job
 * directly into its rank index, without changing its packed destination. */
static bool scatter_order(const uint16_t words[PROJ_CROSS], bool sorted,
                          scatter_job jobs[PROJ_CROSS])
{
    uint64_t slots = 0;
    for (unsigned i = 0; i < PROJ_CROSS; ++i) {
        unsigned id = words[i] >> 6, slot = words[i] & 63, rank = 0;
        if (slot >= PROJ_CROSS || (slots & (1ull << slot)) || id >= 576)
            return false;
        slots |= 1ull << slot;
        for (unsigned j = 0; j < PROJ_CROSS; ++j) {
            unsigned prev = words[j] >> 6;
            if (i != j && id == prev)
                return false;
            rank += prev < id;
        }
        jobs[sorted ? rank : i] = (scatter_job){rank, words[i]};
    }
    return true;
}

static unsigned scatter_sector(unsigned rank)
{
    return SCATTER_FIRST + rank * PROJ_SECTORS;
}

/* The recorder reports levels and time extension words, not HEAD commits. */
static unsigned scatter_trace_jobs(const uint16_t *words, unsigned count,
                                   uint32_t *span_ticks)
{
    struct { uint32_t lo, hi; } sd[2][PROJ_CROSS];
    unsigned ends[2] = {0};
    unsigned level = 0, markers = 0;
    uint32_t ticks = 0, open = 0, close = 0;
    if (!count || count >= SCATTER_CAPACITY)
        return 0;
    for (unsigned i = 0; i < count; ++i) {
        unsigned header = words[2*i], value = words[2*i+1], type = header >> 13;
        ticks += header & 8191u;
        if (type == 0) {
            if (value)
                return 0;
            continue;
        }
        if (type == 4) {
            if (level)
                return 0;
            /* Image C records the arm write before the first explicit marker. */
            if (i == 0 && value == 0)
                continue;
            if (markers == 0 && value == SCATTER_OPEN)
                open = ticks;
            else if (markers == 1 && value == SCATTER_CLOSE)
                close = ticks;
            else
                return 0;
            ++markers;
            continue;
        }
        if (type != 5 || value > 7 || (value && markers != 1))
            return 0;
        for (unsigned bit = 0; bit < 2; ++bit) {
            if (!((level ^ value) & (1u << bit)))
                continue;
            unsigned n = ends[bit];
            if (n >= PROJ_CROSS)
                return 0;
            if (value & (1u << bit))
                sd[bit][n].lo = ticks;
            else {
                sd[bit][n].hi = ticks;
                ++ends[bit];
            }
        }
        level = value;
    }
    if (markers != 2 || level || close <= open || ends[0] != PROJ_CROSS || ends[1] != PROJ_CROSS)
        return 0;
    uint32_t last = open;
    for (unsigned i = 0; i < PROJ_CROSS; ++i) {
        uint32_t d = sd[0][i].lo, t = sd[1][i].lo;
        uint32_t e = sd[0][i].hi, u = sd[1][i].hi;
        if ((d < t ? d : t) < last || (d > t ? d : t) >= (e < u ? e : u))
            return 0;
        last = e > u ? e : u;
    }
    *span_ticks = close - open;
    return PROJ_CROSS;
}

#ifndef __mips__
static bool scatter_host(void)
{
    scatter_job u[PROJ_CROSS], s[PROJ_CROSS];
    if (!scatter_order(projection_expected, false, u) || !scatter_order(projection_expected, true, s))
        return false;
    unsigned enabled[2] = {0}, disabled[2] = {0};
    for (unsigned i = 0; i < 8; ++i) {
        bool sorted = scatter_policies[i] == 's';
        ++(scatter_record[i] == '1' ? enabled : disabled)[sorted];
        if (scatter_policies[i] != scatter_policies[7-i] ||
            scatter_record[i] != scatter_record[7-i])
            return false;
    }
    if (enabled[0] != 2 || enabled[1] != 2 || disabled[0] != 2 || disabled[1] != 2)
        return false;
    for (unsigned i = 0; i < PROJ_CROSS; ++i)
        if (u[i].word != projection_expected[i] || s[u[i].rank].word != u[i].word ||
            s[i].rank != i || (i && (s[i-1].word >> 6) >= (s[i].word >> 6)) ||
            scatter_sector(i) + PROJ_SECTORS > SCATTER_END)
            return false;
    for (unsigned i = 57; i < PROJ_CROSS; ++i) {
        bool retained = false;
        for (unsigned j = 0; j < PROJ_CROSS; ++j)
            retained |= u[i].word == projection_previous[j];
        if (!retained)
            return false;
    }
    uint16_t trace[2 * (5 * PROJ_CROSS + 3)] = {
        (4u << 13) | 2, 0, (4u << 13) | 21, SCATTER_OPEN,
    };
    unsigned n = 2;
    for (unsigned i = 0; i < PROJ_CROSS; ++i) {
        const unsigned levels[] = {2, 3, 3, 2, 0};
        for (unsigned j = 0; j < 5; ++j) {
            trace[2*n] = j == 2 ? 8191 : ((5u << 13) | 2);
            trace[2*n+1] = j == 2 ? 0 : levels[j];
            ++n;
        }
    }
    trace[2*n] = (4u << 13) | 1;
    trace[2*n+1] = SCATTER_CLOSE;
    uint32_t ticks;
    if (scatter_trace_jobs(trace, n + 1, &ticks) != PROJ_CROSS ||
        ticks != PROJ_CROSS * (8191 + 8) + 1 ||
        scatter_trace_jobs(trace + 2, n, &ticks) != PROJ_CROSS ||
        scatter_trace_jobs(trace, n, &ticks) ||
        scatter_trace_jobs(trace, SCATTER_CAPACITY, &ticks))
        return false;
    trace[1] = 1; /* Unexpected leading marker. */
    if (scatter_trace_jobs(trace, n + 1, &ticks))
        return false;
    trace[1] = 0;
    trace[3] = 0; /* A second arm record cannot substitute for OPEN. */
    if (scatter_trace_jobs(trace, n + 1, &ticks))
        return false;
    trace[3] = SCATTER_OPEN;
    trace[2*n+1] = 0; /* An arm record cannot substitute for CLOSE. */
    if (scatter_trace_jobs(trace, n + 1, &ticks))
        return false;
    trace[2*n+1] = SCATTER_CLOSE;
    trace[5] = 8;
    return scatter_trace_jobs(trace, n + 1, &ticks) == 0;
}
#endif
