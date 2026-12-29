enum { TRACE_CAP = 2048, PHASE_CAP = 27 };
enum trace_event {
    SD_LO, SD_HI, SD_RESULT, PI_LO, PI_HI, PI_IDLE, PI_JOIN, USE_LO, USE_HI,
    LAST_USE, SDK_LO, SDK_HI, TRACE_EVENTS
};
enum { STAGED, SDK };
struct trace_request {
    uint64_t time[TRACE_EVENTS];
    uint32_t lba, sectors, cart, dram, status;
    uint16_t mask;
    uint8_t edge, rail;
    int pi_result;
};
static struct trace_request trace_records[TRACE_CAP];
static struct trace_request *trace_pending_pi, *trace_live_pi, *trace_landing[2];
static struct {
    uint64_t lo, hi;
    unsigned index, kind;
} trace_phases[PHASE_CAP];
static unsigned trace_count, trace_lost, phase_count, phase_lost;
static bool tracing;
static uint64_t trace_lo, trace_hi;
static int trace_input, trace_output;
static uint64_t trace_polls_sd, trace_polls_pi, trace_progress, trace_tail;

static void trace_stamp(struct trace_request *r, enum trace_event e)
{
    if (r && !(r->mask & (1u << e))) {
        r->time[e] = tick();
        r->mask |= 1u << e;
    }
}

static struct trace_request *trace_request(void *dst, uint32_t lba, unsigned sectors,
                                           uint32_t cart, unsigned edge)
{
    if (!tracing) return NULL;
    if (trace_count == TRACE_CAP) {
        ++trace_lost;
        return NULL;
    }
    struct trace_request *r = &trace_records[trace_count++];
    r->lba = lba;
    r->sectors = sectors;
    r->cart = cart;
    r->dram = (uint32_t)((uintptr_t)dst & 0x1fffffffu);
    r->edge = edge;
    r->rail = cart ? STAGED : SDK;
    return r;
}

static void trace_bind(int landing, struct trace_request *r)
{
    if (landing >= 0 && tracing) trace_landing[landing] = r;
}

void tb_trace_consume(unsigned landing, unsigned stage)
{
    if (tracing) trace_stamp(trace_landing[landing], (enum trace_event)(USE_LO + stage));
}

/* CPU phase spans include nested waits, callbacks and work. */
void tb_token_phase(unsigned kind, unsigned index, bool end)
{
    if (!tracing || phase_lost) return;
    if (phase_count == PHASE_CAP || (end &&
        (trace_phases[phase_count].kind != kind || trace_phases[phase_count].index != index))) {
        ++phase_lost;
        return;
    }
    if (end) {
        trace_phases[phase_count++].hi = tick();
    } else {
        trace_phases[phase_count].kind = kind;
        trace_phases[phase_count].index = index;
        trace_phases[phase_count].lo = tick();
    }
}

static bool trace_complete(void)
{
    if (!trace_lo || trace_hi < trace_lo || trace_lost || phase_lost || !trace_count ||
        phase_count != 26)
        return false;
    for (unsigned i = 0; i < trace_count; ++i) {
        const struct trace_request *r = &trace_records[i];
        if (r->rail == SDK) {
            if ((r->mask & ((1u << SDK_LO) | (1u << SDK_HI))) != 0xc00u ||
                r->pi_result || r->time[SDK_LO] < trace_lo ||
                r->time[SDK_HI] < r->time[SDK_LO] || r->time[SDK_HI] > trace_hi)
                return false;
        } else {
            if (r->mask != 0x3ffu || r->pi_result != 1 || r->status & 0xc0000000u ||
                r->time[SD_LO] < trace_lo || r->time[LAST_USE] > trace_hi)
                return false;
            for (unsigned e = 1; e <= LAST_USE; ++e)
                if (r->time[e] < r->time[e - 1]) return false;
        }
    }
    return true;
}
