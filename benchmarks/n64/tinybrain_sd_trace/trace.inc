enum { TRACE_ARMS = 2, TRACE_CAP = 512 };
enum event {
    SD_LO, SD_HI, SD_RESULT, PI_LO, PI_HI, PI_IDLE, PI_JOIN, USE_LO, USE_HI, LAST_USE, EVENTS
};

static const char *const event_name[EVENTS] = {
    "sd_lo", "sd_hi", "sd_result", "pi_lo", "pi_hi", "pi_idle", "pi_join",
    "use_lo", "use_hi", "last_use"
};
static struct trace_request {
    uint64_t time[EVENTS];
    uint32_t lba, sectors, cart, dram, edge, status;
    unsigned mask;
    int pi_result;
} trace_ring[TRACE_ARMS][TRACE_CAP];

static struct trace_arm {
    uint64_t lo, hi;
    unsigned count, lost, local, matrix, expert;
    int rc;
} trace_arms[TRACE_ARMS];

static struct trace_request *trace_pending_pi, *trace_live_pi, *trace_landing[2];
static unsigned trace_arm;
static bool tracing, trace_serial, trace_match;

static void trace_stamp(struct trace_request *r, enum event e)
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
    struct trace_arm *a = &trace_arms[trace_arm];
    if (a->count == TRACE_CAP) {
        ++a->lost;
        return NULL;
    }
    struct trace_request *r = &trace_ring[trace_arm][a->count++];
    r->lba = lba;
    r->sectors = sectors;
    r->cart = cart;
    r->dram = (uint32_t)((uintptr_t)dst & 0x1fffffffu);
    r->edge = edge;
    return r;
}

static void trace_bind(int landing, struct trace_request *r)
{
    if (landing >= 0 && tracing)
        trace_landing[landing] = r;
}

void tb_trace_consume(unsigned landing, unsigned stage)
{
    if (tracing)
        trace_stamp(trace_landing[landing], (enum event)(USE_LO + stage));
}

static bool trace_validate(void)
{
    if (!trace_match ||
        trace_arms[0].count != trace_arms[1].count)
        return false;
    for (unsigned arm = 0; arm < TRACE_ARMS; ++arm) {
        struct trace_arm *a = &trace_arms[arm];
        if (a->rc || a->lost || !a->count) return false;
        for (unsigned id = 0; id < a->count; ++id) {
            const struct trace_request *r = &trace_ring[arm][id];
            const struct trace_request *other = &trace_ring[0][id];
            if (r->lba != other->lba || r->sectors != other->sectors ||
                r->cart != other->cart || r->dram != other->dram ||
                r->edge != other->edge || r->mask != (1u << EVENTS) - 1 ||
                r->status & 0xc0000000u || r->pi_result != 1 ||
                r->time[SD_LO] < a->lo || r->time[LAST_USE] > a->hi)
                return false;
            for (unsigned e = 1; e < EVENTS; ++e)
                if (r->time[e] < r->time[e - 1]) return false;
            if (arm == 0 && id && r->time[SD_LO] < trace_ring[arm][id-1].time[PI_JOIN])
                return false;
            if (id && r->time[SD_HI] < trace_ring[arm][id-1].time[USE_HI]) {
                if (r->edge == 0) ++a->local;
                if (r->edge == 1) ++a->matrix;
                if (r->edge == 2) ++a->expert;
            }
        }
        if (!arm && (a->local || a->matrix || a->expert)) return false;
    }
    return (trace_arms[1].local || trace_arms[1].matrix) && trace_arms[1].expert;
}
