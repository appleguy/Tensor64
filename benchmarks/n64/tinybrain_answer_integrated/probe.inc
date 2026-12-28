/* Host test only. Addresses are normalized to avoid leaking ASLR into the trace. */
static const char *probe_run_name;
static unsigned probe_seq, probe_band, probe_next_band, probe_count, probe_demand;
static struct probe_request {
    uint32_t lba, sectors;
    const void *dst;
    bool live;
} probe_requests[1024];

static const char *probe_space(const void *ptr, unsigned *offset)
{
    const uintptr_t p = (uintptr_t)ptr;
    const struct {
        const void *base;
        size_t size;
        const char *name;
    } spans[] = {
        {buffer, sizeof buffer, "band0"},
        {band_extra.data, sizeof band_extra.data, "band1"},
        {disk.partial, sizeof disk.partial, "partial"},
        {disk.bounce, sizeof disk.bounce, "bounce"},
    };
    for (size_t i = 0; i < sizeof spans / sizeof spans[0]; ++i) {
        const uintptr_t base = (uintptr_t)spans[i].base;
        if (p >= base && p - base < spans[i].size) {
            *offset = p - base;
            return spans[i].name;
        }
    }
    *offset = 0;
    return p ? "other" : "none";
}

static void probe_start(const char *name)
{
    assert(!probe_run_name);
    probe_run_name = name;
    probe_seq = probe_band = probe_next_band = probe_count = probe_demand = 0;
    printf("TBI_PROBE_RUN,%s\n", name);
}

static unsigned probe_request_id(uint32_t lba, uint32_t sectors, const void *dst)
{
    if (!probe_run_name)
        return 0;
    for (unsigned i = 0; i < probe_count; ++i) {
        const struct probe_request *q = &probe_requests[i];
        if (q->live && q->lba == lba && q->sectors == sectors && q->dst == dst)
            return i + 1;
    }
    assert(probe_count < sizeof probe_requests / sizeof probe_requests[0]);
    probe_requests[probe_count++] = (struct probe_request){lba, sectors, dst, true};
    return probe_count;
}

static void probe_event(const char *kind, unsigned request)
{
    printf("TBI_PROBE,%u,%s,%u,%u", probe_seq++, kind, request, probe_band);
}

static void probe_request_event(const char *event, unsigned id)
{
    if (id) {
        probe_event(event, id);
        putchar('\n');
    }
}

static void probe_source(unsigned id, const char *source, uint32_t cart)
{
    if (id) {
        probe_event("source", id);
        printf(",%s,%u\n", source, cart);
    }
}

static void probe_callback(uint32_t lba, uint32_t sectors, void *dst, bool direct)
{
    probe_demand = probe_request_id(lba, sectors, dst);
    if (probe_demand) {
        unsigned offset;
        const char *space = probe_space(dst, &offset);
        probe_event("callback_begin", probe_demand);
        printf(",%u,%u,%s,%u,%u\n", lba - BASE, sectors, space, offset, direct);
    }
}

static void probe_callback_end(int rc)
{
    if (probe_demand) {
        assert(!rc);
        probe_request_event("callback_ready", probe_demand);
        probe_requests[probe_demand - 1].live = false;
        probe_demand = 0;
    }
}

static void probe_band_begin(uint32_t matrix, int type, int row, int rows,
                             uint32_t offset, unsigned span, const void *dst)
{
    if (probe_run_name) {
        unsigned address;
        const char *space = probe_space(dst, &address);
        probe_band = ++probe_next_band;
        probe_event("band_begin", 0);
        printf(",%u,%d,%d,%d,%u,%u,%s,%u\n", matrix, type, row, rows, offset, span,
               space, address);
    }
}

static void probe_reader(const char *event)
{
    if (probe_band) {
        probe_event(event, 0);
        putchar('\n');
        if (strcmp(event, "band_end") == 0)
            probe_band = 0;
    }
}

static void probe_carry(uint32_t sector, const void *dst, const void *src)
{
    if (probe_band) {
        unsigned to, from;
        const char *to_space = probe_space(dst, &to), *from_space = probe_space(src, &from);
        probe_event("carry", 0);
        printf(",%u,%s,%u,%s,%u,%u\n", sector, to_space, to, from_space, from, SECTOR);
    }
}

static void probe_checkpoint(bool terminal, bool paired)
{
    if (probe_run_name) {
        probe_event("checkpoint", 0);
        printf(",%u,%u\n", terminal, paired);
    }
}

static void probe_end(void)
{
    for (unsigned i = 0; i < probe_count; ++i)
        assert(!probe_requests[i].live);
    assert(!probe_band && !probe_demand);
    probe_run_name = NULL;
}

static void probe_sd_confirmed(unsigned id, uint32_t status)
{
    if (id) {
        probe_event("sd_confirmed", id);
        printf(",%u\n", status);
    }
}

static void probe_pi_issue(unsigned id, uint32_t cart, const void *dst, unsigned bytes)
{
    if (id) {
        unsigned offset;
        const char *space = probe_space(dst, &offset);
        probe_event("pi_issue", id);
        printf(",%u,%s,%u,%u\n", cart, space, offset, bytes);
    }
}
