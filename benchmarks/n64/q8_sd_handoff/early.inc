typedef struct {
    uint32_t early_lo, stage_lo, stage_hi, post_lo, post_hi, join_hi, switch_lo, switch_hi;
    unsigned router_head, observed, polls, kept;
    bool ready;
    span observation[EARLY_JOBS + 2];
    unsigned poll_index[EARLY_JOBS + 2];
    pi_schedule pi;
} handoff_receipt;

static unsigned landing_poison;
static _Alignas(16) uint8_t landing_guard[SECTOR_BYTES];

static uint32_t early_lba(unsigned slot)
{
    return bundles[0].lba - early_offsets[0] + early_offsets[slot];
}

static unsigned early_cart(unsigned slot)
{
    return EARLY_CART + slot * PI_PAGE;
}

static bool read_landing_oracles(uint8_t *pages)
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return false;
    bool ok = true;
    for (unsigned i = 0; ok && i < EARLY_JOBS; ++i) {
        UINT got;
        ok = f_lseek(&file, early_offsets[i] * SECTOR_BYTES) == FR_OK &&
             f_read(&file, pages + i * PI_PAGE, PI_PAGE, &got) == FR_OK && got == PI_PAGE;
    }
    return f_close(&file) == FR_OK && ok;
}

enum { LANDING_STRIPE = 65536, LANDING_SECTORS = LANDING_STRIPE / SECTOR_BYTES };

static bool choose_landing_poison(const uint8_t *pages, const uint8_t *a)
{
    for (unsigned from = 1; from + LANDING_SECTORS <= EXTENT_SECTORS; ++from) {
        bool different = true;
        for (unsigned s = 0; s < EARLY_JOBS * EARLY_SECTORS && different; ++s)
            different = memcmp(pages + s * SECTOR_BYTES,
                               a + (from + s % LANDING_SECTORS) * SECTOR_BYTES, SECTOR_BYTES) != 0;
        if (different) {
            landing_poison = from;
            return true;
        }
    }
    return false;
}

static bool landing_check(const char *name, bool prefill)
{
    uint8_t *pages = malloc(EARLY_JOBS * PI_PAGE);
    uint8_t *allocation = malloc_uncached_aligned(2048, 2048 + LANDING_STRIPE + 16);
    if (!pages || !allocation) {
        free(pages);
        if (allocation)
            free_uncached(allocation);
        return false;
    }
    uint8_t *slab = allocation + 2048;
    span time;
    bool poison = prefill || handoff_mode == COLD;
    /* The accepted scratch prefill leaves A in its reusable oracle.
     * At post-check the ordinary arithmetic verifier will read A/B again. */
    const uint8_t *a = bundles[0].oracle;
    bool ok = read_landing_oracles(pages) && (!prefill || choose_landing_poison(pages, a));
    if (ok && prefill)
        ok = dma(UncachedAddr(landing_guard), ROM_PI + EARLY_CART - SECTOR_BYTES,
                 SECTOR_BYTES, true, false, &time);
    for (unsigned i = 0; ok && i < EARLY_JOBS; ++i) {
        unsigned bad = 0, guard = 0;
        for (unsigned off = 0; ok && off < PI_PAGE; off += LANDING_STRIPE) {
            const unsigned addr = ROM_PI + early_cart(i) + off;
            const uint8_t *want = poison ? a + landing_poison * SECTOR_BYTES : pages + i * PI_PAGE + off;
            if (prefill) {
                disable_interrupts();
                ok = prefill_fw_wait() && cart_write(FW_ARG0, early_lba(0) + landing_poison) &&
                     cart_write(FW_ARG1, 0) && cart_write(FW_STATUS, 'I') && prefill_fw_wait() &&
                     cart_write(FW_ARG0, addr) && cart_write(FW_ARG1, LANDING_SECTORS) &&
                     cart_write(FW_STATUS, 's') && prefill_fw_wait();
                enable_interrupts();
            }
            set_guards(slab, LANDING_STRIPE);
            for (unsigned j = 0; j < LANDING_STRIPE; ++j)
                slab[j] = want[j] ^ 0xffu;
            ok = ok && dma(slab, addr, LANDING_STRIPE, true, false, &time);
            if (ok) {
                for (unsigned j = 0; j < LANDING_STRIPE; ++j)
                    bad += slab[j] != want[j];
                guard += guard_errors(slab, LANDING_STRIPE);
            }
        }
        ok &= !bad && !guard;
        debugf("SDOV,HANDOFF_LANDING,case=%s,phase=%s,slot=%u,cart=0x%08x,bytes=%u,"
               "expect=%s,bad=%u,guard=%u,ok=%d\n",
               name, prefill ? "pre" : "post", i, early_cart(i), PI_PAGE,
               poison ? "poison" : "file", bad, guard, ok);
    }
    if (ok && !prefill) {
        ok = dma(slab, ROM_PI + EARLY_CART - SECTOR_BYTES, SECTOR_BYTES, true, false, &time);
        unsigned bad = 0;
        const uint8_t *saved = UncachedAddr(landing_guard);
        if (ok)
            for (unsigned i = 0; i < SECTOR_BYTES; ++i)
                bad += slab[i] != saved[i];
        ok &= !bad;
        debugf("SDOV,HANDOFF_GUARD,case=%s,cart=0x%08x,bytes=%u,bad=%u,ok=%d\n",
               name, EARLY_CART - SECTOR_BYTES, SECTOR_BYTES, bad, ok);
    }
    free_uncached(allocation);
    free(pages);
    return ok;
}

static bool handoff_observe(handoff_receipt *h)
{
    uint32_t raw = 0;
    span time = {.start = stamp()};
    bool ok = cart_read(SL_CTL, &raw);
    time.end = stamp();
    time.status = raw;
    const unsigned head = (raw >> 16) & 63u;
    ok = ok && (raw & LIST_ON) && !(raw & LIST_ERROR) &&
         (raw & 63u) == EARLY_JOBS && head >= h->observed && head <= EARLY_JOBS;
    if (!h->polls)
        h->router_head = head;
    bool drained = ok && head == EARLY_JOBS && !(raw & LIST_BUSY);
    if (!h->polls || head > h->observed || drained || !ok) {
        if (h->kept < sizeof(h->observation) / sizeof(h->observation[0])) {
            h->poll_index[h->kept] = h->polls;
            h->observation[h->kept++] = time;
        }
    }
    ++h->polls;
    if (ok)
        h->observed = head;
    h->ready = drained;
    return ok;
}

static bool handoff_begin(handoff_receipt *h)
{
    h->early_lo = stamp();
    if (early_jobs()) {
        span transfer;
        volatile uint32_t *words = UncachedAddr(ring);
        h->stage_lo = stamp();
        for (unsigned i = 0; i < EARLY_JOBS; ++i) {
            words[4*i] = extent_dat_command(EARLY_SECTORS);
            words[4*i+1] = early_cart(i);
            words[4*i+2] = PI_PAGE;
            words[4*i+3] = early_lba(i);
        }
        MEMORY_BARRIER();
        if (!dma(words, SL_RING, EARLY_JOBS * 16, false, false, &transfer))
            return false;
        h->stage_hi = stamp();
        h->post_lo = stamp();
        bool posted = cart_write(SL_TAIL, EARLY_JOBS);
        h->post_hi = stamp();
        if (!posted)
            return false;
    } else {
        h->post_lo = h->post_hi = stamp();
    }
    if (!select_timing(true) || !pi_demand(&h->pi, h->post_hi))
        return false;
    if (early_jobs()) {
        do {
            if (!handoff_observe(h))
                return false;
            if (h->ready)
                break;
            if ((uint32_t)(stamp() - h->post_hi) >= TICKS_FROM_MS(1000))
                return false;
            wait_ticks(TICKS_FROM_US(50));
        } while (true);
    }
    h->join_hi = stamp();
    h->switch_lo = stamp();
    hot_ready = handoff_mode == HIT && h->ready;
    h->switch_hi = stamp();
    return !early_jobs() || h->ready;
}

static bool handoff_report(const char *name, const handoff_receipt *h, const case_result *r, bool ok)
{
    unsigned end_head = h->observed;
    for (unsigned i = 0; i < r->used; ++i)
        if (events[i].kind == HEAD)
            end_head = events[i].offset;
    debugf("SDOV,HANDOFF_TIMING,case=%s,early_lo=%lu,stage_lo=%lu,stage_hi=%lu,post_lo=%lu,post_hi=%lu,"
           "first_done=%lu,second_lo=%lu,second_done=%lu,router_lo=%lu,router_head=%u,join_hi=%lu,"
           "switch_lo=%lu,switch_hi=%lu,demand_lo=%lu,demand_hi=%lu,end_head=%u,ok=%d\n",
           name, (unsigned long)h->early_lo, (unsigned long)h->stage_lo, (unsigned long)h->stage_hi,
           (unsigned long)h->post_lo, (unsigned long)h->post_hi, (unsigned long)h->pi.first_done,
           (unsigned long)h->pi.second_lo, (unsigned long)h->pi.second_done,
           (unsigned long)h->pi.observe_lo, h->router_head, (unsigned long)h->join_hi,
           (unsigned long)h->switch_lo, (unsigned long)h->switch_hi, (unsigned long)r->start,
           (unsigned long)r->end, end_head, ok);
    debugf("SDOV,HANDOFF_POLLS,case=%s,total=%u,retained=%u,head=%u\n",
           name, h->polls, h->kept, h->observed);
    for (unsigned i = 0; i < h->kept; ++i) {
        span t = h->observation[i];
        debugf("SDOV,HANDOFF_POLL,case=%s,index=%u,lo=%lu,hi=%lu,status=0x%08lx,head=%u\n",
               name, h->poll_index[i], (unsigned long)t.start, (unsigned long)t.end,
               (unsigned long)t.status, (unsigned)((t.status >> 16) & 63u));
    }
    for (unsigned i = 0; i < r->used; ++i) {
        const event *e = &events[i];
        if (e->kind == PUB)
            debugf("SDOV,HANDOFF_DEMAND,case=%s,first=%u,jobs=%u,stage_lo=%lu,encode_hi=%lu,stage_hi=%lu,"
                   "post_lo=%lu,post_hi=%lu\n", name, e->first, e->n,
                   (unsigned long)e->time.start, (unsigned long)e->look_launch.start,
                   (unsigned long)e->look_launch.end, (unsigned long)e->look_join.start,
                   (unsigned long)e->time.end);
        if ((e->kind == PI_EXPERT || e->kind == PI_LOOKAHEAD) &&
            e->offset >= EARLY_CART && e->offset < EARLY_END) {
            const unsigned slot = (e->offset - EARLY_CART) / PI_PAGE;
            const unsigned logical = slot / 2 * PI_PAGE + (e->offset - EARLY_CART) % PI_PAGE;
            debugf("SDOV,HANDOFF_ROUTE,case=%s,band=%u,part=%u,slot=%u,logical=%u,cart=0x%08x,"
                   "bytes=%u,ready_head=%u\n",
                   name, e->first, e->part, slot, logical, e->offset, e->n, h->observed);
        }
    }
    return report_early_pi(name, &h->pi);
}
