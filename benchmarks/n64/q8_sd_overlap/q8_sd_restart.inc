/* Type 5 descriptor restart sweep with one publication and no payload PI. */
_Static_assert(CART_SCRATCH % PI_PAGE == 0 && PI_PAGE % PI_LIMIT == 0,
               "stock payload verification bursts must stay inside PI pages");

static bool restart_stage(uint32_t lba, unsigned cart, unsigned setting, unsigned cut, unsigned jobs)
{
    volatile uint32_t *words = UncachedAddr(ring);
    for (unsigned job = 0; job < jobs; ++job) {
        const unsigned sector = restart_sector(setting, cut, job);
        const unsigned sectors = restart_sector(setting, cut, job + 1) - sector;
        words[job * 4 + 0] = extent_dat_command(sectors);
        words[job * 4 + 1] = cart + sector * SECTOR_BYTES;
        words[job * 4 + 2] = sectors * SECTOR_BYTES;
        words[job * 4 + 3] = lba + sector;
    }
    MEMORY_BARRIER();
    span transfer;
    return dma(words, SL_RING, jobs * 16, false, false, &transfer);
}

static bool restart_issue(engine_run *r, unsigned jobs, uint32_t *end)
{
    r->submit.start = stamp();
    const bool posted = cart_write(SL_TAIL, jobs);
    r->submit.end = stamp();
    if (!posted)
        return false;
    unsigned head = 0;
    while (r->polls < ENGINE_POLLS) {
        engine_poll *poll = &engine_log[r->polls++];
        poll->raw = 0;
        poll->interval.start = stamp();
        const bool read = cart_read(SL_CTL, &poll->raw);
        poll->interval.end = stamp();
        *end = poll->interval.end;
        if (!read || *end - r->submit.start >= TICKS_FROM_MS(100) ||
            !stream_head(poll->raw, head, jobs, &head))
            return false;
        if (head == jobs)
            return true;
        wait_ticks(TICKS_FROM_US(RESTART_POLL_US));
    }
    return false;
}

static bool restart_readback(unsigned cart, unsigned *reads)
{
    for (unsigned offset = 0; offset < SD_BYTES;) {
        const unsigned addr = cart + offset;
        const unsigned size = burst_size(addr, SD_BYTES - offset);
        span transfer;
        disable_interrupts();
        const bool read = dma(expert + offset, ROM_PI + addr, size, true, false, &transfer);
        enable_interrupts();
        if (!read)
            return false;
        offset += size;
        ++*reads;
    }
    return true;
}

static bool restart_case(const char *name, unsigned source, uint32_t lba,
                         unsigned arm, unsigned setting, unsigned cut, unsigned prefill)
{
#ifndef SDOV_PHASE
    (void)arm;
#endif
#ifdef SDOV_PHASE_CROSS
    const unsigned d = phase_cross_arm(arm)[1];
    const unsigned cart = phase_cross_base(setting, d);
    if (!prefill_scratch(name, lba, prefill, cart))
#else
    const unsigned cart = CART_SCRATCH;
    if (!prefill_scratch(name, lba, prefill))
#endif
        return false;
    const unsigned jobs = restart_job_count(setting, cut);
    engine_run r = {0};
    span stage = {0};
    uint32_t end = 0;
    disable_interrupts();
    r.setup.start = stamp();
    const bool armed = engine_arm();
    r.setup.end = stamp();
    bool staged = false;
    if (armed) {
        stage.start = stamp();
        staged = restart_stage(lba, cart, setting, cut, jobs);
        stage.end = stamp();
    }
    const bool started = staged && engine_start(&r, true);
    const bool complete = started && restart_issue(&r, jobs, &end);
    const bool marked = complete && engine_mark(&r.mark[1], CLOSE_TAG);
    r.vi_out = engine_vi();
    const bool clear = engine_finish(&r, true, marked);
    enable_interrupts();

    const bool trace_ok = clear && r.stable && r.events >= 2 && !(r.reg & 0x6000);
    unsigned readback_pi = 0;
    const bool readback = trace_ok && restart_readback(cart, &readback_pi);
    unsigned bytes_bad = 0;
    if (readback)
        for (unsigned i = 0; i < SD_BYTES; ++i)
            bytes_bad += expert[i] != oracle[i];
    const unsigned guard_bad = guard_errors(expert, SD_BYTES);
    const bool ok = readback && !bytes_bad && !guard_bad;
    debugf(
#ifdef SDOV_PHASE_CROSS
           "SDOV,PHASE_CROSS,case=%s,source=%c,arm=%u,k=%u,d=%u,tail=%u,jobs=%u,"
           "stage_base=0x%08x,stage_end=0x%08x,center_lba=%lu,center_cart=0x%08x,"
#elif defined(SDOV_PHASE_SPLIT)
           "SDOV,PHASE_SPLIT,case=%s,source=%c,arm=%u,k=%u,cut=%u,tail=%u,jobs=%u,"
#elif defined(SDOV_PHASE)
           "SDOV,PHASE,case=%s,source=%c,arm=%u,k=%u,tail=%u,jobs=%u,"
#else
           "SDOV,RESTART,case=%s,source=%c,unit=%u,jobs=%u,"
#endif
           "setup_lo=%lu,setup_hi=%lu,stage_lo=%lu,stage_hi=%lu,post_lo=%lu,post_hi=%lu,"
           "end=%lu,polls=%u,vi_in=%u,vi_out=%u,reg=0x%04x,"
           "stable=%d,clear=%d,complete=%d,trace_ok=%d,readback=%d,"
#ifdef SDOV_PHASE_CROSS
           "readback_pi=%u,"
#endif
           "bytes_bad=%u,guard_bad=%u,ok=%d\n",
           name, 'a' + source,
#ifdef SDOV_PHASE_CROSS
           arm, setting, d, PHASE_EDGES_SECTORS - setting, jobs,
           cart, cart + SD_BYTES, (unsigned long)lba + setting, cart + setting * SECTOR_BYTES,
#elif defined(SDOV_PHASE_SPLIT)
           arm, setting, cut, PHASE_EDGES_SECTORS - setting, jobs,
#elif defined(SDOV_PHASE)
           arm, setting, PHASE_EDGES_SECTORS - setting, jobs,
#else
           setting, jobs,
#endif
           (unsigned long)r.setup.start,
           (unsigned long)r.setup.end, (unsigned long)stage.start, (unsigned long)stage.end,
           (unsigned long)r.submit.start, (unsigned long)r.submit.end, (unsigned long)end,
           r.polls, r.vi_in, r.vi_out, r.reg, r.stable, clear, complete, trace_ok, readback,
#ifdef SDOV_PHASE_CROSS
           readback_pi,
#endif
           bytes_bad, guard_bad, ok);
    if (trace_ok)
        engine_dump(name, &r, true);
    return ok;
}

#ifdef SDOV_PHASE_HOLDOUT
static uint32_t restart_lba[RESTART_WINDOWS];

static const char *restart_preflight(void)
{
    for (unsigned source = 0; source < RESTART_WINDOWS; ++source) {
        const char *reason = prepare_oracle(&restart_lba[source], restart_offset[source]);
        if (!reason && prefill_source(oracle) < 0)
            reason = "no_distinct_source";
        if (reason) {
            debugf("SDOV,PHASE_ERROR,source=%c,reason=%s\n", 'a' + source, reason);
            return reason;
        }
    }
    return NULL;
}
#endif

static unsigned restart_suite(unsigned *cases)
{
    data_cache_hit_writeback_invalidate(ring, sizeof(ring));
    data_cache_hit_writeback_invalidate(engine_words, sizeof(engine_words));
    for (unsigned source = 0; source < RESTART_WINDOWS; ++source) {
        const unsigned offset = restart_offset[source];
        uint32_t lba = 0;
        const char *reason = prepare_oracle(&lba, offset);
#ifdef SDOV_PHASE_HOLDOUT
        if (!reason && lba != restart_lba[source])
            reason = "extent_changed";
#endif
        const int prefill = reason ? -1 : prefill_source(oracle);
        if (prefill < 0) {
            debugf(
#ifdef SDOV_PHASE_CROSS
                   "SDOV,PHASE_CROSS_ERROR,source=%c,reason=%s\n",
#elif defined(SDOV_PHASE_SPLIT)
                   "SDOV,PHASE_SPLIT_ERROR,source=%c,reason=%s\n",
#elif defined(SDOV_PHASE)
                   "SDOV,PHASE_ERROR,source=%c,reason=%s\n",
#else
                   "SDOV,RESTART_ERROR,source=%c,reason=%s\n",
#endif
                   'a' + source,
                   reason ? reason : "no_distinct_source");
            return 1;
        }
#ifdef SDOV_PHASE_CROSS
        const unsigned origin = PHASE_CROSS_ORIGIN;
#else
        const unsigned origin = CART_SCRATCH;
#endif
        debugf("SDOV,FILE,bundle=%c,lba=%lu,sectors=%u,offset=%u,cart=0x%08x,contiguous=1,block=1\n",
               'a' + source, (unsigned long)lba, EXTENT_SECTORS, offset / SECTOR_BYTES, origin);
        for (unsigned arm = 0; arm < RESTART_ARMS; ++arm) {
            const unsigned setting = restart_arm_setting(arm);
            const unsigned cut = restart_arm_cut(arm);
            char name[12];
#ifdef SDOV_PHASE_SPLIT
            snprintf(name, sizeof(name), "%c%u_%u_%u", 'a' + source, setting, cut, arm);
#elif defined(SDOV_PHASE_CROSS)
            snprintf(name, sizeof(name), "%c%u_%u_%u", 'a' + source, setting, phase_cross_arm(arm)[1], arm);
#else
            snprintf(name, sizeof(name), "%c%u_%u", 'a' + source, setting, arm);
#endif
            if (!restart_case(name, source, lba, arm, setting, cut, (unsigned)prefill))
                return 1;
            ++*cases;
        }
    }
    return 0;
}
