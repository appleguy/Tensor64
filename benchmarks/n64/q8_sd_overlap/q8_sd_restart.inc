/* Type 5 descriptor restart sweep with one publication and no payload PI. */
_Static_assert(CART_SCRATCH % PI_PAGE == 0 && PI_PAGE % PI_LIMIT == 0,
               "stock payload verification bursts must stay inside PI pages");

static bool restart_stage(uint32_t lba, unsigned setting, unsigned jobs)
{
    volatile uint32_t *words = UncachedAddr(ring);
    for (unsigned job = 0; job < jobs; ++job) {
        const unsigned sector = restart_sector(setting, job);
        const unsigned sectors = restart_sector(setting, job + 1) - sector;
        words[job * 4 + 0] = extent_dat_command(sectors);
        words[job * 4 + 1] = CART_SCRATCH + sector * SECTOR_BYTES;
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

static bool restart_readback(void)
{
    for (unsigned offset = 0; offset < SD_BYTES; offset += PI_LIMIT) {
        const unsigned remaining = SD_BYTES - offset;
        const unsigned size = remaining < PI_LIMIT ? remaining : PI_LIMIT;
        span transfer;
        disable_interrupts();
        const bool read = dma(expert + offset, ROM_PI + CART_SCRATCH + offset,
                              size, true, false, &transfer);
        enable_interrupts();
        if (!read)
            return false;
    }
    return true;
}

static bool restart_case(const char *name, unsigned source, uint32_t lba,
                         unsigned arm, unsigned setting, unsigned prefill)
{
#ifndef SDOV_PHASE
    (void)arm;
#endif
    if (!prefill_scratch(name, lba, prefill))
        return false;
    const unsigned jobs = restart_job_count(setting);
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
        staged = restart_stage(lba, setting, jobs);
        stage.end = stamp();
    }
    const bool started = staged && engine_start(&r, true);
    const bool complete = started && restart_issue(&r, jobs, &end);
    const bool marked = complete && engine_mark(&r.mark[1], CLOSE_TAG);
    r.vi_out = engine_vi();
    const bool clear = engine_finish(&r, true, marked);
    enable_interrupts();

    const bool trace_ok = clear && r.stable && r.events >= 2 && !(r.reg & 0x6000);
    const bool readback = trace_ok && restart_readback();
    unsigned bytes_bad = 0;
    if (readback)
        for (unsigned i = 0; i < SD_BYTES; ++i)
            bytes_bad += expert[i] != oracle[i];
    const unsigned guard_bad = guard_errors(expert, SD_BYTES);
    const bool ok = readback && !bytes_bad && !guard_bad;
    debugf(
#ifdef SDOV_PHASE
           "SDOV,PHASE,case=%s,source=%c,arm=%u,k=%u,tail=%u,jobs=%u,"
#else
           "SDOV,RESTART,case=%s,source=%c,unit=%u,jobs=%u,"
#endif
           "setup_lo=%lu,setup_hi=%lu,stage_lo=%lu,stage_hi=%lu,post_lo=%lu,post_hi=%lu,"
           "end=%lu,polls=%u,vi_in=%u,vi_out=%u,reg=0x%04x,"
           "stable=%d,clear=%d,complete=%d,trace_ok=%d,readback=%d,bytes_bad=%u,guard_bad=%u,ok=%d\n",
           name, 'a' + source,
#ifdef SDOV_PHASE
           arm, setting, PHASE_EDGES_SECTORS - setting,
#else
           setting,
#endif
           jobs, (unsigned long)r.setup.start,
           (unsigned long)r.setup.end, (unsigned long)stage.start, (unsigned long)stage.end,
           (unsigned long)r.submit.start, (unsigned long)r.submit.end, (unsigned long)end,
           r.polls, r.vi_in, r.vi_out, r.reg, r.stable, clear, complete, trace_ok, readback,
           bytes_bad, guard_bad, ok);
    if (trace_ok)
        engine_dump(name, &r, true);
    return ok;
}

static unsigned restart_suite(unsigned *cases)
{
    data_cache_hit_writeback_invalidate(ring, sizeof(ring));
    data_cache_hit_writeback_invalidate(engine_words, sizeof(engine_words));
    for (unsigned source = 0; source < sizeof(restart_offset) / sizeof(restart_offset[0]); ++source) {
        const unsigned offset = restart_offset[source];
        uint32_t lba = 0;
        const char *reason = prepare_oracle(&lba, offset);
        const int prefill = reason ? -1 : prefill_source(oracle);
        if (prefill < 0) {
            debugf(
#ifdef SDOV_PHASE
                   "SDOV,PHASE_ERROR,source=%c,reason=%s\n",
#else
                   "SDOV,RESTART_ERROR,source=%c,reason=%s\n",
#endif
                   'a' + source,
                   reason ? reason : "no_distinct_source");
            return 1;
        }
        debugf("SDOV,FILE,bundle=%c,lba=%lu,sectors=%u,offset=%u,cart=0x%08x,contiguous=1,block=1\n",
               'a' + source, (unsigned long)lba, EXTENT_SECTORS, offset / SECTOR_BYTES, CART_SCRATCH);
        for (unsigned arm = 0; arm < RESTART_ARMS; ++arm) {
            const unsigned setting = restart_arm_setting(arm);
            char name[12];
            snprintf(name, sizeof(name), "%c%u_%u", 'a' + source, setting, arm);
            if (!restart_case(name, source, lba, arm, setting, (unsigned)prefill))
                return 1;
            ++*cases;
        }
    }
    return 0;
}
