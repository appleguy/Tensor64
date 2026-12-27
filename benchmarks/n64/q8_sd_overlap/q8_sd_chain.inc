/* Four guarded destinations and a single reusable firmware-read oracle. */
static bool chain_read(FIL *file, unsigned source)
{
    const unsigned offset = duo_window[source];
    duo_bundle ref = bundles[source];
    return duo_read(file, offset, ref.lba - offset / SECTOR_BYTES, &ref);
}

static bool chain_prefill(const char *name)
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return false;
    bool ok = chain_read(&file, 1);
    if (ok) {
        duo_poison_destination(bundles[1].ram, bundles[1].oracle, SD_BYTES);
        duo_poison_destination(bundles[3].ram, bundles[1].oracle, SD_BYTES);
        ok = chain_read(&file, 0);
    }
    bool closed = f_close(&file) == FR_OK;
    if (!ok || !closed)
        return false;
    int sector = prefill_source(bundles[0].oracle);
    if (sector < 0 || !prefill_scratch(name, bundles[0].lba, sector, 0,
                                      bundles[0].oracle, bundles[0].ram))
        return false;
    duo_poison_destination(bundles[0].ram, bundles[0].oracle, SD_BYTES);
    duo_poison_destination(bundles[2].ram, bundles[0].oracle, SD_BYTES);
    return true;
}

typedef struct {
    uint8_t winners[DUO_BUNDLES][BANDS];
    bool seen;
} chain_reference;

typedef struct {
    uint32_t end;
    unsigned bytes_bad, guard_bad, fp_bad, repeat_bad;
} chain_check;

static bool chain_validate(const case_result *r, chain_check checks[DUO_BUNDLES],
                           uint8_t winners[DUO_BUNDLES][BANDS], const chain_reference *repeat)
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return false;
    bool ok = true;
    for (unsigned source = 0; source < 2; ++source) {
        if (!chain_read(&file, source)) {
            ok = false;
            break;
        }
        const uint8_t *oracle = bundles[source].oracle;
        for (unsigned b = source; b < DUO_BUNDLES; b += 2) {
            chain_check *check = &checks[b];
            const unsigned first = b * BANDS;
            const uint8_t *ram = bundles[b].ram;
            for (unsigned i = 0; i < SD_BYTES; ++i)
                check->bytes_bad += oracle[i] != ram[i];
            check->guard_bad = guard_errors(ram, SD_BYTES);
            rsp_gated_reference reference;
            rsp_gate_bad[b] = rsp_gated_check(b, rsp_logits + first, &reference);
            check->fp_bad = rsp_gate_bad[b];
            unsigned verified = 0;
            for (unsigned i = 0; i < r->used; ++i) {
                const event *e = &events[i];
                if (e->kind != RSP_CONSUME || e->first / BANDS != b)
                    continue;
                const unsigned band = e->first - first;
                int winner = (int)e->part - 1;
                if (band != verified || winner < 0 || winner >= RSP_ROWS) {
                    ok = false;
                    break;
                }
                winners[b][band] = winner;
                const float *logits = rsp_logits[e->first];
                if (band < GATE_BANDS)
                    rsp_bad[e->first] = rsp_compare(oracle + e->offset, rsp_blocks(band),
                                                   logits, winner, false);
                else
                    rsp_bad[e->first] = rsp_compare_input(oracle + e->offset, rsp_blocks(band),
                                                         logits, winner, false,
                                                         reference.codes, reference.scales);
                check->fp_bad += rsp_bad[e->first];
                check->repeat_bad += repeat->seen && winner != repeat->winners[b][band];
                if (b >= 2)
                    check->repeat_bad += winner != winners[source][band] ||
                                         memcmp(logits, rsp_logits[source * BANDS + band],
                                                sizeof(rsp_logits[0])) != 0;
                ++verified;
                check->end = e->time.end;
            }
            ok &= verified == BANDS;
        }
    }
    return f_close(&file) == FR_OK && ok;
}

#ifdef SDOV_CHAIN_WATCH
static bool chain_watch_open(duo_result *d)
{
    /* The empty list is armed, but no timed PI or SD work has been submitted. */
    engine_run *w = &d->watch;
    d->open_pi_status = *PI_STATUS;
    if (d->open_pi_status & 7u)
        return false;
    w->setup.start = stamp();
    engine_recording = d->record;
    bool ok = cart_write(ENGINE_TRACE, d->record ? 0x540b0000u : 0x54000000u);
    w->setup.end = stamp();
    if (!ok || !engine_mark(&w->mark[0], OPEN_TAG))
        return false;
    w->vi_in = engine_vi();
    d->opened = true;
    return true;
}
#endif

static bool chain_measure(const char *name, bool chain, chain_reference *repeat
#ifdef SDOV_CHAIN_WATCH
                          , bool record
#endif
                          )
{
    duo_result d = {.chain = chain, .gated = true, .look = true};
#ifdef SDOV_CHAIN_WATCH
    d.record = record;
#endif
    case_result *r = &d.common;
    disable_interrupts();
    uint32_t fast;
    fast_armed = true;
    bool ok = cart_write(FAST_CTL, 0x53430006u) &&
              cart_read(FAST_CTL, &fast) && fast >> 16 == 0x5b06 &&
              open_empty_list();
#ifdef SDOV_CHAIN_WATCH
    ok = ok && chain_watch_open(&d);
#endif
    ok = ok && duo_run(&d, DUO_SINGLE, bundles);
    if (!ok)
        r->end = stamp();
#ifdef SDOV_CHAIN_WATCH
    engine_run *w = &d.watch;
    w->vi_out = engine_vi();
    bool closed = ok && d.opened && engine_mark(&w->mark[1], CLOSE_TAG);
    /* Keep FAST occupancy and snapshot reads beyond the final consumer stamp. */
    uint32_t fast_raw = 0;
    bool fast_ok = closed && cart_read(FAST_CTL, &fast_raw) && fast_raw >> 16 == 0x5b06;
    unsigned min_words = fast_ok ? fast_raw & 31u : 31;
    bool clean = engine_finish(w, record, closed);
    bool trace_ok = !record || (w->stable && w->events >= 2 && !(w->reg & 0x6000));
#else
    bool clean = stop_and_disarm();
    if (!clean)
        recovery_disarm();
#endif
    enable_interrupts();

    chain_check checks[DUO_BUNDLES] = {0};
    uint8_t winners[DUO_BUNDLES][BANDS] = {{0}};
    memset(rsp_bad, 0, sizeof(rsp_bad));
    memset(rsp_gate_bad, 0, sizeof(rsp_gate_bad));
    bool disarmed = clean && !list_active && !fast_armed && !timing_tuned;
    bool verified = ok && disarmed && chain_validate(r, checks, winners, repeat);
    unsigned bytes_bad = 0, fp_bad = 0, repeat_bad = 0;
    debugf("SDOV,CASE,case=%s,bg=0,full=0,look=1,start=%lu\n", name, (unsigned long)r->start);
    report_events(r, name, 0);
    for (unsigned i = 0; i < d.releases; ++i) {
        const chain_release *rel = &d.release[i];
        debugf("SDOV,CHAIN_RELEASE,case=%s,first=%u,jobs=%u,band=%u,head=%u,ack=%u\n",
               name, rel->first, rel->jobs, rel->band, rel->head, rel->ack);
    }
    for (unsigned b = 0; b < DUO_BUNDLES; ++b) {
        const chain_check *check = &checks[b];
        bytes_bad += check->bytes_bad + check->guard_bad;
        fp_bad += check->fp_bad;
        repeat_bad += check->repeat_bad;
        if (!verified)
            continue;
        static const char hex[] = "0123456789abcdef";
        char encoded[2 * BANDS + 1];
        for (unsigned band = 0; band < BANDS; ++band) {
            const uint8_t winner = winners[b][band];
            encoded[2 * band] = hex[winner >> 4];
            encoded[2 * band + 1] = hex[winner & 15];
        }
        encoded[2 * BANDS] = '\0';
        gated_upstream u = rsp_gated_upstream(b, rsp_logits + b * BANDS);
        debugf("SDOV,UPSTREAM,case=%s,ordinal=%u,source=%c,rows=%u,gate_nonzero=%u,up_nonzero=%u,"
               "cutoff_negative=%u,gated_nonzero=%u,code_nonzero=%u,scale_nonzero=%u,cutoff_with_up=%u\n",
               name, b, 'a' + (b & 1), GATED_ROWS, u.gate_nonzero, u.up_nonzero, u.cutoff_negative,
               u.gated_nonzero, u.code_nonzero, u.scale_nonzero, u.cutoff_with_up);
        debugf("SDOV,CHAIN_EXPERT,case=%s,ordinal=%u,source=%c,end=%lu,bytes_bad=%u,guard_bad=%u,"
               "rsp_bad=%u,winners=%s,repeat_bad=%u\n", name, b, 'a' + (b & 1),
               (unsigned long)check->end, check->bytes_bad, check->guard_bad,
               check->fp_bad, encoded, check->repeat_bad);
    }
    unsigned errors = !ok + !disarmed + !verified + (bytes_bad != 0) + (fp_bad != 0) +
                      (repeat_bad != 0) + r->overflow +
                      (d.bands != DUO_BANDS || d.pi != 148 || d.calls != 2304 ||
                       d.releases != (chain ? 7 : 6));
#ifdef SDOV_CHAIN_WATCH
    errors += !fast_ok + !trace_ok;
#endif
    if (!errors && !repeat->seen) {
        memcpy(repeat->winners, winners, sizeof(winners));
        repeat->seen = true;
    }
    debugf("SDOV,CASE_END,case=%s,bg=0,end=%lu,issue=%lu,observe=%lu,total=%lu,polls=%u,"
           "sd_bad=%u,pi_bad=0,disarmed=%d,overflow=%d,errors=%u,rsp_bad=%u\n",
           name, (unsigned long)r->end, (unsigned long)r->issue, (unsigned long)r->observe,
           (unsigned long)(r->end - r->start), r->polls, bytes_bad, disarmed,
           r->overflow, errors, fp_bad);
#ifdef SDOV_CHAIN_WATCH
    debugf("SDOV,CHAIN_WATCH,case=%s,on=%d,band=%u,head=0,sent=0,pi_status=0x%02lx,"
           "vi_in=%u,vi_out=%u,arm_lo=%lu,arm_hi=%lu,reg=0x%04x,stable=%d,clear=%d,"
           "fast_raw=0x%08lx,fast_ok=%d,min_words=%u,sampled=%d\n",
           name, record, CHAIN_WATCH_BAND, (unsigned long)d.open_pi_status,
           w->vi_in, w->vi_out, (unsigned long)w->setup.start, (unsigned long)w->setup.end,
           w->reg, w->stable, clean, (unsigned long)fast_raw, fast_ok, min_words, min_words != 31);
    if (clean)
        engine_dump(name, w, record);
#endif
    return !errors;
}

static unsigned duo_suite(unsigned *cases)
{
    static const char *const names[] = {
        "pair0", "chain1", "chain2", "pair3",
#ifdef SDOV_CHAIN_WATCH
        "pair4", "chain5", "chain6", "pair7",
#endif
    };
    chain_reference repeat = {0};
    for (unsigned b = 0; b < DUO_BUNDLES; ++b)
        debugf("SDOV,FILE,bundle=%c,lba=%lu,sectors=2448,offset=%u,cart=0x%08x,contiguous=1,block=1\n",
               'a' + b, (unsigned long)bundles[b].lba, duo_window[b & 1] / SECTOR_BYTES, CART_SCRATCH);
    for (unsigned job = 0; job < DUO_JOBS; ++job) {
        unsigned first = hybrid_prefix[job], sectors = hybrid_prefix[job + 1] - first;
        debugf("SDOV,SLICE_ORACLE,job=%u,first=%u,sectors=%u,equal=%u,different=%u\n",
               DUO_JOBS + job, first, sectors, slice_equal[job], sectors - slice_equal[job]);
    }
    data_cache_hit_writeback_invalidate(ring, sizeof(ring));
    prepare_rsp_consumer();
    active_extent = &extent_plans[HYBRID_PLAN];
    debugf("SDOV,EXTENT,kind=hybrid,jobs=%u\n", active_extent->jobs);
    for (unsigned b = 0; b < DUO_BUNDLES; ++b)
        debugf("SDOV,CHAIN_LAYOUT,ordinal=%u,ram=0x%08lx,code=0x%08lx,scale=0x%08lx\n",
               b, (unsigned long)(uintptr_t)bundles[b].ram,
               (unsigned long)(uintptr_t)rsp_down[b].codes,
               (unsigned long)(uintptr_t)rsp_down[b].scales);
    for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        if (!chain_prefill(names[i])) {
            debugf("SDOV,PREFILL_ERROR,case=%s,bundle=a,reason=chain_prefill\n", names[i]);
            return 1;
        }
        ++*cases;
#ifdef SDOV_CHAIN_WATCH
        bool ok = chain_measure(names[i], gated_look_case(i), &repeat, gated_look_record(i));
#else
        bool ok = chain_measure(names[i], i == 1 || i == 2, &repeat);
#endif
        if (!ok)
            return 1;
    }
    return 0;
}
