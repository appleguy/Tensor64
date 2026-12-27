/* Four guarded destinations and a single reusable firmware-read oracle. */
static unsigned chain_source(unsigned ordinal)
{
#ifdef SDOV_CHAIN_DISTINCT
    return ordinal;
#elif defined(SDOV_CHAIN_HOT)
    return 1 - (ordinal & 1);
#else
    return ordinal & 1;
#endif
}

static char chain_label(unsigned ordinal)
{
#ifdef SDOV_CHAIN_DISTINCT
    return 'c' + chain_source(ordinal);
#else
    return 'a' + chain_source(ordinal);
#endif
}

static bool chain_read(FIL *file, unsigned ordinal)
{
    return duo_read_payload(file, duo_window[chain_source(ordinal)], bundles[ordinal].oracle);
}

#ifdef SDOV_CHAIN_ALL_HOT
#include "q8_sd_chain_all_hot.inc"
#endif

#ifdef SDOV_CHAIN_SLOTS
enum { CHAIN_BUFFER_ALIGNMENT = 4096 };

static void chain_free_destinations(unsigned count)
{
    for (unsigned i = 0; i < count; ++i) {
        if (!bundles[i].ram)
            continue;
        free_uncached(bundles[i].ram - CHAIN_BUFFER_ALIGNMENT);
        bundles[i].ram = NULL;
    }
}

static bool chain_allocate_destinations(const char *name, bool slots)
{
    const unsigned count = slots ? CHAIN_SLOTS : DUO_BUNDLES;
    const unsigned bytes = slots ? CHAIN_SLOT_BYTES : SD_BYTES;
    for (unsigned i = 0; i < count; ++i) {
        uint8_t *base = malloc_uncached_aligned(CHAIN_BUFFER_ALIGNMENT,
                                               CHAIN_BUFFER_ALIGNMENT + bytes + 16);
        if (!base) {
            chain_free_destinations(i);
            return false;
        }
        bundles[i].ram = base + CHAIN_BUFFER_ALIGNMENT;
    }
    debugf("SDOV,CHAIN_BUFFERS,case=%s,mode=%s,count=%u,bytes=%u,total=%u,oracle=%u\n",
           name, slots ? "slots" : "full", count, bytes, count * bytes, SD_BYTES);
    for (unsigned i = 0; i < count; ++i)
        debugf("SDOV,CHAIN_BUFFER,case=%s,index=%u,ram=0x%08lx,bytes=%u\n",
               name, i, (unsigned long)(uintptr_t)bundles[i].ram, bytes);
    return true;
}

#ifndef SDOV_CHAIN_ALL_HOT
static bool chain_prefill_slots(const char *name, unsigned sector)
{
    /* Preserve the same independently read back cart prefill in both arms.
     * Its scratch is released before the first measured stamp. */
    uint8_t *scratch = malloc_uncached_aligned(CHAIN_BUFFER_ALIGNMENT,
                                              CHAIN_BUFFER_ALIGNMENT + SD_BYTES + 16);
    if (!scratch)
        return false;
#ifdef SDOV_CHAIN_HOT
    const unsigned ordinal = 1;
#else
    const unsigned ordinal = 0;
#endif
    const uint8_t *oracle = bundles[ordinal].oracle;
    bool ok = prefill_scratch(name, bundles[ordinal].lba, sector, 0, oracle,
                              scratch + CHAIN_BUFFER_ALIGNMENT);
    free_uncached(scratch);
    if (ok)
        for (unsigned i = 0; i < CHAIN_SLOTS; ++i)
            duo_poison_destination(bundles[i].ram, oracle + chain_band_begin(i), CHAIN_SLOT_BYTES);
    return ok;
}
#endif
#endif

#ifdef SDOV_CHAIN_HOT
static bool chain_hot_check(const char *name, bool load)
{
    /* The file reference and the direct cart readback use separate buffers. */
    FIL file;
    bool ok = f_open(&file, "Tensor64 N1.z64", FA_READ) == FR_OK;
    if (ok) {
        ok = chain_read(&file, 0);
        ok = (f_close(&file) == FR_OK) && ok;
    }
    uint8_t *scratch = malloc_uncached_aligned(16, PREFILL_SECTORS * SECTOR_BYTES + 32);
    uint8_t *buffer = scratch ? scratch + 16 : NULL;
    unsigned bytes_bad = 0, guard_bad = 0;
    const uint32_t lba = bundles[0].lba;
    ok = ok && buffer && !list_active && !fast_armed && select_timing(false);
    for (unsigned sector = 0; ok && sector < EXTENT_SECTORS; sector += PREFILL_SECTORS) {
        unsigned n = EXTENT_SECTORS - sector;
        if (n > PREFILL_SECTORS)
            n = PREFILL_SECTORS;
        const unsigned offset = sector * SECTOR_BYTES, bytes = n * SECTOR_BYTES;
        const unsigned cart = ROM_PI + CHAIN_HOT_CART + offset;
        const uint8_t *oracle = bundles[0].oracle + offset;
        const unsigned page_room = PI_PAGE - (cart % PI_PAGE);
        if (bytes > page_room) {
            ok = false;
            break;
        }
        duo_poison_destination(buffer, oracle, bytes);
        disable_interrupts();
        if (load)
            ok = prefill_fw_wait() && cart_write(FW_ARG0, lba + sector) &&
                 cart_write(FW_ARG1, 0) && cart_write(FW_STATUS, 'I') && prefill_fw_wait() &&
                 cart_write(FW_ARG0, cart) && cart_write(FW_ARG1, n) &&
                 cart_write(FW_STATUS, 's') && prefill_fw_wait();
        span transfer;
        ok = ok && dma(buffer, cart, bytes, true, false, &transfer);
        enable_interrupts();
        if (!ok)
            break;
        for (unsigned i = 0; i < bytes; ++i)
            bytes_bad += buffer[i] != oracle[i];
        guard_bad += guard_errors(buffer, bytes);
    }
    if (scratch)
        free_uncached(scratch);
    ok = ok && !bytes_bad && !guard_bad;
    debugf("SDOV,HOT_CHECK,case=%s,phase=%s,ordinal=0,source=b,lba=%lu,cart=0x%08x,"
           "sectors=%u,bytes_bad=%u,guard_bad=%u,ok=%d\n",
           name, load ? "before" : "after", (unsigned long)lba, CHAIN_HOT_CART,
           EXTENT_SECTORS, bytes_bad, guard_bad, ok);
    return ok;
}
#endif

#ifndef SDOV_CHAIN_ALL_HOT
static bool chain_prefill(const char *name
#ifdef SDOV_CHAIN_SLOTS
                          , bool slots
#endif
                          )
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return false;
#ifdef SDOV_CHAIN_HOT
    assert(slots);
    bool ok = chain_read(&file, 1);
    ok = (f_close(&file) == FR_OK) && ok;
    if (!ok)
        return false;
    int sector = prefill_source(bundles[1].oracle);
    return sector >= 0 && chain_prefill_slots(name, sector) && chain_hot_check(name, true);
#else
    bool ok = true;
#ifdef SDOV_CHAIN_SLOTS
    if (!slots)
#endif
    {
        ok = chain_read(&file, 1);
    }
    if (ok
#ifdef SDOV_CHAIN_SLOTS
        && !slots
#endif
        ) {
        duo_poison_destination(bundles[1].ram, bundles[1].oracle, SD_BYTES);
        duo_poison_destination(bundles[3].ram, bundles[1].oracle, SD_BYTES);
    }
    if (ok)
        ok = chain_read(&file, 0);
    bool closed = f_close(&file) == FR_OK;
    if (!ok || !closed)
        return false;
    int sector = prefill_source(bundles[0].oracle);
    if (sector < 0)
        return false;
#ifdef SDOV_CHAIN_SLOTS
    if (slots)
        return chain_prefill_slots(name, sector);
#endif
    if (!prefill_scratch(name, bundles[0].lba, sector, 0, bundles[0].oracle, bundles[0].ram))
        return false;
    duo_poison_destination(bundles[0].ram, bundles[0].oracle, SD_BYTES);
    duo_poison_destination(bundles[2].ram, bundles[0].oracle, SD_BYTES);
    return true;
#endif
}
#endif

typedef struct {
    uint8_t winners[DUO_BUNDLES][BANDS];
    bool seen;
} chain_reference;

typedef struct {
    uint32_t end;
    unsigned bytes_bad, guard_bad, fp_bad, repeat_bad;
} chain_check;

#ifdef SDOV_CHAIN_SLOTS
typedef struct {
    unsigned retained_bad, tail_bad, guard_bad;
} chain_slot_check;

static void chain_validate_slots(const uint8_t *oracle, chain_slot_check checks[CHAIN_SLOTS])
{
    for (unsigned slot = 0; slot < CHAIN_SLOTS; ++slot) {
        const uint8_t *ram = bundles[slot].ram;
        const unsigned last_band = BANDS - CHAIN_SLOTS + slot;
        const unsigned last_wide = GATE_BANDS - CHAIN_SLOTS + slot;
        const unsigned prefix = chain_band_begin(last_band);
        const unsigned tail = chain_band_begin(last_wide);
        for (unsigned i = 0; i < DOWN_BYTES; ++i)
            checks[slot].retained_bad += ram[i] != oracle[prefix + i];
        for (unsigned i = DOWN_BYTES; i < CHAIN_SLOT_BYTES; ++i)
            checks[slot].tail_bad += ram[i] != oracle[tail + i];
        checks[slot].guard_bad = guard_errors(ram, CHAIN_SLOT_BYTES);
    }
}

static unsigned chain_report_destinations(const case_result *r, const char *name, bool slots)
{
    unsigned errors = 0;
#ifdef SDOV_CHAIN_ALL_HOT
    unsigned lookahead = 0;
#endif
    for (unsigned i = 0; i < r->used; ++i) {
        const event *e = &events[i];
        if (e->kind != PI_EXPERT && e->kind != PI_LOOKAHEAD && e->kind != RSP_CONSUME)
            continue;
        const bool rsp = e->kind == RSP_CONSUME;
        const unsigned bundle = e->first / BANDS, band = e->first % BANDS;
#ifdef SDOV_CHAIN_ALL_HOT
        if (e->kind == PI_LOOKAHEAD) {
            ++lookahead;
            errors += band == 0;
        }
#endif
        const unsigned start = chain_band_begin(band);
        const unsigned cart =
#ifdef SDOV_CHAIN_ALL_HOT
            chain_all_hot_cart(bundle);
#elif defined(SDOV_CHAIN_HOT)
            bundle ? CART_SCRATCH : CHAIN_HOT_CART;
#else
            CART_SCRATCH;
#endif
        const unsigned relative = rsp ? 0 : e->offset - cart - start;
        const uint8_t *expected = slots ? bundles[chain_slot(e->first)].ram : bundles[bundle].ram + start;
        const unsigned bytes = band_size(band);
        errors += relative > bytes || e->n > bytes - relative ||
                  (relative <= bytes && e->ram != expected + relative);
        debugf("SDOV,CHAIN_DEST,case=%s,kind=%s,band=%u,part=%u,ram=0x%08lx,bytes=%u\n",
               name, rsp ? "rsp" : "pi", e->first, rsp ? 0 : e->part,
               (unsigned long)(uintptr_t)e->ram, e->n);
    }
#ifdef SDOV_CHAIN_ALL_HOT
    errors += lookahead != DUO_BUNDLES * (BANDS - 1);
#endif
    return errors;
}
#endif

static bool chain_validate(const case_result *r, unsigned experts, chain_check checks[DUO_BUNDLES],
                           uint8_t winners[DUO_BUNDLES][BANDS], const chain_reference *repeat
#ifdef SDOV_CHAIN_SLOTS
                           , bool slots, chain_slot_check slot_checks[CHAIN_SLOTS]
#endif
                           )
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return false;
    bool ok = true;
#ifdef SDOV_CHAIN_DISTINCT
    const unsigned sources = DUO_BUNDLES;
#else
    const unsigned sources = 2;
#endif
    for (unsigned source = 0; source < sources && source < experts; ++source) {
        if (!chain_read(&file, source)) {
            ok = false;
            break;
        }
        const uint8_t *oracle = bundles[source].oracle;
        for (unsigned b = source; b < experts; b += sources) {
            chain_check *check = &checks[b];
            const unsigned first = b * BANDS;
#ifdef SDOV_CHAIN_SLOTS
            if (!slots)
#endif
            {
                const uint8_t *ram = bundles[b].ram;
                for (unsigned i = 0; i < SD_BYTES; ++i)
                    check->bytes_bad += oracle[i] != ram[i];
                check->guard_bad = guard_errors(ram, SD_BYTES);
            }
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
                if (b != source)
                    check->repeat_bad += winner != winners[source][band] ||
                                         memcmp(logits, rsp_logits[source * BANDS + band],
                                                sizeof(rsp_logits[0])) != 0;
                ++verified;
                check->end = e->time.end;
            }
            ok &= verified == BANDS;
        }
#ifdef SDOV_CHAIN_SLOTS
        if (slots && source == (experts - 1) % sources)
            chain_validate_slots(oracle, slot_checks);
#endif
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

static bool chain_measure(const char *name, unsigned experts, bool chain, chain_reference *repeat
#ifdef SDOV_CHAIN_WATCH
                          , bool record
#endif
#ifdef SDOV_CHAIN_SLOTS
                          , bool slots
#endif
#ifdef SDOV_CHAIN_TILE
                          , bool overlap
#endif
#ifdef SDOV_CHAIN_RESIDENT
                          , bool resident
#endif
#ifdef SDOV_CHAIN_HOT
                          , bool early
#endif
#ifdef SDOV_CHAIN_PROBE
                          , chain_probe_policy probe_policy
#endif
                          )
{
    duo_result d = {.chain = chain, .gated = true, .look = true};
#ifdef SDOV_CHAIN_HOT
    d.early = early;
#endif
#ifdef SDOV_CHAIN_PROBE
    d.probe_policy = probe_policy;
    memset(chain_probes, 0, sizeof(chain_probes));
#endif
#ifdef SDOV_CHAIN_WATCH
    d.record = record;
#endif
#ifdef SDOV_CHAIN_SLOTS
    d.slots = slots;
#endif
#ifdef SDOV_CHAIN_TILE
    rsp_tile_overlap = overlap;
    rsp_tiles = (rsp_tile_counts){0};
#endif
    case_result *r = &d.common;
    disable_interrupts();
#ifdef SDOV_CHAIN_RESIDENT
    const uint32_t kernel_lo = stamp();
    rsp_chain_select_kernel(resident);
    const uint32_t kernel_hi = stamp();
#endif
    uint32_t fast;
    fast_armed = true;
    bool ok = cart_write(FAST_CTL, 0x53430006u) &&
              cart_read(FAST_CTL, &fast) && fast >> 16 == 0x5b06 &&
#ifdef SDOV_CHAIN_ALL_HOT
              !list_active && select_timing(true);
#else
              open_empty_list();
#endif
#ifdef SDOV_CHAIN_WATCH
    ok = ok && chain_watch_open(&d);
#endif
    ok = ok && duo_run(&d, DUO_SINGLE, bundles, experts);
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
#ifdef SDOV_CHAIN_HOT
    bool hot_ok = ok && disarmed && chain_hot_check(name, false);
#endif
#ifdef SDOV_CHAIN_SLOTS
    chain_slot_check slot_checks[CHAIN_SLOTS] = {0};
    bool verified = ok && disarmed && chain_validate(r, experts, checks, winners, repeat, slots, slot_checks);
#else
    bool verified = ok && disarmed && chain_validate(r, experts, checks, winners, repeat);
#endif
    unsigned bytes_bad = 0, fp_bad = 0, repeat_bad = 0;
#ifdef SDOV_CHAIN_RESIDENT
    bool preload_ok = kernel_hi != kernel_lo;
    debugf("SDOV,CHAIN_KERNEL,case=%s,mode=%s,lo=%lu,hi=%lu,total=%lu\n", name,
           resident ? "resident" : "tile", (unsigned long)kernel_lo,
           (unsigned long)kernel_hi, (unsigned long)(kernel_hi - kernel_lo));
#endif
#ifdef SDOV_CHAIN_TILE
    const bool tiles_ok = rsp_tile_complete(d.bands, d.calls, overlap);
    debugf("SDOV,CHAIN_TILE,case=%s,mode=%s,launches=%u,reads=%u,early=%u,fills=%u,drains=%u,ok=%d\n",
           name, overlap ? "tile" : "serial", rsp_tiles.launches, rsp_tiles.reads,
           rsp_tiles.early, rsp_tiles.fills, rsp_tiles.drains, tiles_ok);
#endif
    debugf("SDOV,CASE,case=%s,bg=0,full=0,look=1,start=%lu\n", name, (unsigned long)r->start);
    report_events(r, name, 0);
#ifdef SDOV_CHAIN_RESIDENT
    if (resident)
        for (unsigned b = 0; b < experts; ++b) {
            const span *base = &d.base_preload[b], *down = &d.down_preload[b];
            preload_ok &= base->end != base->start && down->end != down->start;
            debugf("SDOV,CHAIN_ACT,case=%s,ordinal=%u,kind=base,lo=%lu,hi=%lu,bytes=%u\n",
                   name, b, (unsigned long)base->start, (unsigned long)base->end,
                   RSP_CHAIN_BASE_BYTES);
            debugf("SDOV,CHAIN_ACT,case=%s,ordinal=%u,kind=down,lo=%lu,hi=%lu,bytes=%u\n",
                   name, b, (unsigned long)down->start, (unsigned long)down->end,
                   RSP_CHAIN_DOWN_BYTES);
        }
#endif
#ifdef SDOV_CHAIN_PROBE
    static const char *const result_name[] = {"off", "busy", "miss", "hit", "error"};
    for (unsigned b = 0; b < experts * BANDS; ++b) {
        const chain_probe_record *p = &chain_probes[b];
        if (!p->tile)
            continue;
        debugf("SDOV,CHAIN_PROBE,case=%s,from=%u,to=%u,tile=%u,required=%u,sent=%u,head0=%u,head1=%u,"
               "status=0x%08lx,result=%s,lo=%lu,hi=%lu,head_lo=%lu,head_hi=%lu,"
               "launch_lo=%lu,len=%lu,launch_hi=%lu\n",
               name, b, b + 1, p->tile, p->required, p->sent, p->head0, p->head1,
               (unsigned long)p->status, result_name[p->result], (unsigned long)p->lo,
               (unsigned long)p->hi, (unsigned long)p->head_lo, (unsigned long)p->head_hi,
               (unsigned long)p->launch_lo, (unsigned long)p->len, (unsigned long)p->launch_hi);
    }
#endif
#ifdef SDOV_CHAIN_SLOTS
    const unsigned dest_bad = chain_report_destinations(r, name, slots);
#else
    const unsigned dest_bad = 0;
#endif
#ifdef SDOV_CHAIN_ALL_HOT
    for (unsigned b = 0; b < experts; ++b)
        debugf("SDOV,CHAIN_HOT_END,case=%s,ordinal=%u,source=%c,cart=0x%08x,end=%lu\n",
               name, b, chain_label(b), chain_all_hot_cart(b), (unsigned long)checks[b].end);
#endif
    for (unsigned i = 0; i < d.releases; ++i) {
        const chain_release *rel = &d.release[i];
        debugf("SDOV,CHAIN_RELEASE,case=%s,first=%u,jobs=%u,band=%u,head=%u,ack=%u\n",
               name, rel->first, rel->jobs, rel->band, rel->head, rel->ack);
    }
    for (unsigned b = 0; b < experts; ++b) {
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
               name, b, chain_label(b), GATED_ROWS, u.gate_nonzero, u.up_nonzero, u.cutoff_negative,
               u.gated_nonzero, u.code_nonzero, u.scale_nonzero, u.cutoff_with_up);
        debugf("SDOV,CHAIN_EXPERT,case=%s,ordinal=%u,source=%c,end=%lu,bytes_bad=%u,guard_bad=%u,"
               "rsp_bad=%u,winners=%s,repeat_bad=%u\n", name, b, chain_label(b),
               (unsigned long)check->end, check->bytes_bad, check->guard_bad,
               check->fp_bad, encoded, check->repeat_bad);
    }
#ifdef SDOV_CHAIN_SLOTS
    if (slots && verified)
        for (unsigned slot = 0; slot < CHAIN_SLOTS; ++slot) {
            const chain_slot_check *check = &slot_checks[slot];
            bytes_bad += check->retained_bad + check->tail_bad + check->guard_bad;
            debugf("SDOV,SLOT_CHECK,case=%s,slot=%u,band=%u,tail_band=%u,retained_bad=%u,tail_bad=%u,guard_bad=%u\n",
                   name, slot, experts * BANDS - CHAIN_SLOTS + slot,
                   (experts - 1) * BANDS + GATE_BANDS - CHAIN_SLOTS + slot,
                   check->retained_bad, check->tail_bad, check->guard_bad);
        }
#endif
    const unsigned expect_releases =
#ifdef SDOV_CHAIN_ALL_HOT
        0;
#elif defined(SDOV_CHAIN_HOT)
        2 * (DUO_BUNDLES - 1) - 1;
#else
        2 * experts - (chain ? 1 : 2);
#endif
    unsigned errors = !ok + !disarmed + !verified + (bytes_bad != 0) + (fp_bad != 0) + (dest_bad != 0) +
                      (repeat_bad != 0) + r->overflow +
                      (d.bands != experts * BANDS || d.pi != experts * 37 || d.calls != experts * 576 ||
                       d.releases != expect_releases);
#ifdef SDOV_CHAIN_ALL_HOT
    errors += !(disarmed && chain_all_hot_check(name, HOT_AFTER)) ||
              r->issue || r->observe || r->polls || !verified ||
              checks[experts - 1].end != r->end;
#endif
#ifdef SDOV_CHAIN_HOT
    errors += !hot_ok + (d.hot_pi != 37);
    debugf("SDOV,CHAIN_HOT,case=%s,mode=%s,hot_start=%lu,hot_end=%lu,cold_start=%lu,cold_end=%lu,"
           "post_band=%u,post_lo=%lu,post_hi=%lu,hot_pi=%u,cold_pi=%u\n", name,
           early ? "early" : "serial", (unsigned long)r->start, (unsigned long)d.a_end,
           (unsigned long)d.cold_start, (unsigned long)r->end, d.release[0].band,
           (unsigned long)d.first_post.start, (unsigned long)d.first_post.end, d.hot_pi, d.pi - d.hot_pi);
#endif
#ifdef SDOV_CHAIN_WATCH
    errors += !fast_ok + !trace_ok;
#endif
#ifdef SDOV_CHAIN_TILE
    errors += !tiles_ok;
#endif
#ifdef SDOV_CHAIN_RESIDENT
    errors += !preload_ok;
#endif
    if (!errors && !repeat->seen) {
        memcpy(repeat->winners, winners, sizeof(winners));
        repeat->seen = true;
    }
    debugf("SDOV,CASE_END,case=%s,bg=0,end=%lu,issue=%lu,observe=%lu,total=%lu,polls=%u,"
           "sd_bad=%u,pi_bad=%u,disarmed=%d,overflow=%d,errors=%u,rsp_bad=%u\n",
           name, (unsigned long)r->end, (unsigned long)r->issue, (unsigned long)r->observe,
           (unsigned long)(r->end - r->start), r->polls, bytes_bad, dest_bad, disarmed,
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
#ifdef SDOV_CHAIN_LENGTH
        "len1_0", "len2_1", "len3_2", "len4_3", "len4_4", "len3_5", "len2_6", "len1_7",
#elif defined(SDOV_CHAIN_PROBE)
        "off0", "one1", "all2", "all3", "one4", "off5",
#elif defined(SDOV_CHAIN_HOT)
        "serial0", "early1", "early2", "serial3",
#elif defined(SDOV_CHAIN_RESIDENT)
        "tile0", "resident1", "resident2", "tile3",
#ifdef SDOV_CHAIN_WATCH
        "tile4", "resident5", "resident6", "tile7",
#endif
#elif defined(SDOV_CHAIN_BALANCE)
        "h0", "c1", "s2", "s3", "c4", "h5",
        "c6", "s7", "h8", "h9", "s10", "c11",
        "s12", "h13", "c14", "c15", "h16", "s17",
#elif defined(SDOV_CHAIN_DISTINCT)
        "k144_0", "k160_1", "k160_2", "k144_3",
#elif defined(SDOV_CHAIN_PHASE)
        "k144_0", "k160_1", "k176_2", "k204_3", "k204_4", "k176_5", "k160_6", "k144_7",
#elif defined(SDOV_CHAIN_PARTITION)
        "hybrid0", "compact1", "aligned2", "aligned3", "compact4", "hybrid5",
#elif defined(SDOV_CHAIN_TILE)
        "serial0", "tile1", "tile2", "serial3",
#elif defined(SDOV_CHAIN_SLOTS)
        "full0", "slots1", "slots2", "full3",
#else
        "pair0", "chain1", "chain2", "pair3",
#endif
#if defined(SDOV_CHAIN_WATCH) && !defined(SDOV_CHAIN_PARTITION)
#ifdef SDOV_CHAIN_TILE
        "serial4", "tile5", "tile6", "serial7",
#else
        "pair4", "chain5", "chain6", "pair7",
#endif
#endif
    };
#ifdef SDOV_CHAIN_PARTITION
    _Static_assert(sizeof(names) / sizeof(names[0]) == sizeof(chain_partition_arms) / sizeof(chain_partition_arms[0]),
                   "every partition arm needs a case name");
#endif
#ifdef SDOV_CHAIN_PROBE
    _Static_assert(sizeof(names) / sizeof(names[0]) == sizeof(chain_probe_arms) / sizeof(chain_probe_arms[0]),
                   "every probe policy needs a case name");
#endif
#ifdef SDOV_CHAIN_LENGTH
    chain_reference repeat[DUO_BUNDLES] = {0};
    _Static_assert(sizeof(names) / sizeof(names[0]) == sizeof(chain_lengths) / sizeof(chain_lengths[0]),
                   "every chain length arm needs a label");
#else
    chain_reference repeat = {0};
#endif
    for (unsigned b = 0; b < DUO_BUNDLES; ++b)
        debugf("SDOV,FILE,bundle=%c,lba=%lu,sectors=2448,offset=%u,cart=0x%08x,contiguous=1,block=1\n",
#ifdef SDOV_CHAIN_DISTINCT
               chain_label(b),
#else
               'a' + b,
#endif
               (unsigned long)bundles[b].lba, duo_window[chain_source(b)] / SECTOR_BYTES,
#ifdef SDOV_CHAIN_ALL_HOT
               chain_all_hot_cart(b)
#elif defined(SDOV_CHAIN_HOT)
               b ? CART_SCRATCH : CHAIN_HOT_CART
#else
               CART_SCRATCH
#endif
               );
#ifdef SDOV_CHAIN_ALL_HOT
    prepare_rsp_consumer();
#elif defined(SDOV_CHAIN_DISTINCT)
    for (unsigned to = 1; to < DUO_BUNDLES; ++to) {
        for (unsigned k = 0; k < CHAIN_PARTITION_PLANS; ++k) {
            const extent_plan *plan = &extent_plans[CHAIN_PARTITION_BASE + k];
            for (unsigned job = 0; job < plan->jobs; ++job) {
                const unsigned first = extent_sector(plan, job);
                const unsigned sectors = extent_sector(plan, job + 1) - first;
                const unsigned equal = partition_equal[to - 1][k][job];
                debugf("SDOV,SLICE_ORACLE,from=%c,to=%c,kind=%s,job=%u,first=%u,sectors=%u,"
                       "equal=%u,different=%u\n", chain_label(to - 1), chain_label(to), plan->name,
                       to * plan->jobs + job, first, sectors, equal, sectors - equal);
            }
        }
    }
#elif defined(SDOV_CHAIN_PARTITION)
    for (unsigned k = 0; k < CHAIN_PARTITION_PLANS; ++k) {
        const extent_plan *plan = &extent_plans[CHAIN_PARTITION_BASE + k];
        for (unsigned job = 0; job < plan->jobs; ++job) {
            const unsigned first = extent_sector(plan, job);
            const unsigned sectors = extent_sector(plan, job + 1) - first;
            const unsigned equal = partition_equal[k][job];
            debugf("SDOV,SLICE_ORACLE,kind=%s,job=%u,first=%u,sectors=%u,equal=%u,different=%u\n",
                   plan->name, plan->jobs + job, first, sectors, equal, sectors - equal);
        }
    }
#else
    for (unsigned job = 0; job < DUO_JOBS; ++job) {
        unsigned first = hybrid_prefix[job], sectors = hybrid_prefix[job + 1] - first;
        debugf("SDOV,SLICE_ORACLE,job=%u,first=%u,sectors=%u,equal=%u,different=%u\n",
               DUO_JOBS + job, first, sectors, slice_equal[job], sectors - slice_equal[job]);
    }
#endif
#ifndef SDOV_CHAIN_ALL_HOT
    data_cache_hit_writeback_invalidate(ring, sizeof(ring));
    prepare_rsp_consumer();
#endif
#if !defined(SDOV_CHAIN_PARTITION) && !defined(SDOV_CHAIN_ALL_HOT)
    active_extent = &extent_plans[HYBRID_PLAN];
    debugf("SDOV,EXTENT,kind=hybrid,jobs=%u\n", active_extent->jobs);
#endif
    for (unsigned b = 0; b < DUO_BUNDLES; ++b)
        debugf("SDOV,CHAIN_LAYOUT,ordinal=%u,ram=0x%08lx,code=0x%08lx,scale=0x%08lx\n",
               b, (unsigned long)(uintptr_t)bundles[b].ram,
               (unsigned long)(uintptr_t)rsp_down[b].codes,
               (unsigned long)(uintptr_t)rsp_down[b].scales);
#ifdef SDOV_CHAIN_ALL_HOT
    if (!chain_all_hot_check("stage", HOT_LOAD))
        return 1;
#endif
    for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
#ifdef SDOV_CHAIN_LENGTH
        const unsigned experts = chain_lengths[i];
        chain_reference *reference = &repeat[experts - 1];
        debugf("SDOV,CHAIN_LENGTH,case=%s,experts=%u,jobs=%u,bands=%u,pi=%u,calls=%u\n",
               names[i], experts, experts * DUO_JOBS, experts * BANDS, experts * 37, experts * 576);
#else
        const unsigned experts = DUO_BUNDLES;
        chain_reference *reference = &repeat;
#endif
#ifdef SDOV_CHAIN_PARTITION
        const unsigned plan = chain_partition_arms[i];
        active_extent = &extent_plans[plan];
        const unsigned jobs = active_extent->jobs;
#ifdef SDOV_CHAIN_BALANCE
        static const char *const parts[] = {"102+8x256+230+68", "144+8x256+256", "160+8x256+240"};
#endif
        debugf("SDOV,EXTENT,kind=%s,jobs=%u\n", active_extent->name, jobs);
        debugf(
#ifdef SDOV_CHAIN_BALANCE
               "SDOV,CHAIN_BALANCE,case=%s,kind=%s,block=%u,parts=%s,"
#elif defined(SDOV_CHAIN_PHASE)
               "SDOV,CHAIN_PHASE,case=%s,kind=%s,k=%u,tail=%u,"
#else
               "SDOV,CHAIN_PARTITION,case=%s,kind=%s,"
#endif
               "jobs=%u,total_jobs=%u,head=%u,prefix_jobs=6,"
               "prefix_sectors=%u,tail_jobs=%u\n",
               names[i], active_extent->name,
#ifdef SDOV_CHAIN_BALANCE
               i / BALANCE_BLOCK_CASES, parts[plan - CHAIN_PARTITION_BASE],
#elif defined(SDOV_CHAIN_PHASE)
               extent_sector(active_extent, 1), EXTENT_SECTORS - extent_sector(active_extent, jobs - 1),
#endif
               jobs, experts * jobs, jobs - 2,
               extent_sector(active_extent, SLICE_PREFIX_JOBS), jobs - SLICE_PREFIX_JOBS);
#endif
#ifdef SDOV_CHAIN_SLOTS
#if defined(SDOV_CHAIN_LENGTH) || defined(SDOV_CHAIN_TILE)
        const bool slots = true;
#else
        const bool slots = i == 1 || i == 2;
#endif
        if (!chain_allocate_destinations(names[i], slots)) {
            debugf("SDOV,CHAIN_BUFFER_ERROR,case=%s,reason=rdram_allocation\n", names[i]);
            return 1;
        }
        const unsigned count = slots ? CHAIN_SLOTS : DUO_BUNDLES;
#ifdef SDOV_CHAIN_ALL_HOT
        if (!chain_all_hot_check(names[i], HOT_BEFORE)) {
            chain_free_destinations(count);
            return 1;
        }
#else
        if (!chain_prefill(names[i], slots)) {
            chain_free_destinations(count);
#endif
#else
        if (!chain_prefill(names[i])) {
#endif
#ifndef SDOV_CHAIN_ALL_HOT
            debugf("SDOV,PREFILL_ERROR,case=%s,bundle=%c,reason=chain_prefill\n", names[i],
#ifdef SDOV_CHAIN_DISTINCT
                   chain_label(0)
#else
                   'a'
#endif
                   );
            return 1;
        }
#endif
        ++*cases;
#ifdef SDOV_CHAIN_SLOTS
        bool ok = chain_measure(names[i], experts, true, reference,
#if defined(SDOV_CHAIN_PARTITION) && defined(SDOV_CHAIN_WATCH) && !defined(SDOV_CHAIN_RESIDENT)
                                true,
#elif defined(SDOV_CHAIN_WATCH)
                                gated_look_record(i),
#endif
                                slots
#if defined(SDOV_CHAIN_RESIDENT)
#ifdef SDOV_CHAIN_WATCH
                                , true, gated_look_case(i)
#else
                                , true, i == 1 || i == 2
#endif
#elif defined(SDOV_CHAIN_PARTITION)
                                , true
#elif defined(SDOV_CHAIN_WATCH) && defined(SDOV_CHAIN_TILE)
                                , gated_look_case(i)
#elif defined(SDOV_CHAIN_PROBE)
                                , true, chain_probe_arms[i]
#elif defined(SDOV_CHAIN_HOT)
                                , true, i == 1 || i == 2
#elif defined(SDOV_CHAIN_TILE)
                                , i == 1 || i == 2
#endif
                                );
        chain_free_destinations(count);
#elif defined(SDOV_CHAIN_WATCH)
        bool ok = chain_measure(names[i], experts, gated_look_case(i), reference, gated_look_record(i));
#else
        bool ok = chain_measure(names[i], experts, i == 1 || i == 2, reference);
#endif
        if (!ok)
            return 1;
    }
    return 0;
}
