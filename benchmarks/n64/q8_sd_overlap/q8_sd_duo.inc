/* One SD list and two separately guarded expert destinations. */
typedef struct {
    uint8_t *oracle, *ram;
    uint32_t lba;
} duo_bundle;

static duo_bundle bundles[DUO_BUNDLES];

static const char *duo_prepare(void)
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return "file_open";
    const char *reason = "extent";
    const FATFS *fs = file.obj.fs;
    const unsigned csize = fs->csize;
    const uint32_t first = file.obj.sclust;
    if (!csize || first < 2 || f_size(&file) < DUO_BUNDLES * SD_BYTES)
        goto finish;
#if FF_MAX_SS != FF_MIN_SS
    if (fs->ssize != SECTOR_BYTES)
        goto finish;
#else
    _Static_assert(FF_MAX_SS == SECTOR_BYTES, "SD extent requires 512-byte sectors");
#endif
    const unsigned cluster_bytes = csize * SECTOR_BYTES;
    const unsigned clusters = (DUO_BUNDLES * SD_BYTES + cluster_bytes - 1) / cluster_bytes;
    const uint64_t lba = (uint64_t)fs->database + (uint64_t)(first - 2) * csize;
    if ((uint64_t)first + clusters > fs->n_fatent || lba + DUO_BUNDLES * EXTENT_SECTORS > (1ull << 32))
        goto finish;
    for (unsigned i = 0; i < clusters; ++i) {
        uint8_t sample;
        UINT got;
        if (f_lseek(&file, i * cluster_bytes) != FR_OK ||
            f_read(&file, &sample, 1, &got) != FR_OK || got != 1 || file.clust != first + i)
            goto finish;
    }
    reason = "oracle_read";
    for (unsigned i = 0; i < DUO_BUNDLES; ++i) {
        UINT got;
        if (f_lseek(&file, duo_window[i]) != FR_OK ||
            f_read(&file, bundles[i].oracle, SD_BYTES, &got) != FR_OK || got != SD_BYTES)
            goto finish;
        bundles[i].lba = lba + duo_window[i] / SECTOR_BYTES;
    }
    reason = NULL;
finish:
    if (f_close(&file) != FR_OK)
        reason = "file_close";
    return reason;
}

static bool duo_allocate(void)
{
    for (unsigned i = 0; i < DUO_BUNDLES; ++i) {
        bundles[i].oracle = malloc_uncached_aligned(16, SD_BYTES);
        uint8_t *base = malloc_uncached_aligned(4096, SD_BYTES + 4096 + 16);
        if (!bundles[i].oracle || !base)
            return false;
        bundles[i].ram = base + 4096;
    }
    return true;
}

typedef struct {
    case_result common;
    uint32_t a_end;
    unsigned dispatch_band, dispatch_head, pi, calls, bands;
} duo_result;

static bool duo_run(duo_result *d, duo_policy policy)
{
    case_result *r = &d->common;
    unsigned sent = DUO_JOBS, observed = 0;
    r->start = stamp();
    if (!publish(r, bundles[0].lba, 0, DUO_JOBS, 0))
        return false;

    for (unsigned b = 0; b < DUO_BUNDLES; ++b) {
        const duo_bundle *bundle = &bundles[b];
        unsigned band = 0, part = 0, offset = 0, end = band_size(0);
        while (band < BANDS) {
            if (stamp() - r->start >= TICKS_FROM_MS(2500))
                return false;
            if (sent == DUO_JOBS && duo_ready(policy, observed, b * BANDS + band)) {
                d->dispatch_band = b * BANDS + band;
                d->dispatch_head = observed;
                if (!publish(r, bundles[1].lba, DUO_JOBS, DUO_JOBS, 1))
                    return false;
                sent = DUO_BUNDLES * DUO_JOBS;
            }
            unsigned fence = b * DUO_JOBS + extent_job_fence(active_extent, end);
            if (observed < fence) {
                wait_ticks(TICKS_FROM_US(50));
                if (observed >= sent || !poll(r, &observed, sent))
                    return false;
                continue;
            }
            unsigned index = b * BANDS + band;
            if (offset != end) {
                const unsigned cart = duo_cart[b] + offset;
                const unsigned bytes = burst_size(cart, end - offset);
                event e = {.kind = PI_EXPERT, .first = index, .part = part++,
                           .offset = cart, .n = bytes};
                if (!dma(bundle->ram + offset, ROM_PI + cart, bytes, true, true, &e.time) ||
                    !add_event(r, e))
                    return false;
                ++d->pi;
                offset += bytes;
                if (observed < sent && !poll(r, &observed, sent))
                    return false;
                if (offset != end)
                    continue;
            }
            const unsigned bytes = band_size(band), blocks = rsp_blocks(band);
            const unsigned start = end - bytes;
            const uint8_t *cached = CachedAddr(bundle->ram + start);
            ++band;
            part = 0;
            if (band < BANDS)
                end += band_size(band);
            bool lookahead = band < BANDS &&
                observed >= b * DUO_JOBS + extent_job_fence(active_extent, end);
            event look;
            if (lookahead) {
                unsigned cart = duo_cart[b] + offset;
                look = (event){.kind = PI_LOOKAHEAD, .first = index + 1,
                               .offset = cart, .n = burst_size(cart, end - offset)};
                if (!launch_expert_lookahead(&look, bundle->ram + offset))
                    return false;
            }
            event e = {.kind = RSP_CONSUME, .first = index, .offset = start, .n = bytes};
            e.time.start = stamp();
            data_cache_hit_invalidate((void *)cached, bytes);
            int winner = rsp_consume_clear(cached, blocks, rsp_logits[index]);
            e.time.end = stamp();
            e.part = winner + 1;
            r->end = e.time.end;
            bool consumed = add_event(r, e) && winner >= 0;
            if (lookahead) {
                bool joined = join_expert_lookahead(&look);
                if (!add_event(r, look) || !joined)
                    return false;
                ++d->pi;
                offset += look.n;
                ++part;
            }
            if (!consumed)
                return false;
            ++d->bands;
            d->calls += blocks;
            if (index == BANDS - 1)
                d->a_end = r->end;
            if (observed < sent && !poll(r, &observed, sent))
                return false;
        }
    }
    return observed == DUO_BUNDLES * DUO_JOBS;
}

static bool duo_measure(const char *name, duo_policy policy)
{
    duo_result d = {0};
    case_result *r = &d.common;
    disable_interrupts();
    uint32_t fast;
    fast_armed = true;
    bool ok = cart_write(FAST_CTL, 0x53430006u) &&
              cart_read(FAST_CTL, &fast) && fast >> 16 == 0x5b06 &&
              open_empty_list() && duo_run(&d, policy);
    if (!ok)
        r->end = stamp();
    bool clean = stop_and_disarm();
    if (!clean)
        recovery_disarm();
    enable_interrupts();

    unsigned sd_bad[DUO_BUNDLES] = {0}, guard_bad[DUO_BUNDLES] = {0}, fp_bad = 0;
    memset(rsp_bad, 0, sizeof(rsp_bad));
    if (ok) {
        for (unsigned b = 0; b < DUO_BUNDLES; ++b) {
            const duo_bundle *bundle = &bundles[b];
            for (unsigned i = 0; i < SD_BYTES; ++i)
                sd_bad[b] += bundle->oracle[i] != bundle->ram[i];
            guard_bad[b] = guard_errors(bundle->ram, SD_BYTES);
        }
        for (unsigned i = 0; i < r->used; ++i) {
            const event *e = &events[i];
            if (e->kind != RSP_CONSUME)
                continue;
            rsp_bad[e->first] = rsp_compare(bundles[e->first / BANDS].oracle + e->offset,
                                           rsp_blocks(e->first % BANDS), rsp_logits[e->first],
                                           (int)e->part - 1, false);
            fp_bad += rsp_bad[e->first];
        }
    }
    unsigned bytes_bad = sd_bad[0] + sd_bad[1] + guard_bad[0] + guard_bad[1];
    bool disarmed = clean && !list_active && !fast_armed && !timing_tuned;
    unsigned errors = !ok + !disarmed + (bytes_bad != 0) + (fp_bad != 0) +
                      (d.bands != DUO_BANDS || d.pi != 74 || d.calls != 1152);
    static const char *const policies[] = {"drain", "head", "early"};
    debugf("SDOV,CASE,case=%s,bg=0,full=0,look=1,start=%lu\n", name, (unsigned long)r->start);
    report_events(r, name, 0);
    debugf("SDOV,DUO,case=%s,policy=%s,dispatch_band=%u,dispatch_head=%u,a_end=%lu,"
           "bands=%u,pi=%u,calls=%u,a_bad=%u,b_bad=%u,a_guard=%u,b_guard=%u\n",
           name, policies[policy], d.dispatch_band, d.dispatch_head, (unsigned long)d.a_end,
           d.bands, d.pi, d.calls, sd_bad[0], sd_bad[1], guard_bad[0], guard_bad[1]);
    debugf("SDOV,CASE_END,case=%s,bg=0,end=%lu,issue=%lu,observe=%lu,total=%lu,polls=%u,"
           "sd_bad=%u,pi_bad=0,disarmed=%d,overflow=%d,errors=%u,rsp_bad=%u\n",
           name, (unsigned long)r->end, (unsigned long)r->issue, (unsigned long)r->observe,
           (unsigned long)(r->end - r->start), r->polls, bytes_bad, disarmed, r->overflow, errors, fp_bad);
    return errors == 0;
}

static unsigned duo_suite(unsigned *cases)
{
    static const char *const names[] = {"drain0", "head1", "early2", "early3", "head4", "drain5"};
    static const duo_policy order[] = {DUO_DRAIN, DUO_HEAD, DUO_EARLY, DUO_EARLY, DUO_HEAD, DUO_DRAIN};
    int source[DUO_BUNDLES];
    for (unsigned i = 0; i < DUO_BUNDLES; ++i) {
        const duo_bundle *b = &bundles[i];
        debugf("SDOV,FILE,bundle=%c,lba=%lu,sectors=2448,offset=%u,cart=0x%08x,contiguous=1,block=1\n",
               'a' + i, (unsigned long)b->lba, duo_window[i] / SECTOR_BYTES, duo_cart[i]);
        source[i] = prefill_source(b->oracle);
        if (source[i] < 0) {
            debugf("SDOV,PREFILL_ERROR,bundle=%c,reason=no_distinct_source\n", 'a' + i);
            return 1;
        }
    }
    unsigned equal = 0;
    for (unsigned i = 0; i < SD_BYTES; i += SECTOR_BYTES)
        equal += !memcmp(bundles[0].oracle + i, bundles[1].oracle + i, SECTOR_BYTES);
    debugf("SDOV,DUO_ORACLE,equal_sectors=%u,sectors=2448\n", equal);
    data_cache_hit_writeback_invalidate(ring, sizeof(ring));
    prepare_rsp_consumer();
    active_extent = &extent_plans[HYBRID_PLAN];
    debugf("SDOV,EXTENT,kind=hybrid,jobs=%u\n", active_extent->jobs);
    for (unsigned i = 0; i < sizeof(order) / sizeof(order[0]); ++i) {
        for (unsigned j = 0; j < DUO_BUNDLES; ++j) {
            duo_bundle *b = &bundles[j];
            if (!prefill_scratch(names[i], b->lba, source[j], j, b->oracle, b->ram))
                return 1;
            for (unsigned k = 0; k < SD_BYTES; ++k)
                b->ram[k] = b->oracle[k] ^ 0xff;
        }
        ++*cases;
        if (!duo_measure(names[i], order[i]))
            return 1;
    }
    return 0;
}
