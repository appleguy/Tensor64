/* One SD list and two separately guarded expert destinations. */
typedef struct {
    uint8_t *oracle, *ram;
    uint32_t lba;
} duo_bundle;

static duo_bundle bundles[DUO_BUNDLES];

static bool duo_read_payload(FIL *file, unsigned offset, uint8_t *oracle)
{
    UINT got;
    return f_lseek(file, offset) == FR_OK &&
           f_read(file, oracle, SD_BYTES, &got) == FR_OK && got == SD_BYTES;
}

#ifndef SDOV_CHAIN_DISTINCT
static bool duo_contiguous(FIL *file, unsigned bytes, unsigned cluster_bytes)
{
    const uint32_t first = file->obj.sclust;
    const unsigned clusters = (bytes + cluster_bytes - 1) / cluster_bytes;
    if (f_size(file) < bytes || (uint64_t)first + clusters > file->obj.fs->n_fatent)
        return false;
    for (unsigned i = 0; i < clusters; ++i) {
        uint8_t sample;
        UINT got;
        if (f_lseek(file, i * cluster_bytes) != FR_OK ||
            f_read(file, &sample, 1, &got) != FR_OK || got != 1 || file->clust != first + i)
            return false;
    }
    return true;
}

static bool duo_read(FIL *file, unsigned offset, uint64_t lba, duo_bundle *bundle)
{
    if (!duo_read_payload(file, offset, bundle->oracle))
        return false;
    bundle->lba = lba + offset / SECTOR_BYTES;
    return true;
}
#endif

#if defined(SDOV_SLICE) && !defined(SDOV_CHAIN_ALL_HOT)
#ifdef SDOV_CHAIN_PARTITION
#ifdef SDOV_CHAIN_DISTINCT
static unsigned partition_equal[DUO_BUNDLES - 1][CHAIN_PARTITION_PLANS][DUO_JOBS];
#else
static unsigned partition_equal[CHAIN_PARTITION_PLANS][DUO_JOBS];
#endif
#else
static unsigned slice_equal[DUO_JOBS];
#ifndef SDOV_CHAIN
static unsigned slice_b_offset;
#endif

static unsigned slice_compare_oracles(const uint8_t *a, const uint8_t *b)
{
    unsigned whole = 0;
    for (unsigned job = 0; job < DUO_JOBS; ++job) {
        unsigned first = hybrid_prefix[job], end = hybrid_prefix[job + 1], same = 0;
        for (unsigned i = first; i < end; ++i) {
            unsigned offset = i * SECTOR_BYTES;
            same += !memcmp(a + offset, b + offset, SECTOR_BYTES);
        }
        slice_equal[job] = same;
        whole += same == end - first;
    }
    return whole;
}
#endif

#ifndef SDOV_GATED_LOOK
static const char *slice_pick_window(FIL *file, unsigned cluster_bytes, uint64_t lba)
{
    unsigned whole = slice_compare_oracles(bundles[0].oracle, bundles[1].oracle);
    debugf("SDOV,SLICE_PREFLIGHT,offset=0,whole=%u,checked=1\n", whole);
#ifndef SDOV_GATED
    if (!whole)
        return NULL;
#endif
    const unsigned alternate = 2 * SD_BYTES;
    if (lba + 3 * EXTENT_SECTORS <= (1ull << 32) &&
        duo_contiguous(file, alternate + SD_BYTES, cluster_bytes) &&
        duo_read(file, alternate, lba, &bundles[1])) {
        whole = slice_compare_oracles(bundles[0].oracle, bundles[1].oracle);
        debugf("SDOV,SLICE_PREFLIGHT,offset=4896,whole=%u,checked=1\n", whole);
        if (!whole) {
            slice_b_offset = alternate;
            return NULL;
        }
    } else {
        debugf("SDOV,SLICE_PREFLIGHT,offset=4896,whole=0,checked=0\n");
#ifdef SDOV_GATED
        return "gated_window_unavailable";
#endif
    }
    debugf("SDOV,SLICE_UNSUPPORTED,reason=identical_descriptor,jobs=%u\n", whole);
    return "identical_descriptor";
}
#endif
#endif

#ifdef SDOV_CHAIN_DISTINCT
static const char *chain_distinct_preflight(FIL *file)
{
    for (unsigned b = 0; b < DUO_BUNDLES; ++b) {
        if (!window_lba(file, duo_window[b], &bundles[b].lba))
            return "gated_window_unavailable";
        for (unsigned prior = 0; prior < b; ++prior) {
            const uint64_t a = bundles[prior].lba, z = bundles[b].lba;
            if (a < z + EXTENT_SECTORS && z < a + EXTENT_SECTORS)
                return "gated_window_unavailable";
        }
    }

    uint8_t *scratch = malloc_uncached_aligned(16, SD_BYTES);
    if (!scratch)
        return "rdram_allocation";
    uint8_t *prior = bundles[0].oracle, *next = scratch;
    unsigned whole = 0;
    const char *reason = "gated_window_unavailable";
    if (!duo_read_payload(file, duo_window[0], prior))
        goto finish;
    if (prefill_source(prior) < 0) {
        debugf("SDOV,CHAIN_DISTINCT_UNSUPPORTED,reason=poison,source=c\n");
        goto finish;
    }
    for (unsigned b = 1; b < DUO_BUNDLES; ++b) {
        if (!duo_read_payload(file, duo_window[b], next))
            goto finish;
        const unsigned same = partition_compare_oracles(prior, next, partition_equal[b - 1]);
        debugf("SDOV,CHAIN_DISTINCT_PREFLIGHT,from=%c,to=%c,from_lba=%lu,to_lba=%lu,whole=%u,checked=1\n",
               'c' + b - 1, 'c' + b, (unsigned long)bundles[b - 1].lba, (unsigned long)bundles[b].lba, same);
        whole += same;
        uint8_t *reuse = prior;
        prior = next;
        next = reuse;
    }
    if (whole)
        debugf("SDOV,SLICE_UNSUPPORTED,reason=identical_descriptor,jobs=%u\n", whole);
    reason = whole ? "identical_descriptor" : NULL;
finish:
    free_uncached(scratch);
    return reason;
}
#endif

static const char *duo_prepare(void)
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return "file_open";
#ifdef SDOV_CHAIN_DISTINCT
    const char *reason = chain_distinct_preflight(&file);
#else
    const char *reason = "extent";
    const FATFS *fs = file.obj.fs;
    const unsigned csize = fs->csize;
    const uint32_t first = file.obj.sclust;
    if (!csize || first < 2)
        goto finish;
#if FF_MAX_SS != FF_MIN_SS
    if (fs->ssize != SECTOR_BYTES)
        goto finish;
#else
    _Static_assert(FF_MAX_SS == SECTOR_BYTES, "SD extent requires 512-byte sectors");
#endif
    const unsigned cluster_bytes = csize * SECTOR_BYTES;
    const uint64_t lba = (uint64_t)fs->database + (uint64_t)(first - 2) * csize;
#ifdef SDOV_GATED_LOOK
    const unsigned required = duo_window[1] + SD_BYTES;
    reason = "gated_window_unavailable";
#else
    const unsigned required = DUO_BUNDLES * SD_BYTES;
#endif
    if (lba + required / SECTOR_BYTES > (1ull << 32) ||
        !duo_contiguous(&file, required, cluster_bytes))
        goto finish;
#ifndef SDOV_GATED_LOOK
    reason = "oracle_read";
#endif
#ifdef SDOV_CHAIN_ALL_HOT
    for (unsigned b = 0; b < 2; ++b)
        if (!duo_read(&file, duo_window[b], lba, &bundles[b]))
            goto finish;
    for (unsigned b = 2; b < DUO_BUNDLES; ++b)
        bundles[b].lba = bundles[b & 1].lba;
    reason = NULL;
#elif defined(SDOV_CHAIN)
#ifdef SDOV_CHAIN_SLOTS
    duo_bundle second = {.oracle = malloc_uncached_aligned(16, SD_BYTES)};
    if (!second.oracle)
        goto finish;
#else
    duo_bundle second = {.oracle = bundles[1].ram};
#endif
    bool compared = duo_read(&file, duo_window[0], lba, &bundles[0]) &&
                    duo_read(&file, duo_window[1], lba, &second);
    unsigned whole = 0;
    if (compared)
#ifdef SDOV_CHAIN_PARTITION
        whole = partition_compare_oracles(bundles[0].oracle, second.oracle, partition_equal);
#else
        whole = slice_compare_oracles(bundles[0].oracle, second.oracle);
#endif
#ifdef SDOV_CHAIN_SLOTS
    free_uncached(second.oracle);
#endif
    if (!compared)
        goto finish;
    for (unsigned i = 1; i < DUO_BUNDLES; ++i)
        bundles[i].lba = i & 1 ? second.lba : bundles[0].lba;
    debugf("SDOV,CHAIN_PREFLIGHT,a_offset=4896,b_offset=7344,a_lba=%lu,b_lba=%lu,whole=%u,checked=1\n",
           (unsigned long)bundles[0].lba, (unsigned long)second.lba, whole);
    if (whole)
        debugf("SDOV,SLICE_UNSUPPORTED,reason=identical_descriptor,jobs=%u\n", whole);
    reason = whole ? "identical_descriptor" : NULL;
#ifdef SDOV_CHAIN_HOT
    const uint32_t a_lba = bundles[0].lba;
    for (unsigned i = 0; i < DUO_BUNDLES; ++i)
        bundles[i].lba = i & 1 ? a_lba : second.lba;
#endif
#else
    for (unsigned i = 0; i < DUO_BUNDLES; ++i)
        if (!duo_read(&file, duo_window[i], lba, &bundles[i]))
            goto finish;
#ifdef SDOV_GATED_LOOK
    slice_b_offset = duo_window[1];
    unsigned whole = slice_compare_oracles(bundles[0].oracle, bundles[1].oracle);
    debugf("SDOV,SLICE_PREFLIGHT,offset=7344,whole=%u,checked=1\n", whole);
    if (whole)
        debugf("SDOV,SLICE_UNSUPPORTED,reason=identical_descriptor,jobs=%u\n", whole);
    reason = whole ? "identical_descriptor" : NULL;
#elif defined(SDOV_SLICE)
    reason = slice_pick_window(&file, cluster_bytes, lba);
#else
    reason = NULL;
#endif
#endif
finish:
#endif
    if (f_close(&file) != FR_OK)
        reason = "file_close";
#ifdef SDOV_CHAIN_ALL_HOT
    if (!reason)
        debugf("SDOV,HOT_PREFLIGHT,a_offset=4896,b_offset=7344,a_lba=%lu,b_lba=%lu,"
               "sectors=2448,contiguous=1,block=1\n",
               (unsigned long)bundles[0].lba, (unsigned long)bundles[1].lba);
#endif
    return reason;
}

static bool duo_allocate(void)
{
#ifdef SDOV_CHAIN
    uint8_t *oracle = malloc_uncached_aligned(16, SD_BYTES);
    if (!oracle)
        return false;
#endif
    for (unsigned i = 0; i < DUO_BUNDLES; ++i) {
#ifdef SDOV_CHAIN
        bundles[i].oracle = oracle;
#else
        bundles[i].oracle = malloc_uncached_aligned(16, SD_BYTES);
#endif
#ifndef SDOV_CHAIN_SLOTS
        uint8_t *base = malloc_uncached_aligned(4096, SD_BYTES + 4096 + 16);
        if (!bundles[i].oracle || !base)
            return false;
        bundles[i].ram = base + 4096;
#endif
    }
    return true;
}

#ifdef SDOV_MID
typedef struct {
    bool enabled, candidate, polled, launched;
    unsigned head0, head1, sent;
    uint32_t pi_status, lo, hi;
} mid_result;

typedef struct {
    mid_result *result;
    case_result *common;
    unsigned *observed;
    event *look;
    const volatile void *dest;
    unsigned cart, bytes;
} mid_dispatch;

static mid_dispatch *current_mid;

static __attribute__((noinline)) bool mid_checkpoint(void)
{
    const mid_dispatch *ctx = current_mid;
    mid_result *m = ctx->result;
    bool ok = true;
    m->lo = stamp();
    if (m->enabled) {
        m->pi_status = *PI_STATUS;
        ok = !(m->pi_status & 4);
        if (ok && !(m->pi_status & 3)) {
            m->polled = true;
            ok = poll(ctx->common, ctx->observed, m->sent);
            m->head1 = *ctx->observed;
            if (ok && m->head1 >= MID_HEAD) {
                *ctx->look = (event){.kind = PI_LOOKAHEAD, .first = MID_FROM + 1,
                                     .offset = ctx->cart, .n = ctx->bytes};
                ok = launch_expert_lookahead(ctx->look, ctx->dest);
                m->launched = ok;
            }
        }
    }
    m->hi = stamp();
    return ok;
}

static unsigned mid_smoke(void)
{
    uint8_t *band = memalign(16, GATE_BYTES);
    if (!band)
        return 1;
    float logits[RSP_ROWS];
    uint32_t seed = 0x1b8ac459;
    for (unsigned i = 0; i < GATE_BYTES; ++i) {
        seed = next_payload(seed);
        band[i] = seed >> 24;
    }
    prepare_rsp_consumer();
    data_cache_hit_writeback(band, GATE_BYTES);
    mid_result m = {0};
    mid_dispatch ctx = {.result = &m};
    current_mid = &ctx;
    rsp_mid_active = true;
    int winner = rsp_consume_clear(band, RSP_GATE_BLOCKS, logits);
    rsp_mid_active = false;
    current_mid = NULL;
    unsigned errors = !m.lo || !(m.hi - m.lo) || m.polled || m.launched || winner < 0;
    if (winner >= 0)
        errors += rsp_compare(band, RSP_GATE_BLOCKS, logits, winner, true);
    free(band);
    debugf("SDOV,MID_SMOKE,tiles=6,logits=64,errors=%u\n", errors);
    return errors;
}
#endif

#ifdef SDOV_CHAIN_PROBE
typedef enum { PROBE_OFF, PROBE_BUSY, PROBE_MISS, PROBE_HIT, PROBE_ERROR } chain_probe_result;

typedef struct {
    unsigned tile, required, sent, head0, head1;
    uint32_t status, lo, hi, head_lo, head_hi, launch_lo, len, launch_hi;
    chain_probe_result result;
} chain_probe_record;

typedef struct {
    chain_probe_record *record;
    case_result *common;
    unsigned *observed;
    event *look;
    uint8_t *dest;
    unsigned from, cart, bytes;
    bool enabled;
} chain_probe_dispatch;

static chain_probe_record chain_probes[DUO_BUNDLES * BANDS];
static chain_probe_dispatch *current_chain_probe;

static __attribute__((noinline)) bool chain_probe_checkpoint(unsigned tile)
{
    const chain_probe_dispatch *ctx = current_chain_probe;
    if (!ctx)
        return chain_probe_count_smoke(tile);

    chain_probe_record *rec = ctx->record;
    rec->lo = stamp();
    rec->tile = tile;
    bool ok = true;
    if (ctx->enabled) {
        rec->status = *PI_STATUS;
        if (rec->status & 4) {
            ok = false;
        } else if (rec->status & 3) {
            rec->result = PROBE_BUSY;
        } else {
            const unsigned head_event = ctx->common->used;
            ok = poll(ctx->common, ctx->observed, rec->sent);
            rec->head1 = *ctx->observed;
            if (ok) {
                rec->head_lo = events[head_event].time.start;
                rec->head_hi = events[head_event].time.end;
                rec->result = PROBE_MISS;
                if (rec->head1 >= rec->required) {
                    *ctx->look = (event){.kind = PI_LOOKAHEAD, .first = ctx->from + 1,
                                         .offset = ctx->cart, .n = ctx->bytes, .ram = ctx->dest};
                    ok = launch_expert_lookahead(ctx->look, ctx->dest);
                    if (ok) {
                        rec->result = PROBE_HIT;
                        rec->launch_lo = ctx->look->look_launch.start;
                        rec->len = ctx->look->time.start;
                        rec->launch_hi = ctx->look->look_launch.end;
                    }
                }
            }
        }
    }
    if (!ok)
        rec->result = PROBE_ERROR;
    rec->hi = stamp();
    return ok;
}
#endif

#ifdef SDOV_CHAIN
typedef struct {
    unsigned first, jobs, band, head, ack;
} chain_release;
#endif

typedef struct {
    case_result common;
    uint32_t a_end;
    unsigned dispatch_band, dispatch_head, pi, calls, bands;
#ifdef SDOV_SLICE
    unsigned first_ack, tail_band, tail_head, tail_ack;
#endif
#ifdef SDOV_GATED
    bool gated;
#endif
#ifdef SDOV_GATED_LOOK
    bool look;
#endif
#ifdef SDOV_BRIDGE
    bool bridge;
    unsigned bridge_head, bridge_sent, bridge_acked, bridge_bytes;
#endif
#ifdef SDOV_MID
    mid_result mid;
#endif
#ifdef SDOV_CHAIN
    bool chain;
    unsigned releases;
    chain_release release[2 * DUO_BUNDLES - 1];
#ifdef SDOV_CHAIN_RESIDENT
    span base_preload[DUO_BUNDLES], down_preload[DUO_BUNDLES];
#endif
#ifdef SDOV_CHAIN_HOT
    bool early;
    uint32_t cold_start;
    unsigned hot_pi;
    span first_post;
#endif
#ifdef SDOV_CHAIN_PROBE
    chain_probe_policy probe_policy;
#endif
#ifdef SDOV_CHAIN_SLOTS
    bool slots;
#endif
#ifdef SDOV_CHAIN_WATCH
    engine_run watch;
    uint32_t open_pi_status;
    bool record, opened;
#endif
#endif
#ifdef SDOV_TAIL_RELEASE
    tail_release_clock tail;
#endif
} duo_result;

#if defined(SDOV_CHAIN) && !defined(SDOV_CHAIN_ALL_HOT)
static bool chain_dispatch(duo_result *d, unsigned experts, unsigned expert, unsigned band,
                           unsigned observed, unsigned offset, unsigned *sent)
{
#ifdef SDOV_CHAIN_HOT
    const unsigned jobs_total = (experts - 1) * DUO_JOBS;
#elif defined(SDOV_CHAIN_PARTITION)
    const unsigned per_expert = active_extent->jobs;
    const unsigned jobs_total = experts * per_expert;
#else
    const unsigned jobs_total = experts * DUO_JOBS;
#endif
    unsigned next, ack, jobs;
    do {
#ifdef SDOV_CHAIN_HOT
        next = *sent / DUO_JOBS + 1;
        ack = next == expert ? EXTENT_SECTORS : offset / SECTOR_BYTES;
        jobs = chain_hot_jobs(d->early, expert, band, observed, ack, *sent);
#elif defined(SDOV_CHAIN_PARTITION)
        next = *sent / per_expert;
        ack = next == expert ? EXTENT_SECTORS : offset / SECTOR_BYTES;
        jobs = chain_extent_jobs(experts, true, expert, band, observed, ack, *sent,
                                 per_expert, extent_sector(active_extent, SLICE_PREFIX_JOBS));
#else
        next = *sent / DUO_JOBS;
        ack = next == expert ? EXTENT_SECTORS : offset / SECTOR_BYTES;
        jobs = chain_jobs(experts, d->chain, expert, band, observed, ack, *sent);
#endif
        if (!jobs)
            break;
        if (d->releases >= sizeof(d->release) / sizeof(d->release[0]) ||
            !publish(&d->common, bundles[next].lba, *sent, jobs, next, CART_SCRATCH))
            return false;
        d->release[d->releases++] = (chain_release){
            *sent, jobs, expert * BANDS + band, observed, ack
        };
#ifdef SDOV_CHAIN_HOT
        if (!*sent)
            d->first_post = events[d->common.used - 1].time;
#endif
        *sent += jobs;
    } while (*sent < jobs_total);
    return true;
}
#elif defined(SDOV_SLICE) && !defined(SDOV_CHAIN_ALL_HOT)
static bool slice_dispatch(duo_result *d, duo_policy policy, unsigned observed,
                           unsigned band, unsigned acked, uint32_t b_lba,
                           unsigned b_cart, unsigned *sent)
{
    unsigned jobs;
    while ((jobs = slice_jobs(policy, observed, acked, *sent - DUO_JOBS)) != 0) {
        if (*sent == DUO_JOBS) {
            d->dispatch_band = band;
            d->dispatch_head = observed;
            d->first_ack = acked;
        }
        if (*sent + jobs == DUO_BUNDLES * DUO_JOBS) {
#ifdef SDOV_TAIL_RELEASE
            if (!tail_release_test(&d->tail, band, d->common.start, stamp()))
                return true;
#endif
            d->tail_band = band;
            d->tail_head = observed;
            d->tail_ack = acked;
        }
        if (!publish(&d->common, b_lba, *sent, jobs, 1, b_cart))
            return false;
        *sent += jobs;
    }
    return true;
}
#endif

static bool duo_run(duo_result *d, duo_policy policy, const duo_bundle run[DUO_BUNDLES],
                    unsigned experts)
{
    case_result *r = &d->common;
#ifdef SDOV_CHAIN_ALL_HOT
    (void)policy;
#else
    unsigned observed = 0;
#ifdef SDOV_CHAIN_PARTITION
    const unsigned per_expert = active_extent->jobs;
#else
    const unsigned per_expert = DUO_JOBS;
#endif
#ifdef SDOV_CHAIN_HOT
    unsigned sent = 0;
    (void)policy;
#else
    unsigned sent = per_expert;
#endif
#endif
    r->start = stamp();
#if !defined(SDOV_CHAIN_HOT) && !defined(SDOV_CHAIN_ALL_HOT)
#ifdef SDOV_SLICE
#ifdef SDOV_CHAIN
    (void)policy;
    const unsigned b_cart = CART_SCRATCH;
    d->release[d->releases++] = (chain_release){0, per_expert, 0, 0, 0};
#else
    const unsigned b_cart = duo_cart[policy == DUO_SINGLE ? 0 : 1];
#endif
    if (!publish(r, run[0].lba, 0, per_expert, 0, CART_SCRATCH))
#else
    if (!publish(r, run[0].lba, 0, DUO_JOBS, 0))
#endif
        return false;
#endif

    for (unsigned b = 0; b < experts; ++b) {
#ifdef SDOV_CHAIN_HOT
        if (b == 1)
            d->cold_start = stamp();
        const unsigned cart_base = b ? CART_SCRATCH : CHAIN_HOT_CART;
#endif
        const duo_bundle *bundle = &run[b];
#ifdef SDOV_GATED
        rsp_select_base_input();
#endif
#if defined(SDOV_CHAIN_ALL_HOT)
        const unsigned cart_base = chain_all_hot_cart(b);
#elif defined(SDOV_SLICE) && !defined(SDOV_CHAIN_HOT)
        const unsigned cart_base = b ? b_cart : CART_SCRATCH;
#elif !defined(SDOV_CHAIN_HOT)
        const unsigned cart_base = duo_cart[b];
#endif
        unsigned band = 0, part = 0, offset = 0, end = band_size(0);
#ifdef SDOV_BRIDGE
        /* The ordinary post-band poll already follows the bridge join. */
        if (b && d->bridge_bytes) {
            offset = d->bridge_bytes;
            part = 1;
        }
#endif
        while (band < BANDS) {
            if (stamp() - r->start >= TICKS_FROM_MS(2500))
                return false;
#ifndef SDOV_CHAIN_ALL_HOT
#ifdef SDOV_CHAIN
            if (!chain_dispatch(d, experts, b, band, observed, offset, &sent))
                return false;
#elif defined(SDOV_SLICE)
            /* Offset advances only after a clean synchronous ACK or lookahead join.
             * Once B starts, A's full extent has completed PI and consumption. */
            const unsigned acked = b ? EXTENT_SECTORS : offset / SECTOR_BYTES;
            if (sent != DUO_BUNDLES * DUO_JOBS &&
                !slice_dispatch(d, policy, observed, b * BANDS + band, acked,
                                run[1].lba, b_cart, &sent))
                return false;
#else
            if (sent == DUO_JOBS && duo_ready(policy, observed, b * BANDS + band)) {
                d->dispatch_band = b * BANDS + band;
                d->dispatch_head = observed;
                if (!publish(r, run[1].lba, DUO_JOBS, DUO_JOBS, 1))
                    return false;
                sent = DUO_BUNDLES * DUO_JOBS;
            }
#endif
            const unsigned fence =
#ifdef SDOV_CHAIN_HOT
                chain_hot_fence(b, extent_job_fence(active_extent, end));
#else
                b * per_expert + extent_job_fence(active_extent, end);
#endif
            if (observed < fence) {
#ifdef SDOV_TAIL_RELEASE
                if (b && observed == sent && sent == DUO_JOBS + SLICE_PREFIX_JOBS) {
                    uint32_t pause = tail_release_idle(r->start, stamp(), d->tail.minimum,
                                                       TICKS_FROM_US(50));
                    if (pause) {
                        ++d->tail.idle_waits;
                        d->tail.idle_ticks += pause;
                        wait_ticks(pause);
                    }
                    continue;
                }
#endif
                wait_ticks(TICKS_FROM_US(50));
                if (observed >= sent || !poll(r, &observed, sent))
                    return false;
                continue;
            }
#endif
            unsigned index = b * BANDS + band;
#ifdef SDOV_CHAIN_SLOTS
            const unsigned bytes = band_size(band), blocks = rsp_blocks(band);
            const unsigned start = end - bytes;
            /* Only the next band can target the other slot during consumption. */
            uint8_t *band_ram = d->slots ? run[chain_slot(index)].ram : bundle->ram + start;
#endif
            if (offset != end) {
                const unsigned cart = cart_base + offset;
                const unsigned bytes = burst_size(cart, end - offset);
                event e = {.kind = PI_EXPERT, .first = index, .part = part++,
                           .offset = cart, .n = bytes};
#ifdef SDOV_CHAIN_SLOTS
                uint8_t *dest = band_ram + (offset - start);
                e.ram = dest;
#else
                uint8_t *dest = bundle->ram + offset;
#endif
                if (!dma(dest, ROM_PI + cart, bytes, true, true, &e.time) || !add_event(r, e))
                    return false;
                ++d->pi;
                offset += bytes;
#ifndef SDOV_CHAIN_ALL_HOT
                if (observed < sent && !poll(r, &observed, sent))
                    return false;
#endif
                if (offset != end)
                    continue;
            }
#ifdef SDOV_CHAIN_SLOTS
            const uint8_t *cached = CachedAddr(band_ram);
#else
            const unsigned bytes = band_size(band), blocks = rsp_blocks(band);
            const unsigned start = end - bytes;
            const uint8_t *cached = CachedAddr(bundle->ram + start);
#endif
            ++band;
            part = 0;
            if (band < BANDS)
                end += band_size(band);
            bool lookahead =
#if defined(SDOV_CHAIN_ALL_HOT)
                band < BANDS;
#elif defined(SDOV_CHAIN_HOT)
                duo_look_ready(d->look, band, observed,
                               chain_hot_fence(b, extent_job_fence(active_extent, end)));
#elif defined(SDOV_GATED_LOOK)
                duo_look_ready(d->look, band, observed,
                               b * per_expert + extent_job_fence(active_extent, end));
#else
                band < BANDS &&
                observed >= b * DUO_JOBS + extent_job_fence(active_extent, end);
#endif
            event look;
#ifdef SDOV_BRIDGE
            unsigned carry = 0;
            if (index == BANDS - 1) {
                d->bridge_head = observed;
                d->bridge_sent = sent;
                d->bridge_acked = offset / SECTOR_BYTES;
                carry = bridge_prefix(d->bridge, index, observed, sent, d->bridge_acked);
            }
            if (carry) {
                look = (event){.kind = PI_LOOKAHEAD, .first = index + 1,
                               .offset = b_cart, .n = carry};
                if (!launch_expert_lookahead(&look, run[1].ram))
                    return false;
                lookahead = true;
            } else
#endif
            if (lookahead) {
                unsigned cart = cart_base + offset;
                look = (event){.kind = PI_LOOKAHEAD, .first = index + 1,
                               .offset = cart, .n = burst_size(cart, end - offset)};
#ifdef SDOV_CHAIN_SLOTS
                uint8_t *dest = d->slots ? run[chain_slot(index + 1)].ram : bundle->ram + offset;
                look.ram = dest;
#else
                uint8_t *dest = bundle->ram + offset;
#endif
                if (!launch_expert_lookahead(&look, dest))
                    return false;
            }
#ifdef SDOV_MID
            mid_dispatch ctx;
            if (index == MID_FROM) {
                mid_result *m = &d->mid;
                m->head0 = m->head1 = observed;
                m->sent = sent;
                m->candidate = !lookahead && mid_candidate(index, observed, sent);
                if (m->candidate) {
                    unsigned cart = cart_base + offset;
                    ctx = (mid_dispatch){.result = m, .common = r, .observed = &observed,
                                         .look = &look, .dest = bundle->ram + offset,
                                         .cart = cart, .bytes = burst_size(cart, end - offset)};
                    current_mid = &ctx;
                    rsp_mid_active = true;
                }
            }
#endif
#ifdef SDOV_CHAIN_PROBE
            chain_probe_record *probe = NULL;
            chain_probe_dispatch probe_ctx;
            if (band < BANDS && !lookahead) {
                const unsigned required = b * DUO_JOBS + extent_job_fence(active_extent, end);
                if (chain_probe_candidate(band, observed, required, sent)) {
                    const unsigned cart = cart_base + offset;
                    probe = &chain_probes[index];
                    *probe = (chain_probe_record){.required = required, .sent = sent,
                                                  .head0 = observed, .head1 = observed};
                    probe_ctx = (chain_probe_dispatch){
                        .record = probe, .common = r, .observed = &observed, .look = &look,
                        .dest = run[chain_slot(index + 1)].ram, .from = index,
                        .cart = cart, .bytes = burst_size(cart, end - offset),
                        .enabled = chain_probe_enabled(d->probe_policy, index, required),
                    };
                    current_chain_probe = &probe_ctx;
                    chain_probe_active = true;
                }
            }
#endif
            event e = {.kind = RSP_CONSUME, .first = index, .offset = start, .n = bytes};
#ifdef SDOV_CHAIN_SLOTS
            e.ram = band_ram;
#endif
            e.time.start = stamp();
            data_cache_hit_invalidate((void *)cached, bytes);
#ifdef SDOV_CHAIN_RESIDENT
            if (rsp_chain_resident && index % BANDS == 0) {
                d->base_preload[b].start = stamp();
                rsp_chain_preload(RSP_CHAIN_BASE_BYTES);
                d->base_preload[b].end = stamp();
            }
#endif
            int winner = rsp_consume_clear(cached, blocks, rsp_logits[index]);
            e.time.end = stamp();
#ifdef SDOV_CHAIN_PROBE
            if (probe) {
                chain_probe_active = false;
                current_chain_probe = NULL;
                lookahead |= probe->result == PROBE_HIT;
                if (!probe->tile)
                    winner = -1;
            }
#endif
#ifdef SDOV_MID
            if (index == MID_FROM) {
                rsp_mid_active = false;
                current_mid = NULL;
                lookahead |= d->mid.launched;
            }
#endif
            e.part = winner + 1;
            r->end = e.time.end;
            bool consumed = add_event(r, e) && winner >= 0;
            if (lookahead) {
                bool joined = join_expert_lookahead(&look);
                if (!add_event(r, look) || !joined)
                    return false;
                ++d->pi;
#ifdef SDOV_BRIDGE
                if (carry)
                    d->bridge_bytes = carry;
                else
                {
                    offset += look.n;
                    ++part;
                }
#else
                offset += look.n;
                ++part;
#endif
            }
            if (!consumed)
                return false;
            ++d->bands;
            d->calls += blocks;
            if (index == BANDS - 1) {
                d->a_end = r->end;
#ifdef SDOV_CHAIN_HOT
                d->hot_pi = d->pi;
#endif
            }
#ifndef SDOV_CHAIN_ALL_HOT
            if (observed < sent && !poll(r, &observed, sent))
                return false;
#endif
#ifdef SDOV_GATED
            if (d->gated && band == GATE_BANDS) {
                event gate = {.kind = GATE_PREP, .first = b, .offset = index, .part = index + 1};
                gate.time.start = stamp();
                rsp_gated_prepare(b, rsp_logits + b * BANDS);
#ifdef SDOV_CHAIN_RESIDENT
                if (rsp_chain_resident) {
                    d->down_preload[b].start = stamp();
                    rsp_chain_preload(RSP_CHAIN_DOWN_BYTES);
                    d->down_preload[b].end = stamp();
                }
#endif
                gate.time.end = stamp();
                if (!add_event(r, gate))
                    return false;
            }
#endif
        }
    }
#if defined(SDOV_CHAIN_ALL_HOT)
    return true;
#elif defined(SDOV_CHAIN_HOT)
    return observed == CHAIN_COLD_JOBS;
#else
    return observed == experts * per_expert;
#endif
}

#ifdef SDOV_CHAIN
#include "q8_sd_chain.inc"
#else
#if defined(SDOV_ORDER) || defined(SDOV_GATED_LOOK)
typedef struct {
    uint8_t winners[DUO_BUNDLES][BANDS];
    bool seen[DUO_BUNDLES];
} duo_order_reference;

static unsigned duo_order_report(const char *name, unsigned reverse,
                                 uint8_t winners[DUO_BUNDLES][BANDS], duo_order_reference *reference)
{
    static const char hex[] = "0123456789abcdef";
    unsigned errors = 0;
    for (unsigned ordinal = 0; ordinal < DUO_BUNDLES; ++ordinal) {
        unsigned source = duo_order_source(ordinal, reverse);
        unsigned repeat_bad = 0;
        char encoded[2 * BANDS + 1];
        for (unsigned band = 0; band < BANDS; ++band) {
            unsigned winner = winners[ordinal][band];
            if (reference->seen[source])
                repeat_bad += winner != reference->winners[source][band];
            encoded[2 * band] = hex[winner >> 4];
            encoded[2 * band + 1] = hex[winner & 15];
        }
        if (!reference->seen[source]) {
            memcpy(reference->winners[source], winners[ordinal], BANDS);
            reference->seen[source] = true;
        }
        encoded[2 * BANDS] = '\0';
#ifdef SDOV_GATED_LOOK
        debugf("SDOV,LOOK_WIN,case=%s,source=%c,winners=%s,repeat_bad=%u\n",
               name, 'a' + source, encoded, repeat_bad);
#else
        debugf("SDOV,ORDER_WIN,case=%s,ordinal=%u,source=%c,winners=%s,repeat_bad=%u\n",
               name, ordinal, 'a' + source, encoded, repeat_bad);
#endif
        errors += repeat_bad;
    }
    return errors;
}
#endif

static bool duo_measure(const char *name, duo_policy policy, const duo_bundle run[DUO_BUNDLES]
#ifdef SDOV_WATCH
                        , bool record
#endif
#ifdef SDOV_ORDER
                        , unsigned reverse, duo_order_reference *order_reference
#endif
#ifdef SDOV_GATED_LOOK
                        , bool look, duo_order_reference *order_reference
#endif
#ifdef SDOV_BRIDGE
                        , bool bridge
#endif
#ifdef SDOV_MID
                        , bool mid
#endif
#ifdef SDOV_TAIL_RELEASE
                        , uint32_t tail_minimum
#endif
                        )
{
#ifdef SDOV_GATED_LOOK
    duo_result d = {.gated = true, .look = look};
#ifdef SDOV_BRIDGE
    d.bridge = bridge;
#endif
#ifdef SDOV_MID
    d.mid.enabled = mid;
#endif
#ifdef SDOV_TAIL_RELEASE
    d.tail = (tail_release_clock){
        .minimum = tail_minimum, .eligible.band = -1, .last.band = -1, .release.band = -1,
    };
#endif
    uint8_t winners[DUO_BUNDLES][BANDS] = {{0}};
#elif defined(SDOV_ORDER)
    duo_result d = {.gated = true};
    uint8_t winners[DUO_BUNDLES][BANDS] = {{0}};
#elif defined(SDOV_GATED)
    duo_result d = {.gated = name[0] == 'g'};
#else
    duo_result d = {0};
#endif
    case_result *r = &d.common;
    disable_interrupts();
    uint32_t fast;
    fast_armed = true;
    bool ok = cart_write(FAST_CTL, 0x53430006u) &&
              cart_read(FAST_CTL, &fast) && fast >> 16 == 0x5b06 &&
              open_empty_list();
#ifdef SDOV_WATCH
    engine_run watch = {0};
    ok = ok && engine_start(&watch, record);
#endif
    ok = ok && duo_run(&d, policy, run, DUO_BUNDLES);
    if (!ok)
        r->end = stamp();
#ifdef SDOV_WATCH
    watch.vi_out = engine_vi();
    bool closed = ok && engine_mark(&watch.mark[1], CLOSE_TAG);
    /* Read mode-6 minimum occupancy once, after the measured window and CLOSE. */
    uint32_t fast_raw = 0;
    bool fast_ok = ok && cart_read(FAST_CTL, &fast_raw) && fast_raw >> 16 == 0x5b06;
    unsigned min_words = fast_ok ? fast_raw & 31 : 31;
    bool clean = engine_finish(&watch, record, closed);
    bool trace_ok = !record || (watch.stable && watch.events && !(watch.reg & 0x6000));
#else
    bool clean = stop_and_disarm();
    if (!clean)
        recovery_disarm();
#endif
    enable_interrupts();

    unsigned sd_bad[DUO_BUNDLES] = {0}, guard_bad[DUO_BUNDLES] = {0}, fp_bad = 0;
    memset(rsp_bad, 0, sizeof(rsp_bad));
#ifdef SDOV_GATED
    rsp_gated_reference reference[DUO_BUNDLES];
    unsigned checked = 0;
    memset(rsp_gate_bad, 0, sizeof(rsp_gate_bad));
#endif
    if (ok) {
        for (unsigned b = 0; b < DUO_BUNDLES; ++b) {
            const duo_bundle *bundle = &run[b];
            for (unsigned i = 0; i < SD_BYTES; ++i)
                sd_bad[b] += bundle->oracle[i] != bundle->ram[i];
            guard_bad[b] = guard_errors(bundle->ram, SD_BYTES);
        }
        for (unsigned i = 0; i < r->used; ++i) {
            const event *e = &events[i];
#ifdef SDOV_GATED
            if (e->kind == GATE_PREP) {
                unsigned b = e->first;
                rsp_gate_bad[b] = rsp_gated_check(b, rsp_logits + b * BANDS, &reference[b]);
                fp_bad += rsp_gate_bad[b];
                ++checked;
                continue;
            }
#endif
            if (e->kind != RSP_CONSUME)
                continue;
            unsigned b = e->first / BANDS, band = e->first % BANDS;
            const uint8_t *original = run[b].oracle + e->offset;
            const float *logits = rsp_logits[e->first];
            int winner = (int)e->part - 1;
#if defined(SDOV_ORDER) || defined(SDOV_GATED_LOOK)
            winners[b][band] = winner;
#endif
#ifdef SDOV_GATED
            if (d.gated && band >= GATE_BANDS) {
                if (checked <= b) {
                    rsp_bad[e->first] = 1;
                } else {
                    rsp_bad[e->first] = rsp_compare_input(original, rsp_blocks(band), logits, winner,
                                                         false, reference[b].codes, reference[b].scales);
                }
            } else
#endif
                rsp_bad[e->first] = rsp_compare(original, rsp_blocks(band), logits, winner, false);
            fp_bad += rsp_bad[e->first];
        }
    }
    unsigned bytes_bad = sd_bad[0] + sd_bad[1] + guard_bad[0] + guard_bad[1];
    bool disarmed = clean && !list_active && !fast_armed && !timing_tuned;
    unsigned errors = !ok + !disarmed + (bytes_bad != 0) + (fp_bad != 0) +
                      (d.bands != DUO_BANDS || d.pi != 74 || d.calls != 1152);
#ifdef SDOV_WATCH
    errors += !fast_ok + !trace_ok;
#endif
#ifdef SDOV_GATED
    errors += checked != (d.gated ? DUO_BUNDLES : 0);
#endif
#ifdef SDOV_SLICE
    const char *label = policy == DUO_SINGLE ? "single" : "dual";
#else
    static const char *const policies[] = {"drain", "head", "early"};
    const char *label = policies[policy];
#endif
    debugf("SDOV,CASE,case=%s,bg=0,full=0,look=%u,start=%lu\n", name,
#ifdef SDOV_GATED_LOOK
           look,
#else
           1u,
#endif
           (unsigned long)r->start);
    report_events(r, name, 0);
#ifdef SDOV_SLICE
    debugf("SDOV,SLICE,case=%s,policy=%s,first_band=%u,first_head=%u,first_ack=%u,"
           "tail_band=%u,tail_head=%u,tail_ack=%u\n",
           name, label, d.dispatch_band, d.dispatch_head, d.first_ack,
           d.tail_band, d.tail_head, d.tail_ack);
#endif
#ifdef SDOV_BRIDGE
    debugf("SDOV,BRIDGE,case=%s,enabled=%u,hit=%u,head=%u,sent=%u,a_acked=%u,b_bytes=%u\n",
           name, d.bridge, d.bridge_bytes != 0, d.bridge_head, d.bridge_sent,
           d.bridge_acked, d.bridge_bytes);
#endif
#ifdef SDOV_MID
    const mid_result *m = &d.mid;
    debugf("SDOV,MID,case=%s,enabled=%u,candidate=%u,polled=%u,launched=%u,head0=%u,head1=%u,"
           "sent=%u,pi_status=0x%02lx,lo=%lu,hi=%lu\n", name, m->enabled, m->candidate,
           m->polled, m->launched, m->head0, m->head1, m->sent, (unsigned long)m->pi_status,
           (unsigned long)m->lo, (unsigned long)m->hi);
#endif
#ifdef SDOV_TAIL_RELEASE
    const tail_release_clock *tail = &d.tail;
    debugf("SDOV,TAIL_RELEASE,case=%s,min_count=%lu,eligible_band=%d,eligible_count=%lu,deferred=%lu,"
           "last_band=%d,last_count=%lu,release_band=%d,release_count=%lu,idle_waits=%lu,idle_ticks=%lu\n",
           name, (unsigned long)tail->minimum, tail->eligible.band, (unsigned long)tail->eligible.count,
           (unsigned long)tail->deferred, tail->last.band, (unsigned long)tail->last.count,
           tail->release.band, (unsigned long)tail->release.count,
           (unsigned long)tail->idle_waits, (unsigned long)tail->idle_ticks);
#endif
    debugf("SDOV,DUO,case=%s,policy=%s,dispatch_band=%u,dispatch_head=%u,a_end=%lu,"
           "bands=%u,pi=%u,calls=%u,a_bad=%u,b_bad=%u,a_guard=%u,b_guard=%u\n",
           name, label, d.dispatch_band, d.dispatch_head, (unsigned long)d.a_end,
           d.bands, d.pi, d.calls, sd_bad[0], sd_bad[1], guard_bad[0], guard_bad[1]);
#ifdef SDOV_GATED_LOOK
    if (ok && checked == DUO_BUNDLES) {
        for (unsigned b = 0; b < DUO_BUNDLES; ++b) {
            gated_upstream s = rsp_gated_upstream(b, rsp_logits + b * BANDS);
            debugf("SDOV,UPSTREAM,case=%s,source=%c,rows=%u,gate_nonzero=%u,up_nonzero=%u,cutoff_negative=%u,"
                   "gated_nonzero=%u,code_nonzero=%u,scale_nonzero=%u,cutoff_with_up=%u\n",
                   name, 'a' + b, GATED_ROWS, s.gate_nonzero, s.up_nonzero, s.cutoff_negative,
                   s.gated_nonzero, s.code_nonzero, s.scale_nonzero, s.cutoff_with_up);
        }
        errors += duo_order_report(name, 0, winners, order_reference) != 0;
    }
#elif defined(SDOV_ORDER)
    if (ok)
        errors += duo_order_report(name, reverse, winners, order_reference) != 0;
#endif
    debugf("SDOV,CASE_END,case=%s,bg=0,end=%lu,issue=%lu,observe=%lu,total=%lu,polls=%u,"
           "sd_bad=%u,pi_bad=0,disarmed=%d,overflow=%d,errors=%u,rsp_bad=%u\n",
           name, (unsigned long)r->end, (unsigned long)r->issue, (unsigned long)r->observe,
           (unsigned long)(r->end - r->start), r->polls, bytes_bad, disarmed, r->overflow, errors, fp_bad);
#ifdef SDOV_WATCH
    debugf("SDOV,WATCH,case=%s,on=%d,vi_in=%u,vi_out=%u,start=%lu,reg=0x%04x,stable=%d,clear=%d,"
           "fast_raw=0x%08lx,fast_ok=%d,min_words=%u,sampled=%d\n",
           name, record, watch.vi_in, watch.vi_out, (unsigned long)r->start, watch.reg,
           watch.stable, clean, (unsigned long)fast_raw, fast_ok, min_words, min_words != 31);
    if (clean)
        engine_dump(name, &watch, record);
#endif
    return errors == 0;
}

static unsigned __attribute__((unused)) duo_suite(unsigned *cases)
{
#ifdef SDOV_ORDER
    static const char *const names[] = {"forward0", "reverse1", "reverse2", "forward3"};
    static const duo_policy order[] = {DUO_SINGLE, DUO_SINGLE, DUO_SINGLE, DUO_SINGLE};
    duo_order_reference order_reference = {0};
#elif defined(SDOV_BRIDGE)
#ifdef SDOV_MID
    static const char *const names[] = {"bridge0", "mid1", "mid2", "bridge3"};
#else
    static const char *const names[] = {"within0", "bridge1", "bridge2", "within3"};
#endif
    static const duo_policy order[] = {DUO_SINGLE, DUO_SINGLE, DUO_SINGLE, DUO_SINGLE};
    duo_order_reference order_reference = {0};
#elif defined(SDOV_TAIL_RELEASE)
    static const char *const names[] = {"early0", "before1", "after2", "after3", "before4", "early5"};
    static const duo_policy order[] = {DUO_SINGLE, DUO_SINGLE, DUO_SINGLE, DUO_SINGLE, DUO_SINGLE, DUO_SINGLE};
    _Static_assert(sizeof(names) / sizeof(names[0]) ==
                   sizeof(tail_release_minimum) / sizeof(tail_release_minimum[0]), "tail case minimums");
    duo_order_reference order_reference = {0};
#elif defined(SDOV_GATED_LOOK)
    static const char *const names[] = {
        "serial0", "look1", "look2", "serial3",
#ifdef SDOV_WATCH
        "serial4", "look5", "look6", "serial7",
#endif
    };
    static const duo_policy order[] = {
        DUO_SINGLE, DUO_SINGLE, DUO_SINGLE, DUO_SINGLE,
#ifdef SDOV_WATCH
        DUO_SINGLE, DUO_SINGLE, DUO_SINGLE, DUO_SINGLE,
#endif
    };
    duo_order_reference order_reference = {0};
#elif defined(SDOV_WATCH)
    static const char *const names[] = {
        "base0", "gated1", "gated2", "base3", "base4", "gated5", "gated6", "base7"
    };
    static const duo_policy order[] = {
        DUO_SINGLE, DUO_SINGLE, DUO_SINGLE, DUO_SINGLE,
        DUO_SINGLE, DUO_SINGLE, DUO_SINGLE, DUO_SINGLE
    };
#elif defined(SDOV_GATED)
    static const char *const names[] = {"base0", "gated1", "gated2", "base3"};
    static const duo_policy order[] = {DUO_SINGLE, DUO_SINGLE, DUO_SINGLE, DUO_SINGLE};
#elif defined(SDOV_SLICE)
    static const char *const names[] = {"dual0", "single1", "single2", "dual3"};
    static const duo_policy order[] = {DUO_EARLY, DUO_SINGLE, DUO_SINGLE, DUO_EARLY};
#else
    static const char *const names[] = {"drain0", "head1", "early2", "early3", "head4", "drain5"};
    static const duo_policy order[] = {DUO_DRAIN, DUO_HEAD, DUO_EARLY, DUO_EARLY, DUO_HEAD, DUO_DRAIN};
#endif
    int source[DUO_BUNDLES] = {0};
    for (unsigned i = 0; i < DUO_BUNDLES; ++i) {
        const duo_bundle *b = &bundles[i];
#ifdef SDOV_SLICE
        unsigned offset = i == 0 ? duo_window[0] : slice_b_offset;
#else
        unsigned offset = duo_window[i];
#endif
        debugf("SDOV,FILE,bundle=%c,lba=%lu,sectors=2448,offset=%u,cart=0x%08x,contiguous=1,block=1\n",
               'a' + i, (unsigned long)b->lba, offset / SECTOR_BYTES,
#if defined(SDOV_ORDER) || defined(SDOV_GATED_LOOK)
               CART_SCRATCH
#else
               duo_cart[i]
#endif
               );
#ifdef SDOV_GATED_LOOK
        if (i != 0)
            continue;
#endif
        source[i] = prefill_source(b->oracle);
        if (source[i] < 0) {
            debugf("SDOV,PREFILL_ERROR,bundle=%c,reason=no_distinct_source\n", 'a' + i);
            return 1;
        }
    }
    unsigned equal = 0;
#ifdef SDOV_SLICE
    for (unsigned job = 0; job < DUO_JOBS; ++job) {
        unsigned first = hybrid_prefix[job], end = hybrid_prefix[job + 1];
        unsigned same = slice_equal[job];
        equal += same;
        debugf("SDOV,SLICE_ORACLE,job=%u,first=%u,sectors=%u,equal=%u,different=%u\n",
               DUO_JOBS + job, first, end - first, same, end - first - same);
    }
#else
    for (unsigned i = 0; i < SD_BYTES; i += SECTOR_BYTES)
        equal += !memcmp(bundles[0].oracle + i, bundles[1].oracle + i, SECTOR_BYTES);
#endif
    debugf("SDOV,DUO_ORACLE,equal_sectors=%u,sectors=2448\n", equal);
    data_cache_hit_writeback_invalidate(ring, sizeof(ring));
#ifdef SDOV_WATCH
    data_cache_hit_writeback_invalidate(engine_words, sizeof(engine_words));
#endif
    prepare_rsp_consumer();
    active_extent = &extent_plans[HYBRID_PLAN];
    debugf("SDOV,EXTENT,kind=hybrid,jobs=%u\n", active_extent->jobs);
#if defined(SDOV_ORDER) || defined(SDOV_GATED_LOOK)
    debugf("SDOV,ORDER_LAYOUT,ram0=0x%08lx,ram1=0x%08lx,code0=0x%08lx,scale0=0x%08lx,"
           "code1=0x%08lx,scale1=0x%08lx\n",
           (unsigned long)(uintptr_t)bundles[0].ram, (unsigned long)(uintptr_t)bundles[1].ram,
           (unsigned long)(uintptr_t)rsp_down[0].codes, (unsigned long)(uintptr_t)rsp_down[0].scales,
           (unsigned long)(uintptr_t)rsp_down[1].codes, (unsigned long)(uintptr_t)rsp_down[1].scales);
#endif
    for (unsigned i = 0; i < sizeof(order) / sizeof(order[0]); ++i) {
#ifdef SDOV_ORDER
        const unsigned reverse = i == 1 || i == 2;
        duo_bundle run[DUO_BUNDLES];
        for (unsigned ordinal = 0; ordinal < DUO_BUNDLES; ++ordinal) {
            unsigned src = duo_order_source(ordinal, reverse);
            run[ordinal] = bundles[src];
            run[ordinal].ram = bundles[ordinal].ram;
            unsigned offset = src ? slice_b_offset : duo_window[0];
            debugf("SDOV,ORDER_SRC,case=%s,ordinal=%u,source=%c,offset=%u,lba=%lu,ram=0x%08lx,cart=0x%08x\n",
                   names[i], ordinal, 'a' + src, offset / SECTOR_BYTES, (unsigned long)run[ordinal].lba,
                   (unsigned long)(uintptr_t)run[ordinal].ram, CART_SCRATCH);
        }
#else
        const duo_bundle *run = bundles;
#endif
        for (unsigned j = 0; j < DUO_BUNDLES; ++j) {
            const duo_bundle *b = &run[j];
#ifdef SDOV_ORDER
            unsigned src = duo_order_source(j, reverse);
#else
            unsigned src = j;
#endif
#ifdef SDOV_SLICE
            bool needs_prefill = j == 0 || order[i] != DUO_SINGLE;
#else
            const bool needs_prefill = true;
#endif
            if (needs_prefill && !prefill_scratch(names[i], b->lba, source[src], j, b->oracle, b->ram))
                return 1;
            /* Single-slot B skips the cart prefill but still receives PI data. */
            duo_poison_destination(b->ram, b->oracle, SD_BYTES);
        }
        ++*cases;
        if (!duo_measure(names[i], order[i], run
#if defined(SDOV_MID)
                         , true, true, &order_reference, true, i == 1 || i == 2
#elif defined(SDOV_BRIDGE)
                         , true, true, &order_reference, i == 1 || i == 2
#elif defined(SDOV_TAIL_RELEASE)
                         , true, true, &order_reference, tail_release_minimum[i]
#elif defined(SDOV_GATED_LOOK) && defined(SDOV_WATCH)
                         , gated_look_record(i), gated_look_case(i), &order_reference
#elif defined(SDOV_WATCH)
                         , (i & 1) ^ (i >> 2)
#endif
#ifdef SDOV_ORDER
                         , reverse, &order_reference
#endif
#if defined(SDOV_GATED_LOOK) && !defined(SDOV_WATCH)
                         , i == 1 || i == 2, &order_reference
#endif
                         ))
            return 1;
    }
    return 0;
}
#endif
