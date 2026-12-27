enum {
    PROJ_READBACK = 0x8000, PROJ_GUARD = 16,
    PROJ_CART_BUS = 0x10000000, PROJ_LOW_GUARD = PROJ_REPLACE - 512,
};

typedef struct { uint32_t lo, hi; } projection_span;
typedef struct {
    projection_span time;
    unsigned index, head;
    uint32_t raw;
} projection_poll;
typedef struct {
    unsigned first, jobs, count, kept;
    projection_span stage[2], post;
    projection_poll polls[PROJ_CROSS + 2];
} projection_list;
typedef struct {
    projection_list prime, cross, post;
    projection_span choose, confirm, next;
    uint32_t start, end;
    int misses, pages;
} projection_case;

static struct projection_state projection_state;
static projection_case projection_receipt;
static _Alignas(16) projection_desc projection_ring[PROJ_CROSS];
static uint8_t *projection_oracle[8], *projection_slab;
static uint8_t projection_prior_donor[PROJ_CROSS];
static uint16_t projection_prior_id[PROJ_CROSS];
/* ROM payload endpoints and the lower adjoining fixed-page sector. */
static const uint32_t projection_sentinels[] = {0x00080000, 0x01966e00, PROJ_LOW_GUARD};
static uint8_t projection_guards[3][512];
static uint32_t projection_lba;
static bool projection_usable, projection_mounted, projection_release, projection_armed;
static unsigned projection_cases;

static bool projection_fw_read(uint32_t lba, uint32_t cart)
{
    return mixed_fw_wait() && mixed_write(MIX_FW_ARG0, lba) &&
           mixed_write(MIX_FW_ARG1, 0) && mixed_write(MIX_FW_STATUS, 'I') &&
           mixed_fw_wait() && mixed_write(MIX_FW_ARG0, PROJ_CART_BUS + cart) &&
           mixed_write(MIX_FW_ARG1, PROJ_SECTORS) && mixed_write(MIX_FW_STATUS, 's') &&
           mixed_fw_wait();
}

static bool projection_boot(void)
{
    return profile_pi_idle() && t64_pi_set(profile_boot) == profile_boot;
}

static bool projection_stop(void)
{
    if (!projection_armed)
        return true;
    if (!projection_boot() || !mixed_write(MIX_SL_CTL, 0))
        return false;
    uint32_t status, start = count_read();
    do {
        if (!profile_cart_read(MIX_SL_CTL, &status) ||
            count_read() - start >= TICKS_FROM_MS(500))
            return false;
    } while (status & (MIX_LIST_ON | MIX_LIST_BUSY));
    projection_armed = false;
    wait_ticks(TICKS_FROM_MS(5));
    return true;
}

static void projection_recover(void)
{
    if (!projection_stop()) {
        profile_reset_pi();
        if (!projection_stop())
            for (;;) wait_ms(10);
    }
    pipe_profile_recover();
}

static const char *projection_extent(void)
{
    FIL file;
    if (f_open(&file, "Tensor64 N1.z64", FA_READ) != FR_OK)
        return "file_open";
    const char *reason = "extent";
    const FATFS *fs = file.obj.fs;
    unsigned csize = fs->csize, first = file.obj.sclust;
    const unsigned required = (17904 + PROJ_SECTORS) * 512;
#if FF_MAX_SS != FF_MIN_SS
    if (fs->ssize != 512)
        goto done;
#else
    _Static_assert(FF_MAX_SS == 512, "512-byte SD sectors");
#endif
    if (!csize || first < 2 || f_size(&file) < required)
        goto done;
    unsigned cluster_bytes = csize * 512;
    unsigned clusters = (required + cluster_bytes - 1) / cluster_bytes;
    uint64_t lba = (uint64_t)fs->database + (uint64_t)(first - 2) * csize;
    if ((uint64_t)first + clusters > fs->n_fatent || lba + required / 512 > (1ull << 32))
        goto done;
    for (unsigned i = 0; i < clusters; ++i) {
        uint8_t byte;
        UINT got;
        if (f_lseek(&file, i * cluster_bytes) != FR_OK ||
            f_read(&file, &byte, 1, &got) != FR_OK || got != 1 || file.clust != first + i)
            goto done;
    }
    reason = "oracle_read";
    for (unsigned i = 0; i < 8; ++i) {
        UINT got;
        if (f_lseek(&file, projection_file_sector[i] * 512) != FR_OK ||
            f_read(&file, projection_oracle[i], PROJ_PAGE, &got) != FR_OK || got != PROJ_PAGE)
            goto done;
    }
    reason = "oracle_alias";
    for (unsigned i = 0; i < 8; ++i)
        for (unsigned j = 0; j < i; ++j)
            if (!memcmp(projection_oracle[i], projection_oracle[j], PROJ_PAGE))
                goto done;
    projection_lba = lba;
    reason = NULL;
done:
    return f_close(&file) == FR_OK ? reason : "file_close";
}

static const char *projection_init(void)
{
    if (!profile_supported)
        return "sc64_signature";
    uint32_t status;
    if (!profile_cart_read(MIX_SL_CTL, &status) || status & (MIX_LIST_ON | MIX_LIST_BUSY))
        return "list_not_idle";
    projection_armed = true;
    bool present = mixed_write(MIX_SL_CTL, 0x5353) &&
                   profile_cart_read(MIX_SL_CTL, &status) && status == MIX_LIST_ON;
    if (!projection_stop())
        projection_recover();
    if (!present)
        return "list_unsupported";
    if (get_memory_size() < 8 * 1024 * 1024)
        return "expansion_pak";
    for (unsigned i = 0; i < 8; ++i) {
        projection_oracle[i] = malloc(PROJ_PAGE);
        if (!projection_oracle[i])
            return "oracle_alloc";
    }
    uint8_t *slab = malloc_uncached_aligned(2048, 2048 + PROJ_READBACK + PROJ_GUARD);
    if (!slab)
        return "slab_alloc";
    projection_slab = slab + 2048;
    if (!mixed_fw_sd(2, &status))
        return "sd_status";
    projection_release = !(status & 2);
    projection_mounted = debug_init_sdfs("sd:/", -1);
    if (!projection_mounted || !mixed_fw_sd(2, &status) || (status & 7) != 7)
        return "sd_mount_or_addressing";
    const char *reason = projection_extent();
    if (reason)
        return reason;
    if (!projection_prior(projection_prior_donor))
        return "prior_geometry";
    for (unsigned j = 0; j < PROJ_CROSS; ++j) {
        unsigned word = projection_previous[j];
        projection_prior_id[word & 63] = word >> 6;
    }
    t64_crash_recovery_set_pre_crash_hook(projection_recover);
    sc64aux_set_reboot_hook(projection_recover);
    projection_usable = true;
    return NULL;
}

static bool projection_readback(uint32_t cart, const uint8_t *want, unsigned size,
                                uint8_t *snapshot)
{
    for (unsigned offset = 0; offset < size; offset += PROJ_READBACK) {
        unsigned bytes = size - offset;
        if (bytes > PROJ_READBACK)
            bytes = PROJ_READBACK;
        memset(projection_slab - PROJ_GUARD, 0x5a, PROJ_GUARD);
        memset(projection_slab + bytes, 0xa5, PROJ_GUARD);
        if (want)
            for (unsigned i = 0; i < bytes; ++i)
                projection_slab[i] = want[offset + i] ^ 0xffu;
        if (!mixed_dma(projection_slab, PROJ_CART_BUS + cart + offset, bytes, true))
            return false;
        for (unsigned i = 0; i < PROJ_GUARD; ++i)
            if (projection_slab[(int)i - PROJ_GUARD] != 0x5a || projection_slab[bytes + i] != 0xa5)
                return false;
        if (want) {
            if (memcmp(projection_slab, want + offset, bytes))
                return false;
        } else {
            memcpy(snapshot + offset, projection_slab, bytes);
        }
    }
    return true;
}

static bool projection_check_media(bool initial, bool cross)
{
    uint8_t donor[PROJ_CROSS];
    memcpy(donor, projection_prior_donor, sizeof(donor));
    if (cross)
        for (unsigned i = 0; i < PROJ_CROSS; ++i)
            donor[projection_expected[i] & 63] = i % 8;

    for (unsigned i = 0; i < 3; ++i)
        if (!projection_readback(projection_sentinels[i], projection_guards[i],
                                 sizeof(projection_guards[i]), NULL))
            return false;
    for (unsigned i = 0; i < PROJ_CROSS; ++i)
        if (!projection_readback(PROJ_REPLACE + i * PROJ_PAGE, projection_oracle[donor[i]], PROJ_PAGE, NULL))
            return false;
    for (unsigned i = 0; i < PROJ_POST; ++i)
        if (!projection_readback(PROJ_LANDING + i * PROJ_PAGE,
                                 projection_oracle[(i + initial) % 8], PROJ_PAGE, NULL))
            return false;
    return true;
}

static bool projection_publish(projection_list *list, unsigned first, unsigned jobs)
{
    list->first = first;
    list->jobs = jobs;
    const unsigned cut = projection_stage_first(first, jobs);
    for (unsigned i = 0; i < 2; ++i) {
        unsigned index = i ? cut : 0;
        unsigned length = i ? jobs - cut : cut;
        if (!length)
            continue;
        list->stage[i].lo = count_read();
        data_cache_hit_writeback(projection_ring + index, length * sizeof(*projection_ring));
        bool ok = mixed_dma(projection_ring + index, MIX_SL_RING + ((first + index) & 63) * 16,
                            length * sizeof(*projection_ring), false);
        list->stage[i].hi = count_read();
        if (!ok)
            return false;
    }
    list->post.lo = count_read();
    bool ok = mixed_write(MIX_SL_TAIL, (first + jobs) & 63);
    list->post.hi = count_read();
    return ok;
}

static bool projection_wait(projection_list *list)
{
    unsigned previous = list->first, end = previous + list->jobs;
    uint32_t start = count_read();
    do {
        projection_poll p = {.index = list->count++};
        p.time.lo = count_read();
        bool ok = profile_cart_read(MIX_SL_CTL, &p.raw);
        p.time.hi = count_read();
        p.head = projection_observed(list->first, p.raw);
        if (!ok || !(p.raw & MIX_LIST_ON) || (p.raw & MIX_LIST_ERROR) ||
            (p.raw & 63) != (end & 63) || p.head < previous || p.head > end)
            return false;
        if (p.index == 0 || p.head != previous || (p.head == end && !(p.raw & MIX_LIST_BUSY))) {
            if (list->kept >= PROJ_CROSS + 2)
                return false;
            list->polls[list->kept++] = p;
        }
        previous = p.head;
        if (p.head == end && !(p.raw & MIX_LIST_BUSY))
            return true;
        wait_ticks(TICKS_FROM_US(50));
    } while (count_read() - start < TICKS_FROM_MS(1500));
    return false;
}

static bool projection_prime(bool cross)
{
    memset(&projection_receipt, 0, sizeof(projection_receipt));
    if (!projection_boot())
        return false;
    for (unsigned i = 0; i < 3; ++i)
        if (!projection_readback(projection_sentinels[i], NULL, sizeof(projection_guards[i]),
                                 projection_guards[i]))
            return false;
    if (!cross && projection_choose(&projection_state, projection_tops, projection_previous) != 57)
        return false;

    for (unsigned i = 0; i < PROJ_CROSS + PROJ_POST; ++i) {
        unsigned donor = i < PROJ_CROSS ? projection_prior_donor[i] : (i - PROJ_CROSS + 1) % 8;
        projection_desc d = projection_page(projection_lba, donor, PROJ_REPLACE, i);
        if (!projection_fw_read(d.lba, d.cart))
            return false;
        if (i < PROJ_START)
            projection_ring[i] = d;
    }

    uint32_t status;
    if (!profile_cart_read(MIX_SL_CTL, &status) || status & (MIX_LIST_ON | MIX_LIST_BUSY))
        return false;
    projection_armed = true;
    return mixed_write(MIX_SL_CTL, 0x5353) && profile_cart_read(MIX_SL_CTL, &status) &&
           status == MIX_LIST_ON && projection_publish(&projection_receipt.prime, 0, PROJ_START) &&
           projection_wait(&projection_receipt.prime) && projection_check_media(true, false);
}

static bool projection_before(bool cross, uint32_t tuple)
{
    projection_case *p = &projection_receipt;
    p->start = count_read();
    if (!cross)
        return true;
    p->choose.lo = p->start;
    p->misses = projection_choose(&projection_state, projection_tops, projection_previous);
    p->choose.hi = count_read();
    if (p->misses != 57 || !projection_boot())
        return false;
    for (unsigned i = 0; i < PROJ_CROSS; ++i) {
        unsigned slot = projection_state.jobs[i] & 63;
        if (slot >= PROJ_CROSS)
            return false;
        projection_ring[i] = projection_page(projection_lba, i, PROJ_REPLACE, slot);
    }
    return projection_publish(&p->cross, PROJ_START, PROJ_CROSS) && t64_pi_set(tuple) == tuple;
}

static bool projection_after(bool cross, unsigned winner, uint32_t bits)
{
    projection_case *p = &projection_receipt;
    if (winner != 15 || bits != 0x42c975fc || !projection_boot() ||
        (cross && !projection_wait(&p->cross)))
        return false;

    p->confirm.lo = count_read();
    /* Fixed confirmed input is independent of the synthetic projection winner. */
    volatile unsigned token = PROJ_TOKEN;
    p->confirm.hi = count_read();
    p->next.lo = count_read();
    p->pages = projection_post(&projection_state, token);
    p->next.hi = count_read();
    if (p->pages != PROJ_POST)
        return false;
    for (unsigned i = 0; i < PROJ_POST; ++i) {
        /* The frozen chooser order binds these IDs to the eight witness pages. */
        if (projection_state.post[i] != projection_post_expected[i])
            return false;
        projection_ring[i] = projection_page(projection_lba, i, PROJ_LANDING, i);
    }
    unsigned first = PROJ_START + (cross ? PROJ_CROSS : 0);
    if (!projection_publish(&p->post, first, PROJ_POST) || !projection_wait(&p->post))
        return false;
    p->end = p->post.polls[p->post.kept - 1].time.hi;
    return true;
}

static void projection_report_list(unsigned pass, const char *phase, const projection_list *l)
{
    REPORT("PROJ,LIST,pass=%u,phase=%s,first=%u,tail=%u,stage0_lo=%lu,stage0_hi=%lu,"
           "stage1_lo=%lu,stage1_hi=%lu,post_lo=%lu,post_hi=%lu\n",
           pass, phase, l->first, l->first + l->jobs, (unsigned long)l->stage[0].lo,
           (unsigned long)l->stage[0].hi, (unsigned long)l->stage[1].lo,
           (unsigned long)l->stage[1].hi, (unsigned long)l->post.lo, (unsigned long)l->post.hi);
    for (unsigned i = 0; i < l->kept; ++i) {
        const projection_poll *r = &l->polls[i];
        REPORT("PROJ,POLL,pass=%u,phase=%s,index=%u,lo=%lu,hi=%lu,raw=0x%08lx,head=%u\n",
               pass, phase, r->index, (unsigned long)r->time.lo, (unsigned long)r->time.hi,
               (unsigned long)r->raw, r->head);
    }
}

static void projection_report_desc(unsigned pass, const char *phase, unsigned index,
                                   unsigned id, unsigned slot, projection_desc d)
{
    REPORT("PROJ,DESC,pass=%u,phase=%s,index=%u,id=%u,slot=%u,lba=%lu,cart=0x%08lx\n",
           pass, phase, index, id, slot, (unsigned long)d.lba, (unsigned long)d.cart);
}

static bool projection_report(unsigned pass, bool cross, bool ok)
{
    projection_case *p = &projection_receipt;
    bool matched = ok &&
        !memcmp(projection_state.jobs, projection_expected, sizeof(projection_expected)) &&
        !memcmp(projection_state.post, projection_post_expected, sizeof(projection_post_expected));
    bool bytes = ok && projection_check_media(false, cross);
    ok &= matched && bytes;
    projection_report_list(pass, "prime", &p->prime);
    for (unsigned slot = 0; slot < p->prime.jobs; ++slot)
        projection_report_desc(pass, "prime", slot, projection_prior_id[slot], slot,
                               projection_page(projection_lba, projection_prior_donor[slot],
                                               PROJ_REPLACE, slot));
    if (cross) {
        REPORT("PROJ,CHOICE,pass=%u,phase=cross,lo=%lu,hi=%lu,count=%d\n", pass,
               (unsigned long)p->choose.lo, (unsigned long)p->choose.hi, p->misses);
        projection_report_list(pass, "cross", &p->cross);
        for (unsigned i = 0; i < p->cross.jobs; ++i) {
            unsigned word = projection_state.jobs[i], slot = word & 63;
            projection_report_desc(pass, "cross", i, word >> 6, slot,
                                   projection_page(projection_lba, i, PROJ_REPLACE, slot));
        }
    }
    REPORT("PROJ,CHOICE,pass=%u,phase=post,lo=%lu,hi=%lu,count=%d\n", pass,
           (unsigned long)p->next.lo, (unsigned long)p->next.hi, p->pages);
    projection_report_list(pass, "post", &p->post);
    for (unsigned i = 0; i < p->post.jobs; ++i)
        projection_report_desc(pass, "post", i, projection_state.post[i], i,
                               projection_page(projection_lba, i, PROJ_LANDING, i));
    REPORT("PROJ,CHECK,pass=%u,pages=71,lower=0x%08x,choices=%d,bytes=%d\n",
           pass, PROJ_LOW_GUARD, matched, bytes);
    REPORT("PROJ,CASE,pass=%u,case=%c%u,confirm_lo=%lu,confirm_hi=%lu,start=%lu,end=%lu,total=%lu,ok=%d\n",
           pass, cross ? 'b' : 'a', pass, (unsigned long)p->confirm.lo, (unsigned long)p->confirm.hi,
           (unsigned long)p->start, (unsigned long)p->end, (unsigned long)(p->end-p->start), ok);
    return ok;
}
