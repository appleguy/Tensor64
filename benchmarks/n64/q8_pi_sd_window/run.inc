typedef struct {
    unsigned band, cart, dram, bytes;
    uint32_t launch_lo, len_lo, launch_hi, join_lo, status, join_hi;
} pi_fragment;

typedef struct {
    unsigned used;
    uint32_t first_done, second_lo, second_done, observe_lo;
    pi_fragment fragment[PI_FRAGMENTS];
} pi_schedule;

static _Alignas(2048) uint8_t pi_arena[2048 + BANDS * PI_STRIDE];
static _Alignas(16) uint8_t cart_guard[512];
_Static_assert(sizeof(fragment_crc) / sizeof(fragment_crc[0]) == PI_FRAGMENTS, "CRC coverage");

static uint8_t *pi_target(unsigned band)
{
    return (uint8_t *)UncachedAddr(pi_arena) + 2048 + band * PI_STRIDE;
}

static bool pi_read_fragment(pi_fragment *f, unsigned band, unsigned cart,
                             unsigned offset, unsigned bytes)
{
    f->band = band;
    f->cart = 0x10000000u + cart;
    f->dram = (uintptr_t)(pi_target(band) + offset) & 0x1fffffffu;
    f->bytes = bytes;
    f->launch_lo = count_read();
    if (*PI_STATUS & 7u)
        return false;
    *PI_DRAM_ADDR = f->dram;
    *PI_CART_ADDR = f->cart;
    MEMORY_BARRIER();
    f->len_lo = count_read();
    *PI_WR_LEN = bytes - 1;
    MEMORY_BARRIER();
    f->launch_hi = count_read();
    f->join_lo = count_read();
    uint32_t status = f->status = *PI_STATUS;
    while (status & 3u) {
        if ((uint32_t)(count_read() - f->join_lo) >= TICKS_FROM_MS(250))
            break;
        status = *PI_STATUS;
    }
    bool ok = !(status & 7u);
    *PI_STATUS = ok ? 2 : 3;
    MEMORY_BARRIER();
    f->join_hi = count_read();
    return ok;
}

static bool pi_train(pi_schedule *schedule, unsigned first, unsigned end)
{
    for (unsigned band = first; band < end; ++band) {
        for (unsigned off = 0; off < BAND_BYTES;) {
            const unsigned cart = PI_START + band * BAND_BYTES + off;
            const unsigned bytes = fragment_bytes(cart, BAND_BYTES - off);
            if (schedule->used == PI_FRAGMENTS ||
                !pi_read_fragment(&schedule->fragment[schedule->used++], band, cart, off, bytes))
                return false;
            off += bytes;
        }
    }
    return true;
}

static uint32_t at_or_after(uint32_t origin, uint32_t delay)
{
    uint32_t now;
    do {
        now = count_read();
    } while ((uint32_t)(now - origin) < delay);
    return now;
}

static bool pi_demand(pi_schedule *p, uint32_t post)
{
    if (!pi_train(p, 0, FIRST_BANDS))
        return false;
    p->first_done = p->fragment[p->used - 1].join_hi;
    p->second_lo = at_or_after(post, SECOND_COUNT);
    if (!pi_train(p, FIRST_BANDS, BANDS))
        return false;
    p->second_done = p->fragment[p->used - 1].join_hi;
    p->observe_lo = at_or_after(post, OBSERVE_COUNT);
    return p->used == PI_FRAGMENTS;
}

static uint32_t crc32_bytes(const uint8_t *bytes, unsigned size)
{
    uint32_t crc = ~0u;
    for (unsigned i = 0; i < size; ++i) {
        crc ^= bytes[i];
        for (unsigned b = 0; b < 8; ++b)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static bool pi_report(const char *name, const mix_case *m, const pi_schedule *p, bool demand_ok)
{
    REPORT("MIX,SCHEDULE,case=%s,stage_lo=%lu,stage_hi=%lu,first_done=%lu,second_lo=%lu,second_done=%lu,"
           "observe_lo=%lu,second_late=%lu,observe_late=%lu,fragments=%u\n",
           name, (unsigned long)m->stage.lo, (unsigned long)m->stage.hi, (unsigned long)p->first_done,
           (unsigned long)p->second_lo, (unsigned long)p->second_done, (unsigned long)p->observe_lo,
           demand_ok ? (unsigned long)(p->fragment[29].launch_lo - m->post.hi - SECOND_COUNT) : 0,
           m->kept ? (unsigned long)(m->visits[0].time.lo - m->post.hi - OBSERVE_COUNT) : 0,
           p->used);
    unsigned bad = 0, guard = 0, total = 0;
    for (unsigned i = 0; i < p->used; ++i) {
        const pi_fragment *f = &p->fragment[i];
        REPORT("MIX,PI,case=%s,id=%u,band=%u,cart=0x%08lx,dram=0x%08lx,bytes=%u,"
               "launch_lo=%lu,len_lo=%lu,launch_hi=%lu,join_lo=%lu,status=0x%08lx,join_hi=%lu\n",
               name, i, f->band, (unsigned long)f->cart, (unsigned long)f->dram, f->bytes,
               (unsigned long)f->launch_lo, (unsigned long)f->len_lo, (unsigned long)f->launch_hi,
               (unsigned long)f->join_lo, (unsigned long)f->status, (unsigned long)f->join_hi);
        const unsigned off = f->cart - (0x10000000u + PI_START + f->band * BAND_BYTES);
        bad += crc32_bytes(pi_target(f->band) + off, f->bytes) != fragment_crc[i];
        total += f->bytes;
    }
    for (unsigned band = 0; band < BANDS; ++band) {
        const uint8_t *ram = pi_target(band);
        for (int i = 0; i < MIX_GUARD; ++i) {
            guard += ram[i-MIX_GUARD] != 0xa6;
            guard += ram[BAND_BYTES+i] != 0xa6;
        }
    }
    bool ok = demand_ok && total == BANDS * BAND_BYTES && !bad && !guard;
    REPORT("MIX,PI_CHECK,case=%s,bytes=%u,bad=%u,guard=%u,ok=%d\n", name, total, bad, guard, ok);
    return ok;
}

static bool run_arm(unsigned pass)
{
    const window_arm *arm = &arms[pass];
    const char *name = arm->name;
    const uint32_t below = 0x10000000u + sd_cart(arm) - sizeof(cart_guard);
    REPORT("MIX,WINDOW_ARM,case=%s,jobs=%u,cart=0x%08lx\n", name, arm->jobs, (unsigned long)sd_cart(arm));
    for (unsigned i = 0; i < arm->jobs; ++i) {
        window_page p = pages[arm->pattern][i];
        unsigned sector = p.page * PAGE_SECTORS;
        REPORT("MIX,JOB,case=%s,index=%u,expert=%c,page=%u,file_sector=%u,lba=%lu,cart=0x%08lx,bytes=131072\n",
               name, i, 'A'+p.expert, p.page, mixed_offsets[p.expert]+sector,
               (unsigned long)(mixed_lba[p.expert]+sector), (unsigned long)(sd_cart(arm)+i*PAGE_BYTES));
    }

    unsigned bad = 0, guard = 0;
    bool filled = mixed_dma(UncachedAddr(cart_guard), below, sizeof(cart_guard), true) &&
                  window_readback(arm, true, &bad, &guard);
    REPORT("MIX,PREFILL,case=%s,index=0,source_lba=%lu,bytes=%u,bad=%u,guard=%u,ok=%d\n",
           name, (unsigned long)(mixed_lba[0] + mixed_poison), arm->jobs * PAGE_BYTES, bad, guard, filled);
    if (!filled)
        return false;

    data_cache_hit_writeback_invalidate(pi_arena, sizeof(pi_arena));
    memset(UncachedAddr(pi_arena), 0xa6, sizeof(pi_arena));
    pi_schedule schedule = {0};
    mix_case mixed = {0};
    pipe_profile profile = {0};
    bool pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    bool armed = pipe_profile_enter(&profile) && mixed_begin(&mixed, arm);
    bool demand_ok = armed && pi_demand(&schedule, mixed.post.hi);
    bool ok = mixed_end(&mixed, demand_ok);
    profile.fast_end = mixed.fast;
    profile.fast_sampled = mixed.fast_sampled;
    bool restored = pipe_profile_leave(&profile);
    if (!restored)
        pipe_profile_recover();
    while (t64_pi_read() != profile_boot)
        pipe_profile_recover();
    set_PI_interrupt(pi_irq);

    bool profile_ok = armed && restored && (profile.fast_end >> 16) == 0x5b06;
    ok &= profile_ok;
    bool sd_ok = false;
    bad = guard = 0;
    if (ok) {
        sd_ok = window_readback(arm, false, &bad, &guard);
        if (!mixed_dma(mixed_slab, below, sizeof(cart_guard), true)) {
            sd_ok = false;
        } else {
            const uint8_t *saved = UncachedAddr(cart_guard);
            for (unsigned i = 0; i < sizeof(cart_guard); ++i)
                guard += mixed_slab[i] != saved[i];
        }
    }
    REPORT("MIX,CHECK,case=%s,index=0,bytes=%u,bad=%u,guard=%u,ok=%d\n",
           name, arm->jobs * PAGE_BYTES, bad, guard, sd_ok && !guard);
    ok &= sd_ok && !guard;
    ok &= pi_report(name, &mixed, &schedule, demand_ok);
    mixed_report(&mixed, pass, name, ok);
    REPORT("Q8PIPE,PROFILE,pass=%u,mode=%s,boot=0x%08lx,data=0x%08lx,restored=0x%08lx,"
           "fast_on=0x%08lx,fast_end=0x%08lx,fast_off=0x%08lx,ok=%d\n",
           pass, pipe_profile_mode(), (unsigned long)profile_boot, (unsigned long)profile.data,
           (unsigned long)profile.restored, (unsigned long)profile.fast_on, (unsigned long)profile.fast_end,
           (unsigned long)profile.fast_off, profile_ok);
    return ok;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("q8_pi_sd_window", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog();
    t64_status_update(&(t64_status_data){.phase = "SD window"});
    unsigned cases = 0, errors = 0;
    bool ready = pipe_profile_init();
    window_plan();
    const char *reason = ready ? mixed_init() : "profile_init";
    if (reason) {
        REPORT("MIX,UNSUPPORTED,reason=%s\n", reason);
        errors += strcmp(reason, "sc64_signature") != 0;
    } else {
        for (unsigned i = 0; i < EXPERTS; ++i)
            REPORT("MIX,EXTENT,expert=%c,file_sector=%u,lba=%lu,sectors=%u\n",
                   'A'+i, mixed_offsets[i], (unsigned long)mixed_lba[i], oracle_pages[i] * PAGE_SECTORS);
        for (unsigned i = 0; i < sizeof(arms) / sizeof(arms[0]); ++i) {
            bool ok = run_arm(i);
            cases += ok;
            errors += !ok;
            if (!ok)
                break;
        }
    }
    if (mixed_mounted)
        debug_close_sdfs();
    if (mixed_release && !mixed_fw_sd(0, NULL))
        ++errors;
    t64_status_update(&(t64_status_data){.phase = "Done", .verification = errors ? "FAIL" : "PASS"});
    REPORT("MIX,END,mode=%s,cases=%u,errors=%u\n", mixed_usable ? "image_c" : "fallback", cases, errors);
    REPORT("Q8PIPE,END,pass=%d,errors=%u\n", !errors, errors);
    REPORT("Q8,END,pass=%d,errors=%u\n", !errors, errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
