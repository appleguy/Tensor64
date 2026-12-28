typedef struct {
    unsigned lo, hi, first, final, polls, busy_lo;
} Join;

typedef struct {
    Stamps hint;
    Join join;
    unsigned start, len_lo, len_hi, end;
} LandingSample;

static bool reserve_destination(void)
{
    const unsigned memory = get_memory_size();
    const unsigned vi = *(volatile uint32_t *)0xa4400004u;
    if (memory != 8388608 || !vi || vi > TARGET - LAND_GUARD - 320u * 512u * 4u)
        return false;
    uint8_t *lease = malloc_uncached_aligned(LAND_GUARD, RESERVATION);
    if (!lease)
        return false;
    const unsigned phys = PhysicalAddr(lease);
    if ((phys & (LAND_GUARD - 1u)) || phys > TARGET - LAND_GUARD ||
        phys + RESERVATION > memory - 0x40000u)
        return false;
    pi_destination = lease + (TARGET - phys);
    landing_weight = (void *)(0x80000000u + WEIGHT_AT);
    landing_scales = (void *)(0x80000000u + WEIGHT_AT + sizeof weight);
    return true;
}

static __attribute__((noinline)) Join join_pi(bool active)
{
    Join c = {0};
    unsigned before = hint_count();
    c.lo = before;
    c.first = *PI_STATUS;
    c.final = c.first;
    c.polls = 1;
    while (c.final & 3u) {
        if (!active || (c.final & 4u))
            fail("pi_status");
        c.busy_lo = before;
        before = hint_count();
        if (before - c.lo > TICKS_FROM_MS(250))
            fail("pi_timeout");
        c.final = *PI_STATUS;
        ++c.polls;
    }
    c.hi = hint_count();
    if (c.final & 4u)
        fail("pi_error");
    return c;
}

static __attribute__((noinline,noclone)) LandingSample run_window(Landing l, char arm, unsigned code_bytes)
{
    if (!profile_pi_idle())
        fail("pi_preflight");
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    LandingSample s = {0};
    unsigned len = l.bytes - 1;
    __asm__ volatile ("" : "+r"(len) :: "memory");
    s.start = SNAPSHOT(landing_start);
    if (arm != 'i') {
        *PI_DRAM_ADDR = l.dst;
        *PI_CART_ADDR = CARRIER_AT + l.offset;
        MEMORY_BARRIER();
        s.len_lo = SNAPSHOT(landing_len_lo);
        *PI_WR_LEN = len;
        MEMORY_BARRIER();
        s.len_hi = SNAPSHOT(landing_len_hi);
    }

    if (arm == 's')
        s.join = join_pi(true);
    s.hint = measure(code_bytes);
    if (arm != 's')
        s.join = join_pi(arm == 'o');

    *PI_STATUS = 2;
    MEMORY_BARRIER();
    s.end = SNAPSHOT(landing_end);
    return s;
}

static unsigned do_case(Landing l, char arm, unsigned id, unsigned code_bytes)
{
    const bool active = arm != 'i';
    memset((void *)(pi_destination - LAND_GUARD), 0xa5, FULL + 2 * LAND_GUARD);
    reset_cold();
    open_profile();
    const LandingSample s = run_window(l, arm, code_bytes);
    const bool restored = close_profile();
    all_restored &= restored;

    transfer(GUARD_AT, dmem_guard, sizeof dmem_guard, true);
    data_cache_hit_invalidate(dmem_guard, sizeof dmem_guard);
    Errors c = verify(0);
    c.guard += guard_bad((const void *)(0x80000000u + WEIGHT_AT - LAND_GUARD), LAND_GUARD);
    c.guard += guard_bad((const void *)(0x80000000u + WEIGHT_AT + WEIGHT_BYTES), LAND_GUARD);
    c.guard += guard_bad(dmem_guard, sizeof dmem_guard);
    const CarrierErrors p = inspect(pi_destination, l, active);
    const bool ok = restored && passed(c) && !p.data && !p.guard;

    emit_profile(id, restored);
    debugf("V6HL,CASE,id=%u,shape=%c,arm=%c,first=%u,bytes=%u,wall=%u\n",
           id, l.name, arm, (unsigned)(id == 0), active ? l.bytes : 0, s.end - s.start);
    debugf("V6HL,STAMP,id=%u,start=%u,len_lo=%u,len_hi=%u,hint_start=%u,act_end=%u,setup_end=%u,work_end=%u,drain_end=%u,rank_end=%u,end=%u\n",
           id, s.start, s.len_lo, s.len_hi, s.hint.start, s.hint.act,
           s.hint.setup, s.hint.work, s.hint.drain, s.hint.end, s.end);
    debugf("V6HL,PI,id=%u,join_lo=%u,join_hi=%u,first=0x%08x,final=0x%08x,polls=%u,busy_lo=%u,idle_hi=%u\n",
           id, s.join.lo, s.join.hi, s.join.first, s.join.final, s.join.polls, s.join.busy_lo, s.join.hi);
    debugf("V6HL,CHECK,id=%u,rank=%u/%u/%u/%u/%u/%u/%u/%u,act_bad=%u,partial_bad=%u,dot_bad=%u,score_bad=%u,rank_bad=%u,guard_bad=%u,pi_bad=%u,pi_guard=%u,ok=%u\n",
           id, out.ids[0], out.ids[1], out.ids[2], out.ids[3], out.ids[4], out.ids[5],
           out.ids[6], out.ids[7], c.act, c.partial, c.dot, c.score, c.rank, c.guard, p.data, p.guard,
           (unsigned)ok);
    return !ok;
}

int main(void)
{
    const unsigned code_bytes = (uintptr_t)code_end - (uintptr_t)code_start;
    t64_crash_recovery_install();
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_init("v6_hint_landing", "v6hl28");
    t64_status_update(&(t64_status_data){.phase="V6 hint landing"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (code_bytes != 352)
        fail("imem_extent");
    if (!reserve_destination() || !pipe_profile_init())
        fail("setup");
    for (unsigned i = 0; i < sizeof landings / sizeof *landings; ++i)
        if (!valid_landing(landings[i]))
            fail("landing_geometry");
    debugf("V6HL,BOOT,build=v6hl28,memory=%u,schema=1,cases=%u\n",
           (unsigned)get_memory_size(), LAND_CASES);
    debugf("V6HL,PLAN,shape=v/u/q,arms=isoosi,rows=24,cols=768,k=8,code_bytes=%u\n", code_bytes);
    for (unsigned i = 0; i < sizeof landings / sizeof *landings; ++i) {
        const Landing l = landings[i];
        debugf("V6HL,LAND,shape=%c,bytes=%u,cart=0x%08x,dram=0x%08x\n",
               l.name, l.bytes, CARRIER_AT + l.offset, l.dst);
    }
    memset((void *)(0x80000000u + WEIGHT_AT - LAND_GUARD), 0xa5, LAND_GUARD);
    memset((void *)(0x80000000u + WEIGHT_AT + WEIGHT_BYTES), 0xa5, LAND_GUARD);
    fixture_pack(0);
    unsigned id = 0, errors = 0;
    for (unsigned i = 0; i < sizeof landings / sizeof *landings; ++i)
        for (unsigned j = 0; ARMS[j]; ++j)
            errors += do_case(landings[i], ARMS[j], id++, code_bytes);

    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6HL,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(), id, errors, (unsigned)all_restored);
    hold();
}
