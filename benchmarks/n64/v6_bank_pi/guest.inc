
typedef struct {
    raw_count raw;
    endpoints sp;
    unsigned len, len_end, first, last, final, busy_lo, idle_hi;
    bool busy;
} observation;

static pipe_profile profile;
static bool owned_profile, saved_pi_irq;
static bool all_restored = true;
static unsigned window_start, window_count;
static volatile uint8_t *pi_destination;
static uint8_t expected_packet[CAPACITY];

static bool close_profile(void)
{
    if (!owned_profile)
        return true;
    if (!profile_pi_idle())
        profile_reset_pi();
    bool ok = pipe_profile_leave(&profile);
    if (!ok)
        pipe_profile_recover();
    if (!profile_pi_idle() || t64_pi_read() != profile_boot || profile_arming)
        for (;;) {}
    set_PI_interrupt(saved_pi_irq);
    owned_profile = false;
    window_count = count()-window_start;
    return ok && profile.restored == profile_boot &&
        (profile_supported
         ? profile.data == PIPE_C_TUNED && (profile.fast_on >> 16) == 0x5b06 &&
           (profile.fast_end >> 16) == 0x5b06 && (profile.fast_off >> 16) == 0x5b00
         : profile.data == profile_boot);
}

static void hold(void) __attribute__((noreturn));
static void hold(void)
{
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}

static void fail(const char *why)
{
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
    MEMORY_BARRIER();
    close_profile();
    debugf("V6B,FAIL,reason=%s\n",why);
    hold();
}

static void open_profile(void)
{
    if (owned_profile)
        fail("profile_overlap");
    profile = (pipe_profile){0};
    window_start = count();
    saved_pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    owned_profile = true;
    if (!pipe_profile_enter(&profile))
        fail("profile_enter");
}

static bool reserve_destination(void)
{
    unsigned memory = get_memory_size();
    unsigned vi = *(volatile uint32_t *)0xa4400004u;
    if (memory != 8388608 || !vi || vi > TARGET-GUARD-320u*512u*4u)
        return false;
    uint8_t *lease = malloc_uncached_aligned(GUARD,RESERVATION);
    if (!lease)
        return false;
    unsigned phys = PhysicalAddr(lease);
    if ((phys & (GUARD-1u)) || phys > TARGET-GUARD ||
        phys+RESERVATION > memory-0x40000u)
        return false;
    pi_destination = lease+(TARGET-phys);
    return true;
}

static unsigned inspect_packet(unsigned bytes)
{
    unsigned bad = 0;
    for (int i = -GUARD; i < CAPACITY+GUARD; ++i) {
        unsigned want = (i >= 0 && (unsigned)i < bytes) ? expected_packet[i] : 0xa5;
        bad += pi_destination[i] != want;
    }
    return bad;
}

static __attribute__((noinline,noclone)) observation measure(shape p, const placement *m,
                                                             unsigned k, unsigned bytes)
{
    if (!profile_pi_idle() || (bytes && !valid_geometry(k,bytes)))
        fail("pi_preflight");
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    observation c = {0};
    unsigned len_reg = bytes ? bytes-1 : 0;
    __asm__ volatile ("" : "+r"(len_reg) :: "memory");
    const unsigned start = SNAPSHOT(start);
    if (bytes) {
        *PI_DRAM_ADDR = TARGET;
        *PI_CART_ADDR = CART+source_addr(k);
        MEMORY_BARRIER();
        c.len = count()-start;
        *PI_WR_LEN = len_reg;
        MEMORY_BARRIER();
        c.len_end = count()-start;
    }
    unsigned seen = count();
    c.first = *PI_STATUS;
    if (c.first & 3u) {
        c.busy = true;
        c.busy_lo = seen-start;
    } else if (bytes) {
        c.idle_hi = count()-start;
    }
    const unsigned work_start = SNAPSHOT(work_start);
    c.sp = sweep(p,m);
    const unsigned end_work = SNAPSHOT(tail_start);
    seen = count();
    c.last = *PI_STATUS;
    c.final = c.last;
    while (c.final & 3u) {
        c.busy = true;
        c.busy_lo = seen-start;
        if (seen-end_work > TICKS_FROM_MS(250))
            fail("pi_timeout");
        seen = count();
        c.final = *PI_STATUS;
    }
    if (bytes && !c.idle_hi)
        c.idle_hi = count()-start;
    if (((c.first|c.last|c.final)&4u) || (!bytes && c.busy))
        fail("pi_status");
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    const unsigned end = SNAPSHOT(end);
    c.raw = (raw_count){start,work_start,end_work,end};
    return c;
}

static void emit_profile(unsigned id, bool ok)
{
    debugf("V6B,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           id,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)profile.data,
           (unsigned)profile.restored,(unsigned)profile.fast_on,(unsigned)profile.fast_end,
           (unsigned)profile.fast_off,window_count,ok);
}

static bool one_case(shape p, const placement *m, unsigned k, unsigned j, char arm,
                     unsigned packed_size, uint32_t before)
{
    unsigned bytes = arm == 'a' ? lengths[k] : 0;
    unsigned tiles = tile_count(p);
    memset((void *)(pi_destination-GUARD),0xa5,CAPACITY+2*GUARD);
    poison();
    data_cache_hit_writeback_invalidate(returned,sizeof returned);
    poison_dmem();
    submit(CONST_AT,p.q6 ? q6_const : q4_const,p.q6 ? sizeof q6_const : sizeof q4_const,false);
    wait_sp(DMA_FLAGS,0);
    open_profile();
    observation c = measure(p,m,k,bytes);
    bool restored = close_profile();
    all_restored &= restored;
    unsigned dmem = dmem_check(p,m,tiles);
    unsigned in_bad = input_digest(p,m,packed_size) != before;
    checks cmp = verify(p);
    unsigned pi_bad = inspect_packet(bytes);
    bool ok = restored && !(dmem|in_bad|cmp.raw|cmp.logits|cmp.guards|pi_bad);

    emit_profile(completed,restored);
    raw_count r = c.raw;
    debugf("V6B,CASE,id=%u,shape=%s,bank=%c,arm=%c,warm=%u,tiles=%u,bytes=%u,issue=%u,work=%u,tail=%u,total=%u\n",
           completed,p.name,m->banks == 2 ? 'd' : 's',arm,j != 0,tiles,bytes,
           r.work_start-r.start,r.tail_start-r.work_start,r.end-r.tail_start,r.end-r.start);
    debugf("V6B,STAMP,id=%u,start=%u,work_start=%u,prime_end=%u,tail_start=%u,work_end=%u,end=%u\n",
           completed,r.start,r.work_start,c.sp.prime_end,c.sp.tail_start,r.tail_start,r.end);
    debugf("V6B,PI,id=%u,len=%u,len_end=%u,first=0x%08x,last=0x%08x,final=0x%08x,busy=%u,busy_lo=%u,idle_hi=%u\n",
           completed,c.len,c.len_end,c.first,c.last,c.final,c.busy,c.busy_lo,c.idle_hi);
    debugf("V6B,CHECK,id=%u,raw=%u,logits=%u,raw_bad=%u,logit_bad=%u,guard_bad=%u,dmem_bad=%u,input_bad=%u,pi_bad=%u,ok=%u\n",
           completed,tiles*(p.q6 ? 8 : 16),p.rows,cmp.raw,cmp.logits,cmp.guards,dmem,in_bad,pi_bad,ok);
    ++completed;
    return ok;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_bank_pi","v6bank27");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 bank PI"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!reserve_destination() || !pipe_profile_init())
        fail("setup");
    debugf("V6B,BOOT,build=v6bank27,memory=%u,schema=1,cases=56\n",(unsigned)get_memory_size());

    unsigned errors = 0;
    for (unsigned k = 0; k < SHAPES; ++k) {
        shape p = shapes[k];
        const placement *base = p.q6 ? &single6 : &single4;
        unsigned packed_size = packed_bytes(p);
        if (!valid_geometry(k,packed_size))
            fail("packet_geometry");
        fixture_salt = salt_case(k,true);
        make_fixture(p);
        repack(p);
        memcpy(expected_packet,&packed,packed_size);

        fixture_salt = salt_case(k,false);
        make_fixture(p);
        unsigned mark = count();
        repack(p);
        data_cache_hit_writeback(&packed,packed_size);
        unsigned repack_time = count()-mark;
        mark = count();
        prepare(p);
        data_cache_hit_writeback((void *)act_ptr(p,0),p.slabs*base->act);
        unsigned act_time = count()-mark;
        mark = count();
        const uint8_t *code_start = p.q6 ? q6_start : q4_start;
        const uint8_t *code_end = p.q6 ? q6_end : q4_end;
        submit(0x1000,code_start,(unsigned)(code_end-code_start),false);
        wait_sp(DMA_FLAGS,0);
        unsigned setup = count()-mark;

        reference(p);
        uint32_t before = input_digest(p,base,packed_size);
        debugf("V6B,PREP,shape=%s,repack=%u,act=%u,setup=%u\n",p.name,repack_time,act_time,setup);
        const char *banks = p.q6 ? "ssssssss" : "ssddddssddssssdd";
        const char *arms = p.q6 ? "iaaiaiia" : "iaaiiaaiaiiaaiia";
        for (unsigned j = 0; arms[j]; ++j) {
            const placement *m = banks[j] == 'd' ? &dual4 : base;
            if (!one_case(p,m,k,j,arms[j],packed_size,before))
                ++errors;
        }
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6B,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(),completed,errors,all_restored);
    hold();
}
