extern const uint8_t q4_start[], q4_end[];
static _Alignas(16) const uint16_t q4_constants[8] = {0x0f00, 16, 256, 1};
static volatile uint8_t *landing[2];

typedef struct {
    slot gate[RANKS][GATE_TILES];
    slot down[RANKS][BANDS][DOWN_TILES];
} Returns;

typedef struct {
    uint8_t before[GUARD];
    float plane[RANKS][WIDTH];
    uint8_t after[GUARD];
} LogicalOutput;

static _Alignas(64) Returns raw_return;
static _Alignas(64) LogicalOutput outputs;
static _Alignas(64) float gate_result[RANKS][BAND_ROWS], residual[WIDTH];

typedef struct {
    unsigned key, cart, dram, bytes, issue, len_lo, len_hi, join_lo, join_hi,
             first, final, polls;
} Transfer;

typedef struct {
    unsigned logical, bind, gate_start, gate_end, down_start,
             stage_start, terminal_start, terminal_end, end;
} Rank;

typedef struct {
    unsigned start, select_end, combine_start, end, order;
    Rank rank[RANKS];
    Transfer pi[RANKS][2];
} Case;

static bool reserve_landings(void)
{
    const unsigned vi = *(volatile uint32_t *)0xa4400004u;
    if (get_memory_size() != 8388608 || !vi || vi > D0 - GUARD - 320u * 512u * 4u)
        return false;
    const unsigned size = 0x500000;
    uint8_t *lease = malloc_uncached_aligned(GUARD, size);
    if (!lease)
        return false;
    const unsigned start = PhysicalAddr(lease);
    if (start > D0 - GUARD || start + size < D1 + DOWN_BYTES + GUARD)
        return false;
    landing[0] = lease + (D0 - start);
    landing[1] = lease + (D1 - start);
    debugf("V6RT,LAYOUT,lease=0x%08x,limit=0x%08x,vi=0x%08x,parity0=0x%08x,parity1=0x%08x,planes=0x%08x\n",
           start, start + size, vi, D0, D1, (unsigned)PhysicalAddr(outputs.plane));
    return true;
}

static void launch_pi(Transfer *t, bool gate, unsigned logical)
{
    t->key = keys[logical];
    t->cart = cart_addr(gate, logical);
    t->dram = dram_addr(gate);
    t->bytes = band_bytes(gate);
    t->issue = count();
    if (*PI_STATUS & 7u)
        fail("pi_issue");
    *PI_DRAM_ADDR = t->dram;
    *PI_CART_ADDR = t->cart;
    MEMORY_BARRIER();
    t->len_lo = count();
    *PI_WR_LEN = t->bytes - 1;
    MEMORY_BARRIER();
    t->len_hi = count();
}

static void join_pi(Transfer *t)
{
    t->join_lo = count();
    unsigned current = *PI_STATUS;
    t->first = current;
    unsigned polls = 1;
    while ((current & 3u) && !(current & 4u)) {
        if (count() - t->join_lo > TICKS_FROM_MS(250))
            fail("pi_timeout");
        current = *PI_STATUS;
        ++polls;
    }
    t->join_hi = count();
    if (current & 4u)
        fail("pi_error");
    t->polls = polls;
    t->final = current;
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    data_cache_hit_invalidate(CachedAddr(0x80000000u + t->dram), t->bytes);
}

static void check_rsp_halt(void)
{
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    const unsigned start = count();
    while ((*SP_STATUS & done) != done)
        if (count() - start > TICKS_FROM_MS(250))
            fail("sp_exec");
}

/* The incumbent single bank overlaps only reduction of the previous tile.
   Each band's returned slices stay in their guarded slots for off-clock checks. */
static __attribute__((noinline)) void consume(unsigned n, const tile4 *weight, unsigned act,
                                               slot *result, float *dest)
{
    memset(dest, 0, BAND_ROWS * sizeof *dest);
    for (unsigned i = 0; i < n; ++i) {
        if (!(i % 8))
            dma(0, &fixture.activation[act][i/8], sizeof(act4), false);
        dma(0x640, weight[i].bytes, Q4_DMA, false);
        SP_DMEM[CONFIG/4] = 0;
        SP_DMEM[CONFIG/4+1] = 0x640;
        SP_DMEM[CONFIG/4+2] = 0xe00;
        SP_DMEM[CONFIG/4+3] = 8;
        *SP_PC = 0;
        *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                     SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR;
        if (i) {
            const unsigned prev = i-1;
            reduce4(dest+(prev%8)*8, &result[prev], weight[prev].halves+Q4_DMA/2,
                    fixture.scale[act][prev/8]);
        }
        check_rsp_halt();
        dma(0xe00, result[i].words, 64, true);
        data_cache_hit_invalidate(result[i].words, 64);
    }
    const unsigned last = n - 1;
    reduce4(dest+(last%8)*8, &result[last], weight[last].halves+Q4_DMA/2,
            fixture.scale[act][last/8]);
}

static const tile4 *cached_landing(unsigned parity)
{
    return CachedAddr(landing[parity]);
}

static __attribute__((noinline,noclone)) void measured(char arm, Case *c)
{
    c->start = count();
    const unsigned order = choose(arm);
    c->select_end = count();
    c->order = order;
    for (unsigned i = 0; i < RANKS; ++i) {
        Rank *r = &c->rank[i];
        r->bind = count();
        const unsigned logical = arm == 'c' ? i : (order >> (2*i)) & 3u;
        r->logical = logical;
        float *plane = outputs.plane[logical];

        if (!i) {
            launch_pi(&c->pi[i][0], true, logical);
            join_pi(&c->pi[i][0]);
        }
        r->gate_start = count();
        consume(GATE_TILES, cached_landing(0), RANKS, raw_return.gate[logical],
                gate_result[logical]);
        r->gate_end = count();

        r->down_start = count();
        for (unsigned b = 0; b < BANDS-1; ++b)
            consume(DOWN_TILES, fixture.down_weights[logical][b], logical,
                    raw_return.down[logical][b], plane+b*BAND_ROWS);
        r->stage_start = count();
        launch_pi(&c->pi[i][1], false, logical);
        join_pi(&c->pi[i][1]);

        if (i + 1 < RANKS) {
            const unsigned next = arm == 'c' ? i+1 : (order >> (2*(i+1))) & 3u;
            launch_pi(&c->pi[i+1][0], true, next);
        }
        r->terminal_start = count();
        consume(DOWN_TILES, cached_landing(1), logical, raw_return.down[logical][BANDS-1],
                plane+(BANDS-1)*BAND_ROWS);
        r->terminal_end = count();
        if (i + 1 < RANKS)
            join_pi(&c->pi[i+1][0]);
        r->end = count();
    }
    c->combine_start = count();
    combine(residual, outputs.plane);
    c->end = count();
}

static unsigned poison_bad(const volatile uint8_t *p, unsigned size)
{
    unsigned bad = 0;
    for (unsigned i = 0; i < size; ++i)
        bad += p[i] != 0xa5;
    return bad;
}

static unsigned packet_bad(bool gate, unsigned logical)
{
    const volatile uint8_t *mem = landing[!gate];
    const uint8_t *want = (const uint8_t *)source_packet(gate, logical);
    unsigned bad = 0;
    for (unsigned i = 0; i < band_bytes(gate); ++i)
        bad += mem[i] != want[i];
    return bad;
}

static unsigned landing_guard_bad(bool gate)
{
    const volatile uint8_t *p = landing[!gate];
    return poison_bad(p-GUARD, GUARD) + poison_bad(p+band_bytes(gate), GUARD);
}

static void preflight(void)
{
    open_profile();
    for (unsigned r = 0; r < RANKS; ++r)
        for (unsigned g = 0; g < 2; ++g) {
            const bool gate = g != 0;
            memset((void *)(landing[!gate]-GUARD), 0xa5, band_bytes(gate)+2*GUARD);
            Transfer p;
            launch_pi(&p, gate, r);
            join_pi(&p);
            if (packet_bad(gate, r) || landing_guard_bad(gate))
                fail("carrier_preflight");
        }
    if (!close_profile())
        fail("preflight_restore");
}

static unsigned compare_floats(const float *a, const float *b, unsigned n)
{
    unsigned bad = 0;
    for (unsigned i = 0; i < n; ++i)
        bad += bits(a[i]) != bits(b[i]);
    return bad;
}

static void raw_check(const slot *results, const Dot *oracle_data, unsigned n,
                      unsigned *raw_bad, unsigned *guard_bad)
{
    for (unsigned t = 0; t < n; ++t) {
        for (unsigned p = 0; p < 2; ++p)
            for (unsigned l = 0; l < LANES; ++l)
                *raw_bad += value(&results[t], p, l) != oracle_data[t].raw[p][l];
        *guard_bad += poison_bad((const void *)results[t].before, sizeof results[t].before);
        *guard_bad += poison_bad((const void *)results[t].after, sizeof results[t].after);
    }
}

static void reset_case(void)
{
    for (unsigned g = 0; g < 2; ++g)
        memset((void *)(landing[!g]-GUARD), 0xa5, band_bytes(g)+2*GUARD);
    memset(&raw_return, 0xa5, sizeof raw_return);
    data_cache_hit_writeback_invalidate(&raw_return, sizeof raw_return);
    memset(&outputs, 0xa5, sizeof outputs);
    memset(gate_result, 0xa5, sizeof gate_result);
    for (unsigned i = 0; i < WIDTH; ++i)
        residual[i] = residual_word(i);
    data_cache_hit_writeback_invalidate(&outputs, sizeof outputs);
    data_cache_hit_writeback_invalidate(gate_result, sizeof gate_result);
    data_cache_hit_writeback_invalidate(residual, sizeof residual);
    data_cache_hit_writeback_invalidate(&fixture, sizeof fixture);
    SP_DMEM[0xe40/4] = 0xa5a5a5a5;
    SP_DMEM[0x210/4] = 0xa5a5a5a5;
}

static void report_pi(unsigned id, unsigned s, char kind, const Transfer *p)
{
    debugf("V6RT,PI,id=%u,service=%u,kind=%c,key=%u,cart=0x%08x,dram=0x%08x,bytes=%u,issue=%u,len_lo=%u,len_hi=%u,join_lo=%u,join_hi=%u,first=0x%08x,final=0x%08x,polls=%u\n",
           id, s, kind, p->key, p->cart, p->dram, p->bytes, p->issue, p->len_lo,
           p->len_hi, p->join_lo, p->join_hi, p->first, p->final, p->polls);
}

static unsigned run_case(unsigned id, char arm)
{
    Case c = {0};
    reset_case();
    open_profile();
    measured(arm, &c);
    const bool restored = close_profile();
    all_restored &= restored;
    unsigned raw_bad = 0, plane_bad = 0, gate_bad = 0, mix_bad = 0;
    unsigned guard_bad = poison_bad(outputs.before, GUARD) + poison_bad(outputs.after, GUARD);
    guard_bad += (SP_DMEM[0xe40/4] != 0xa5a5a5a5u) + (SP_DMEM[0x210/4] != 0xa5a5a5a5u);
    guard_bad += landing_guard_bad(true) + landing_guard_bad(false);
    const unsigned last = c.rank[RANKS-1].logical;
    const unsigned pi_bad = packet_bad(true, last) + packet_bad(false, last);

    for (unsigned r = 0; r < RANKS; ++r) {
        raw_check(raw_return.gate[r], fixture.gate_raw[r], GATE_TILES, &raw_bad, &guard_bad);
        gate_bad += compare_floats(gate_result[r], fixture.gates[r], BAND_ROWS);
        for (unsigned b = 0; b < BANDS; ++b)
            raw_check(raw_return.down[r][b], fixture.down_raw[r][b], DOWN_TILES, &raw_bad, &guard_bad);
        plane_bad += compare_floats(outputs.plane[r], fixture.planes[r], WIDTH);
    }
    for (unsigned i = 0; i < WIDTH; ++i) {
        const float p0 = prob[0] * fixture.planes[0][i];
        const float p1 = prob[1] * fixture.planes[1][i];
        const float p2 = prob[2] * fixture.planes[2][i];
        const float p3 = prob[3] * fixture.planes[3][i];
        const float want = residual_word(i) + ((((0.0f + p0) + p1) + p2) + p3);
        mix_bad += bits(residual[i]) != bits(want);
    }
    const bool ok = restored && !(raw_bad || plane_bad || gate_bad || mix_bad || pi_bad || guard_bad)
                    && c.order == (arm == 'd' ? 180 : IDENTITY);
    emit_profile(id, restored);
    debugf("V6RT,CASE,id=%u,arm=%c,first=%u,order=%u\n", id, arm, (unsigned)(id == 0), c.order);
    debugf("V6RT,STAMP,id=%u,start=%u,select_end=%u,combine_start=%u,end=%u\n",
           id, c.start, c.select_end, c.combine_start, c.end);
    for (unsigned s = 0; s < RANKS; ++s) {
        const Rank *r = &c.rank[s];
        debugf("V6RT,RANK,id=%u,service=%u,logical=%u,key=%u,bind=%u,gate_start=%u,gate_end=%u,down_start=%u,stage_start=%u,terminal_start=%u,terminal_end=%u,end=%u\n",
               id, s, r->logical, keys[r->logical], r->bind, r->gate_start, r->gate_end, r->down_start,
               r->stage_start, r->terminal_start, r->terminal_end, r->end);
        report_pi(id, s, 'g', &c.pi[s][0]);
        report_pi(id, s, 'd', &c.pi[s][1]);
    }
    debugf("V6RT,CHECK,id=%u,raw_bad=%u,plane_bad=%u,gate_bad=%u,mix_bad=%u,pi_bad=%u,guard_bad=%u,ok=%u\n",
           id, raw_bad, plane_bad, gate_bad, mix_bad, pi_bad, guard_bad, (unsigned)ok);
    return !ok;
}

int main(void)
{
    t64_crash_recovery_install();
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_init("v6_rank_transition", "v6rt28");
    t64_status_update(&(t64_status_data){.phase="V6 rank transition"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!geometry() || !pipe_profile_init())
        fail("setup");
    debugf("V6RT,BOOT,build=v6rt28,memory=%u,schema=1,cases=%u\n",
           (unsigned)get_memory_size(), (unsigned)(sizeof ARMS-1));
    debugf("V6RT,PLAN,arms=%s,keys=4/18/17/11,depths=4/4/3/4,rows=768,down=512,gate=768,bands=12\n", ARMS);
    if (!reserve_landings())
        fail("landing_lease");
    prepare_fixture();
    preflight();
    const unsigned code_size = (unsigned)((uintptr_t)q4_end-(uintptr_t)q4_start);
    if (!code_size || code_size > 4096 || (code_size & 7u))
        fail("imem_extent");
    dma(0x1000, q4_start, code_size, false);
    dma(0xfa0, q4_constants, sizeof q4_constants, false);
    unsigned errors = 0;
    for (unsigned i = 0; ARMS[i]; ++i)
        errors += run_case(i, ARMS[i]);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6RT,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(), (unsigned)(sizeof ARMS-1), errors, (unsigned)all_restored);
    hold();
}
