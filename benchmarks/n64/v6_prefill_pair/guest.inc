typedef struct { unsigned start, prime_end, tail_start, end; } endpoints;
typedef struct { unsigned full, full_n, join, join_n; } waits;
static waits observed;
static bool diagnostic;

static __attribute__((noinline)) void wait_slow(unsigned mask, unsigned target)
{
    const unsigned start = count();
    while ((*SP_STATUS & mask) != target)
        if (count()-start > TICKS_FROM_MS(250))
            fail("sp_timeout");
    if (diagnostic) {
        const unsigned elapsed = count()-start;
        if (mask == SP_STATUS_DMA_FULL) {
            observed.full += elapsed;
            ++observed.full_n;
        } else {
            observed.join += elapsed;
            ++observed.join_n;
        }
    }
}

static inline void wait_sp(unsigned mask, unsigned target)
{
    if ((*SP_STATUS & mask) != target)
        wait_slow(mask,target);
}

static inline void submit(unsigned sp, const void *ram, unsigned bytes, bool output)
{
    wait_sp(SP_STATUS_DMA_FULL,0);
    *SP_DMA_SPADDR = sp;
    *SP_DMA_RAMADDR = PhysicalAddr(ram);
    if (output)
        *SP_DMA_WRLEN = bytes-1;
    else
        *SP_DMA_RDLEN = bytes-1;
}

static inline void issue(const launch_step *s)
{
    SP_DMEM[PAIR_CONFIG/4] = activation_dm[s->a_bank];
    SP_DMEM[PAIR_CONFIG/4+1] = weight_dm[s->w_bank];
    SP_DMEM[PAIR_CONFIG/4+2] = output_dm[s->o_bank];
    SP_DMEM[PAIR_CONFIG/4+3] = 8;
    *SP_PC = 0;
    *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                 SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR;
}

static inline void return_tile(const launch_step *s)
{
    submit(output_dm[s->o_bank],result_slot(s)->words,Q4_OUT,true);
}

static inline void invalidate(const launch_step *s)
{
    data_cache_hit_invalidate(result_slot(s)->words,Q4_OUT);
}

static __attribute__((noinline,noclone)) endpoints sweep(shape p, const schedule *sc)
{
    const unsigned n = sc->launches;
    const launch_step *steps = sc->steps;
    const unsigned start = STAMP(start);
    submit(activation_dm[steps[0].a_bank],activation_ptr(steps[0].activation),sizeof(act4),false);
    wait_sp(DMA_FLAGS,0);
    submit(weight_dm[steps[0].w_bank],packed.q4[steps[0].tile].bytes,Q4_DMA,false);
    wait_sp(DMA_FLAGS,0);
    const unsigned prime_end = STAMP(prime_end);
    for (unsigned i = 0; i < n; ++i) {
        const launch_step *s = &steps[i];
        issue(s);
        if (s->load_weight != NONE)
            submit(weight_dm[s->w_bank^1],packed.q4[s->load_weight].bytes,Q4_DMA,false);
        if (i)
            return_tile(s-1);
        if (s->load_activation != NONE)
            submit(activation_dm[s->a_bank^1],activation_ptr(s->load_activation),sizeof(act4),false);
        if (i >= 2)
            reduce_step(p,s-2);
        wait_sp(RSP_DONE | DMA_FLAGS,RSP_DONE);
        if (i)
            invalidate(s-1);
    }
    const unsigned tail_start = STAMP(tail_start);
    const launch_step *last = &steps[n-1];
    return_tile(last);
    reduce_step(p,last-1);
    wait_sp(DMA_FLAGS,0);
    invalidate(last);
    reduce_step(p,last);
    const unsigned end = STAMP(end);
    MEMORY_BARRIER();
    return (endpoints){start,prime_end,tail_start,end};
}

static unsigned canary(unsigned off)
{
    return 0x51c0b17du ^ (off * 0x9e3779b9u);
}

static bool within(unsigned off, unsigned base, unsigned bytes)
{
    return off >= base && off-base < bytes;
}

static unsigned check_dmem(const launch_step *last)
{
    unsigned errors = 0;
    for (unsigned off = 0; off < PAIR_DMEM; off += 4) {
        bool owned = within(off,PAIR_CONST,sizeof q4_const) || within(off,PAIR_CONFIG,16);
        for (unsigned b = 0; b < 2; ++b)
            owned |= within(off,activation_dm[b],sizeof(act4)) ||
                     within(off,weight_dm[b],Q4_DMA) || within(off,output_dm[b],Q4_OUT);
        if (!owned)
            errors += SP_DMEM[off/4] != canary(off);
    }
    for (unsigned i = 0; i < sizeof q4_const; i += 4) {
        uint32_t want;
        memcpy(&want,(const uint8_t *)q4_const+i,sizeof want);
        errors += SP_DMEM[(PAIR_CONST+i)/4] != want;
    }
    errors += (SP_DMEM[PAIR_CONFIG/4] != activation_dm[last->a_bank]) +
              (SP_DMEM[PAIR_CONFIG/4+1] != weight_dm[last->w_bank]) +
              (SP_DMEM[PAIR_CONFIG/4+2] != output_dm[last->o_bank]) +
              (SP_DMEM[PAIR_CONFIG/4+3] != 8);
    return errors;
}

static uint32_t digest(const void *data, unsigned bytes, uint32_t h)
{
    const volatile uint8_t *p = UncachedAddr(data);
    for (unsigned i = 0; i < bytes; ++i)
        h = (h ^ p[i])*16777619u;
    return h;
}

static uint32_t input_digest(shape p)
{
    return digest(act_rows,sizeof act_rows,
                  digest(&packed,tile_count(p)*sizeof(tile4),2166136261u));
}

int main(void)
{
    static const char arms[] = "srrssr";
    t64_crash_recovery_install();
    t64_status_init("v6_prefill_pair","v6pair27");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Q4 prefill pair"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    debugf("V6M,BOOT,build=v6pair27,memory=%u\n",(unsigned)get_memory_size());
    debugf("V6M,PLAN,shapes=gate4/up4/dn4,arms=s/r/r/s,diag=s/r,rows=2,pi=0\n");
    submit(0x1000,q4_start,(unsigned)(q4_end-q4_start),false);
    wait_sp(DMA_FLAGS,0);

    for (unsigned k = 0; k < sizeof shapes/sizeof *shapes; ++k) {
        const shape p = shapes[k];
        fixture_kind = k;
        prepare_rows(p);
        if (!memcmp(act_rows[0],act_rows[1],p.slabs*sizeof(act4)) ||
            !memcmp(expected_rows[0],expected_rows[1],p.rows*sizeof(float)))
            fail("row_alias");
        data_cache_hit_writeback(&packed,tile_count(p)*sizeof(tile4));
        data_cache_hit_writeback(act_rows,sizeof act_rows);
        const uint32_t input_before = input_digest(p);
        for (unsigned j = 0; j < sizeof arms-1; ++j) {
            const bool reuse = arms[j] == 'r';
            const schedule sc = plan(p,reuse);
            if (!plan_valid(p,reuse,&sc))
                fail("lease");
            diagnostic = false;
            for (fixture_row = 0; fixture_row < 2; ++fixture_row)
                poison();
            data_cache_hit_writeback_invalidate(returned_rows,sizeof returned_rows);
            for (unsigned off = 0; off < PAIR_DMEM; off += 4)
                SP_DMEM[off/4] = canary(off);
            submit(PAIR_CONST,q4_const,sizeof q4_const,false);
            wait_sp(DMA_FLAGS,0);
            if (*PI_STATUS & 3u)
                fail("pi_busy_before");
            observed = (waits){0};
            diagnostic = j >= 4;
            const endpoints t = sweep(p,&sc);
            if (*PI_STATUS & 3u)
                fail("pi_busy_after");

            unsigned raw_errors = 0, logit_errors = 0, rd = 0;
            for (fixture_row = 0; fixture_row < 2; ++fixture_row) {
                const checks c = verify(p);
                raw_errors += c.raw;
                logit_errors += c.logits;
                rd += c.guards;
            }
            const unsigned dm = check_dmem(&sc.steps[sc.launches-1]);
            const unsigned input = input_digest(p) != input_before;
            const unsigned errors = raw_errors+logit_errors+rd+dm+input;
            debugf("V6M,CASE,id=%u,shape=%s,arm=%c,diag=%u,tiles=%u,acts=%u,weights=%u,returns=%u,"
                   "start=%u,prime_end=%u,tail_start=%u,end=%u\n",
                   completed,p.name,arms[j],(unsigned)diagnostic,sc.launches,sc.activations,sc.weights,
                   sc.launches,t.start,t.prime_end,t.tail_start,t.end);
            debugf("V6M,CHECK,id=%u,raw=%u,logits=%u,errors=%u,rd=%u,dm=%u,input=%u\n",
                   completed,sc.launches*16,2*p.rows,errors,rd,dm,input);
            if (diagnostic)
                debugf("V6M,WAIT,id=%u,full=%u,full_n=%u,join=%u,join_n=%u\n",
                       completed,observed.full,observed.full_n,observed.join,observed.join_n);
            if (errors) {
                debugf("V6M,FAIL,reason=oracle,raw=%u,logits=%u\n",raw_errors,logit_errors);
                finish(errors);
            }
            ++completed;
        }
    }
    finish(0);
}
#endif
