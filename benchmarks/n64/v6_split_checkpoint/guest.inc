
typedef struct {
    unsigned issue, len, wr, join;
} part_time;

typedef struct {
    unsigned start, work_start, seam, probe_lo, probe_hi, resume, work_end, end;
    unsigned probe, terminal, ack_mid, ack_end;
    part_time high, low;
    bool hit;
} sample;

/* Run all slabs for 32 complete rows. The accepted dual loop and its ordered
 * reduction are preserved within each half. At return both SP queues and
 * both trailing reductions have drained, so PI has a safe CPU checkpoint. */
static __attribute__((noinline,noclone)) void sweep_half(shape p, unsigned half)
{
    const placement *m = &dual6;
    submit(m->a[0],act_ptr(p,0),m->act,false);
    wait_sp(DMA_FLAGS,0);
    submit(m->w[0],weight_ptr(p,half_tile(half,0)),m->tile,false);
    wait_sp(DMA_FLAGS,0);
    for (unsigned i = 0; i < HALF_SWEEP; ++i) {
        const unsigned next = i+1;
        const unsigned bank = weight_bank(i);
        launch(m,i/HALF_TILES,bank);
        if (next < HALF_SWEEP)
            submit(m->w[bank^1u],weight_ptr(p,half_tile(half,next)),m->tile,false);
        if (i)
            return_tile(m,bank^1u,half_tile(half,i-1));
        if (next == HALF_TILES)
            submit(m->a[1],act_ptr(p,1),m->act,false);
        if (i >= 2)
            reduce(p,half_tile(half,i-2));
        wait_sp(RSP_DONE | DMA_FLAGS,RSP_DONE);
        if (i)
            invalidate(m,half_tile(half,i-1));
    }
    const unsigned last = half_tile(half,HALF_SWEEP-1);
    return_tile(m,1,last);
    reduce(p,half_tile(half,HALF_SWEEP-2));
    wait_sp(RSP_DONE | DMA_FLAGS,RSP_DONE);
    invalidate(m,last);
    reduce(p,last);
}

static __attribute__((noinline,noclone)) void issue_part(part_time *part, bool high)
{
    const unsigned n = high ? HIGH : LOW;
    part->issue = count();
    *PI_DRAM_ADDR = TARGET+(high ? LOW : 0);
    *PI_CART_ADDR = CART+SEAM-(high ? 0 : LOW);
    part->wr = n-1;
    MEMORY_BARRIER();
    *PI_WR_LEN = part->wr;
    MEMORY_BARRIER();
    part->len = count();
}

static unsigned wait_pi(unsigned first, unsigned start)
{
    unsigned status = first;
    while (status&3u) {
        if (count()-start > TICKS_FROM_MS(250))
            fail("pi_timeout");
        status = *PI_STATUS;
    }
    if (status&4u)
        fail("pi_error");
    return status;
}

static inline void retire(part_time *part)
{
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    part->join = count();
}

static __attribute__((noinline,noclone)) sample measure(shape p, char arm)
{
    if (!profile_pi_idle())
        fail("pi_preflight");
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    sample t = {.ack_mid=ACK_START};
    t.start = count();
    issue_part(&t.high,true);
    t.work_start = count();
    if (arm == 'u') {
        sweep(p,&dual6);
    } else {
        sweep_half(p,0);
        t.seam = count();
        if (arm == 'c') {
            t.probe_lo = count();
            t.probe = *PI_STATUS;
            t.probe_hi = count();
            if (t.probe&4u)
                fail("checkpoint_status");
            t.hit = try_low(t.probe);
            if (t.hit) {
                retire(&t.high);
                issue_part(&t.low,false);
            }
        }
        t.resume = count();
        sweep_half(p,1);
    }
    t.work_end = count();
    t.terminal = *PI_STATUS;
    wait_pi(t.terminal,t.work_end);
    if (!t.hit) {
        retire(&t.high);
        issue_part(&t.low,false);
        wait_pi(*PI_STATUS,t.low.len);
    }
    retire(&t.low);
    t.ack_end = ACK_START+CAPACITY;
    t.end = count();
    return t;
}

static void report_case(unsigned id, char arm, sample t, bool restored,
                        unsigned dmem, unsigned input, checks cmp)
{
    unsigned pi = 0, guards = cmp.guards;
    for (unsigned i = 0; i < CAPACITY; ++i)
        pi += pi_destination[i] != expected_packet[i];
    for (unsigned i = 0; i < GUARD; ++i) {
        guards += pi_destination[(int)i-GUARD] != 0xa5;
        guards += pi_destination[CAPACITY+i] != 0xa5;
    }
    const bool ok = restored && !(dmem|input|cmp.raw|cmp.logits|guards|pi);
    emit_profile(id,restored);
    debugf("V6CP,CASE,id=%u,arm=%c,warm=%u,hit=%u,total=%u\n",
           id,arm,id>=2,t.hit,t.end-t.start);
    debugf("V6CP,STAMP,id=%u,start=%u,work_start=%u,seam=%u,probe_lo=%u,probe_hi=%u,resume=%u,work_end=%u,end=%u\n",
           id,t.start,t.work_start,t.seam,t.probe_lo,t.probe_hi,t.resume,t.work_end,t.end);
    debugf("V6CP,PI,id=%u,high_issue=%u,high_len=%u,high_wr=%u,high_join=%u,low_issue=%u,low_len=%u,low_wr=%u,low_join=%u,probe=0x%08x,terminal=0x%08x,ack_mid=%u,ack_end=%u\n",
           id,t.high.issue,t.high.len,t.high.wr,t.high.join,t.low.issue,t.low.len,t.low.wr,t.low.join,
           t.probe,t.terminal,t.ack_mid,t.ack_end);
    debugf("V6CP,CHECK,id=%u,raw_bad=%u,logit_bad=%u,guard_bad=%u,dmem_bad=%u,input_bad=%u,pi_bad=%u,ok=%u\n",
           id,cmp.raw,cmp.logits,guards,dmem,input,pi,ok);
    if (!ok)
        fail("oracle");
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_split_checkpoint","v6splitcp1");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 split checkpoint"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!reserve_destination() || !pipe_profile_init())
        fail("setup");
    const shape p = shapes[0];
    make_packet(true);
    if (!select_format(p,true))
        fail("successor_scale");
    memcpy(expected_packet,packed.q6,CAPACITY);

    const unsigned prep_start = count();
    make_packet(false);
    if (!select_format(p,true))
        fail("resident_scale");
    data_cache_hit_writeback(&packed,CAPACITY);
    data_cache_hit_writeback(acts6,p.slabs*dual6.act);
    const unsigned setup_start = count();
    submit(0x1000,q6_start,(unsigned)(q6_end-q6_start),false);
    wait_sp(DMA_FLAGS,0);
    const unsigned prep_end = count();
    reference(p);
    const uint32_t input = input_digest(p,&dual6,CAPACITY);

    debugf("V6CP,BOOT,build=v6splitcp1,memory=%u,schema=1,cases=%u\n",
           (unsigned)get_memory_size(),CASES);
    debugf("V6CP,PLAN,arms=%s,rows=64,cols=512,tiles=16,cut=32,high=14336,low=12544,cart_high=0x100a0000,cart_low=0x1009cf00,dram=0x00600040\n",
           arms);
    debugf("V6CP,PREP,repack_act=%u,imem=%u\n",setup_start-prep_start,prep_end-setup_start);
    for (unsigned id = 0; id < CASES; ++id) {
        /* Landing is inspected only through KSEG1. No CPU or SP reader is
         * live there, and no cached destination alias is touched. */
        memset((void *)(pi_destination-GUARD),0xa5,CAPACITY+2*GUARD);
        MEMORY_BARRIER();
        poison();
        data_cache_hit_writeback_invalidate(returned,sizeof returned);
        poison_dmem();
        submit(CONST_AT,q6_const,sizeof q6_const,false);
        wait_sp(DMA_FLAGS,0);
        open_profile();
        const sample t = measure(p,arms[id]);
        const bool restored = close_profile();
        all_restored &= restored;
        report_case(id,arms[id],t,restored,dmem_check(p,&dual6,tile_count(p)),
                    input_digest(p,&dual6,CAPACITY) != input,verify(p));
        ++completed;
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification="PASS"});
    debugf("V6CP,END,mode=%s,cases=%u,errors=0,restored=%u\n",
           pipe_profile_mode(),completed,all_restored);
    hold();
}
