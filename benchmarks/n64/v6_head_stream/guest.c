#include "plan.h"

typedef struct {
    unsigned open, join, work, act, drain, select, cmds, first, wait0, sync;
} band_time;

typedef struct {
    char arm;
    unsigned start, end, prep, cmds, open, join, work, act, drain, select;
    unsigned raw_bad, logit_bad, guard_bad, len_bad, best, best_bits;
    band_time band[MAX_BANDS];
} sample;

static _Alignas(16) slot stream_out[NTILE];
static _Alignas(16) float logits[NROW];
static sample receipts[10];
static unsigned completed;
static pipe_profile profile;
static bool owned, saved_irq;
static volatile uint8_t *lease;
static unsigned pending;

static bool restore(void)
{
    if (!owned)
        return true;
    if (!profile_pi_idle())
        profile_reset_pi();
    bool ok = pipe_profile_leave(&profile);
    if (!ok)
        pipe_profile_recover();
    if (!profile_pi_idle() || t64_pi_read() != profile_boot || profile_arming)
        for (;;) {}
    set_PI_interrupt(saved_irq);
    owned = false;
    return ok && (!profile_supported || (profile.fast_end >> 16) == 0x5b06);
}

static __attribute__((noreturn)) void hold(void)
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
    restore();
    debugf("V6H,FAIL,reason=%s\n",why);
    hold();
}

static uint8_t *ram(unsigned phys)
{
    return (uint8_t *)(uintptr_t)(0xa0000000u | phys);
}

static void *cached(unsigned phys)
{
    return (void *)(uintptr_t)(0x80000000u | phys);
}

static bool reserve(void)
{
    unsigned memory = get_memory_size();
    unsigned vi = *(volatile uint32_t *)0xa4400004u;
    if (memory != 8388608 || !vi || vi > TARGET-GUARD-320u*512u*4u)
        return false;
    lease = malloc_uncached_aligned(GUARD,RESERVATION);
    if (!lease)
        return false;
    unsigned base = PhysicalAddr(lease);
    return !(base & (GUARD-1u)) && base <= TARGET-GUARD &&
           base+RESERVATION >= RESERVATION && base+RESERVATION <= memory-0x40000u;
}

static void poison_parity(void)
{
    for (unsigned parity = 0; parity < 2; ++parity)
        memset(ram(TARGET+parity*STRIDE-GUARD),0xa5,CAPACITY+2*GUARD);
}

static void launch_pi(unsigned src, unsigned dst, unsigned n, unsigned invalidate, band_time *time)
{
    unsigned start = count();
    if (!legal(src,dst,n) || pending || (*PI_STATUS & 7u))
        fail("pi_issue");
    if (invalidate)
        data_cache_hit_invalidate(cached(dst),invalidate);
    *PI_DRAM_ADDR = dst;
    *PI_CART_ADDR = CART+src;
    MEMORY_BARRIER();
    // The posted LEN is checked before the write. A live read is not an echo.
    unsigned len = n-1;
    if ((len & 0x00ffffffu)+1 != n)
        fail("pi_len");
    *PI_WR_LEN = len;
    MEMORY_BARRIER();
    pending = n;
    ++time->cmds;
    time->open += count()-start;
}

static unsigned join_pi(band_time *time)
{
    unsigned start = count();
    if (!pending || !profile_pi_idle())
        fail("pi_join");
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    pending = 0;
    unsigned elapsed = count()-start;
    time->join += elapsed;
    return elapsed;
}

static void complete_band(char arm, unsigned b, band_time *time, bool pre)
{
    unsigned src = source(arm,b), dst = target(arm,b), bytes = rows(arm)*ROW_BYTES;
    time->first = fragment(src,bytes);
    if (!pre)
        launch_pi(src,dst,time->first,bytes,time);
    time->wait0 = join_pi(time);
    unsigned opened = time->open, joined = time->join;
    for (unsigned off = time->first; off < bytes;) {
        unsigned len = fragment(src+off,bytes-off);
        launch_pi(src+off,dst+off,len,0,time);
        join_pi(time);
        off += len;
    }
    time->sync = (time->open-opened)+(time->join-joined);
}

static __attribute__((noinline)) spans consume(unsigned rows_in, const tile6 *packet,
                                                slot *result, float *out)
{
    spans times = {0};
    unsigned start = count(), tile_rows = rows_in/8, tiles = 3*tile_rows;
    for (unsigned i = 0; i < tiles; ++i) {
        if (i%tile_rows == 0) {
            unsigned a = count();
            dma(0,&acts6[i/tile_rows],sizeof(act6),false);
            times.act += count()-a;
        }
        dma(0x240,packet[i].bytes,Q6_DMA,false);
        SP_DMEM[CONFIG/4] = 0;
        SP_DMEM[CONFIG/4+1] = 0x240;
        SP_DMEM[CONFIG/4+2] = 0xf60;
        SP_DMEM[CONFIG/4+3] = 16;
        *SP_PC = 0x20;
        *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                     SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR;
        if (i) {
            unsigned prior = i-1;
            reduce6(out+(prior%tile_rows)*LANES,result+prior,
                    packet[prior].halves+Q6_DMA/2,alpha[prior/tile_rows]);
        }
        const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
        unsigned join = count();
        for (;;) {
            unsigned observed = count();
            if ((*SP_STATUS & done) == done)
                break;
            if (observed-join > TICKS_FROM_MS(250))
                fail("sp_exec");
        }
        dma(0xf60,result[i].words,32,true);
        data_cache_hit_invalidate(result[i].words,32);
    }
    unsigned drain = count();
    reduce6(out+(tile_rows-1)*LANES,result+tiles-1,packet[tiles-1].halves+Q6_DMA/2,alpha[2]);
    sp_dma_wait(SP_STATUS_HALTED | SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL,SP_STATUS_HALTED);
    unsigned end = count();
    times.wall = end-start;
    times.drain = end-drain;
    return times;
}

static void measure(sample *s)
{
    char arm = s->arm;
    unsigned n = rows(arm), nb = bands(arm);
    shape p = {"head6",n,3,1,true};
    poison_parity();
    memset(stream_out,0xa5,sizeof stream_out);
    data_cache_hit_writeback_invalidate(stream_out,sizeof stream_out);
    memset(logits,0,sizeof logits);
    MEMORY_BARRIER();

    float best = -__builtin_inff();
    unsigned start = count();
    prepare(p);
    data_cache_hit_writeback(acts6,sizeof acts6);
    unsigned prepare_end = count();
    for (unsigned b = 0; b < nb; ++b) {
        band_time *t = s->band+b;
        complete_band(arm,b,t,b > 0);
        if (b+1 < nb)
            launch_pi(source(arm,b+1),target(arm,b+1),
                      fragment(source(arm,b+1),n*ROW_BYTES),n*ROW_BYTES,t+1);
        spans work = consume(n,cached(target(arm,b)),
                             stream_out+b*tile_count(p),logits+b*n);
        unsigned select = count();
        for (unsigned r = b*n; r < (b+1)*n; ++r)
            if (logits[r] > best) {
                best = logits[r];
                s->best = r;
            }
        t->select = count()-select;
        t->work = work.wall;
        t->act = work.act;
        t->drain = work.drain;
    }
    s->end = count();
    s->start = start;
    s->prep = prepare_end-start;
    s->best_bits = bits(best);
    if (arm == 't')
        s->best += 31928;
    if (pending)
        fail("pi_pending");

    for (unsigned b = 0; b < nb; ++b) {
        const band_time *t = s->band+b;
        s->cmds += t->cmds;
        s->open += t->open;
        s->join += t->join;
        s->work += t->work;
        s->act += t->act;
        s->drain += t->drain;
        s->select += t->select;
    }
    const unsigned expected[] = {28,16,1};
    s->len_bad = s->cmds != expected[arm == 'a' ? 0 : arm == 'b' ? 1 : 2];
}

static void check_guards(sample *s)
{
    for (unsigned parity = 0; parity < 2; ++parity) {
        volatile const uint8_t *p = ram(TARGET+parity*STRIDE);
        unsigned used = s->arm == 't' && parity == 0 ? 0 : rows(s->arm)*ROW_BYTES;
        for (unsigned i = 0; i < GUARD; ++i)
            s->guard_bad += (p[(int)i-GUARD] != 0xa5);
        for (unsigned i = used; i < CAPACITY+GUARD; ++i)
            s->guard_bad += (p[i] != 0xa5);
    }
}

static void check_compute(sample *s)
{
    shape p = {"head6",rows(s->arm),3,1,true};
    unsigned nb = bands(s->arm), nt = tile_count(p);
    float best = -__builtin_inff();
    unsigned best_row = 0;
    for (unsigned b = 0; b < nb; ++b) {
        fixture_base = s->arm == 't' ? 31928 : b*p.rows;
        reference(p);
        for (unsigned i = 0; i < nt; ++i) {
            const slot *out = stream_out+b*nt+i;
            for (unsigned l = 0; l < 8; ++l) {
                s->raw_bad += value(out,0,l) != oracle[i][0][l];
                s->guard_bad += (out->before[l] != 0xa5a5) + (out->after[l] != 0xa5a5);
            }
            for (unsigned j = 16; j < 32; ++j)
                s->guard_bad += out->words[j] != 0xa5a5;
        }
        for (unsigned r = 0; r < p.rows; ++r) {
            s->logit_bad += bits(logits[b*p.rows+r]) != bits(expected[r]);
            if (expected[r] > best) {
                best = expected[r];
                best_row = fixture_base+r;
            }
        }
    }
    s->logit_bad += s->best != best_row || s->best_bits != bits(best);
    check_guards(s);
}

static unsigned check_transport(void)
{
    unsigned bad = 0;
    for (unsigned k = 0; k < 3; ++k) {
        char arm = "abt"[k];
        shape p = {"head6",rows(arm),3,1,true};
        for (unsigned b = 0; b < bands(arm); ++b) {
            band_time t = {0};
            complete_band(arm,b,&t,false);
            fixture_base = arm == 't' ? 31928 : b*p.rows;
            make_fixture(p);
            repack(p);
            const volatile uint8_t *read = ram(target(arm,b));
            const uint8_t *want = (const uint8_t *)&packed;
            for (unsigned i = 0; i < p.rows*ROW_BYTES; ++i)
                bad += read[i] != want[i];
        }
    }
    return bad;
}

static bool valid(const sample *s)
{
    return !(s->raw_bad || s->logit_bad || s->guard_bad || s->len_bad) &&
           s->end-s->start >= s->prep+s->open+s->join+s->work+s->select;
}

static void emit_sample(unsigned id, const sample *s)
{
    char arm = s->arm;
    unsigned n = rows(arm), nb = bands(arm);
    debugf("V6H,CASE,id=%u,arm=%c,rows=%u,bands=%u,bytes=%u,cmds=%u,prep=%u,pi_open=%u,pi_join=%u,work=%u,act=%u,drain=%u,select=%u,total=%u,start=%u,end=%u\n",
           id,arm,n*nb,nb,n*nb*ROW_BYTES,s->cmds,s->prep,s->open,s->join,s->work,
           s->act,s->drain,s->select,s->end-s->start,s->start,s->end);
    for (unsigned b = 0; b < nb; ++b) {
        if (b > 1 && b+1 != nb)
            continue;
        const band_time *t = s->band+b;
        debugf("V6H,BAND,id=%u,b=%u,src=0x%08x,dst=0x%08x,bytes=%u,cmds=%u,len0=%u,pre=%u,join=%u,work=%u,act=%u,drain=%u,select=%u,wait0=%u,sync=%u\n",
               id,b,CART+source(arm,b),target(arm,b),n*ROW_BYTES,t->cmds,t->first,
               b > 0,t->join,t->work,t->act,t->drain,t->select,t->wait0,t->sync);
    }
    debugf("V6H,CHECK,id=%u,raw_bad=%u,logit_bad=%u,guard_bad=%u,len_bad=%u,argmax=%u,logit_bits=0x%08x,ok=%u\n",
           id,s->raw_bad,s->logit_bad,s->guard_bad,s->len_bad,s->best,s->best_bits,valid(s));
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_head_stream","v6head27");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 head stream"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    if (!reserve() || !pipe_profile_init())
        fail("boot");
    shape p = {"head6",128,3,1,true};
    make_fixture(p);
    load_setup(p);
    saved_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    owned = true;
    if (!pipe_profile_enter(&profile))
        fail("profile_enter");

    unsigned errors = 0;
    for (unsigned i = 0; i < sizeof receipts/sizeof receipts[0]; ++i) {
        sample *s = receipts+i;
        s->arm = "abbabaabtt"[i];
        measure(s);
        check_compute(s);
        ++completed;
        errors += !valid(s);
    }
    unsigned transport = check_transport();
    errors += transport != 0;
    bool restored = restore();
    errors += !restored;
    debugf("V6H,HEAD,schema=1,rows=1664,tail_rows=72,cart=0x%08x,dram0=0x%08x,dram1=0x%08x,boot=0x%08x,fast=0x%08x\n",
           CART+SOURCE_A,TARGET,TARGET+STRIDE,(unsigned)profile_boot,(unsigned)profile.data);
    debugf("V6H,PROFILE,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,ok=%u\n",
           pipe_profile_mode(),(unsigned)profile_boot,(unsigned)profile.data,(unsigned)profile.restored,
           (unsigned)profile.fast_on,(unsigned)profile.fast_end,(unsigned)profile.fast_off,restored);
    for (unsigned i = 0; i < completed; ++i)
        emit_sample(i,receipts+i);
    debugf("V6H,TRANSPORT,bytes=%u,bad=%u\n",2*NROW*ROW_BYTES+72*ROW_BYTES,transport);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6H,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(),completed,errors,restored);
    hold();
    return 0;
}
