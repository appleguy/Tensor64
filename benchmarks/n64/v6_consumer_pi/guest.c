/* Compiled after the pinned consumer and profile through emit.py. */
#include "plan.h"

typedef struct {
    unsigned issue, work, tail, total, len, len_end;
    unsigned first, last, final, busy_lo, idle_hi;
    bool busy;
    spans sp;
    checks compute;
    pi_check io;
} paired_case;

static volatile uint32_t *destination;
static pipe_profile profile;
static bool owns_profile, saved_pi_irq;
static unsigned completed;

static bool restore(void)
{
    if (!owns_profile)
        return true;
    if (!profile_pi_idle())
        profile_reset_pi();
    bool restored = pipe_profile_leave(&profile);
    if (!restored)
        pipe_profile_recover();
    if (!profile_pi_idle() || t64_pi_read() != profile_boot || profile_arming) {
        profile_reset_pi();
        pipe_profile_recover();
        if (!profile_pi_idle() || t64_pi_read() != profile_boot || profile_arming)
            for (;;) {}
    }
    set_PI_interrupt(saved_pi_irq);
    owns_profile = false;
    return restored && (!profile_supported || (profile.fast_end >> 16) == 0x5b06);
}

static __attribute__((noreturn)) void finish(unsigned errors)
{
    if (errors) {
        *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
        MEMORY_BARRIER();
    }
    if (!restore())
        ++errors;
    t64_status_update(&(t64_status_data){
        .phase="Done", .verification=errors ? "FAIL" : "PASS",
    });
    debugf("V6P,END,mode=%s,cases=%u,errors=%u\n",pipe_profile_mode(),completed,errors);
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
    debugf("V6P,FAIL,reason=%s\n",why);
    finish(1);
}

static bool prepare_destination(void)
{
    const unsigned memory = get_memory_size();
    if (memory != 8388608)
        return false;
    const unsigned display_origin = *(volatile uint32_t *)0xa4400004u;
    if (!display_origin || display_origin > TARGET-GUARD-320u*512u*4u)
        return false;
    uint8_t *lease = malloc_uncached_aligned(GUARD,RESERVATION);
    if (!lease)
        return false;
    const unsigned base = PhysicalAddr(lease);
    if ((base & (GUARD-1u)) || base > TARGET-GUARD ||
        base + RESERVATION > memory-0x40000u ||
        base + RESERVATION < TARGET+CAPACITY+GUARD)
        return false;
    destination = (volatile uint32_t *)(lease + (TARGET-GUARD-base));
    return true;
}

static paired_case measured(shape p, unsigned bytes)
{
    paired_case c = {0};
    inspect(destination,0,true);
    poison();
    data_cache_hit_writeback_invalidate(returned,sizeof returned);
    MEMORY_BARRIER();

    if (!profile_pi_idle() || (bytes && !legal(CART,TARGET,bytes)))
        fail("pi_preflight");
    *PI_STATUS = 2; /* clear old DMA interrupt, leave status/timing intact */
    MEMORY_BARRIER();
    unsigned start = count();
    if (bytes) {
        *PI_DRAM_ADDR = TARGET;
        *PI_CART_ADDR = CART;
        MEMORY_BARRIER();
        c.len = count()-start;
        *PI_WR_LEN = bytes-1;
        MEMORY_BARRIER();
        c.len_end = count()-start;
    }
    unsigned observed = count()-start;
    c.first = *PI_STATUS;
    if (c.first & 3u) {
        c.busy = true;
        c.busy_lo = observed;
    } else if (bytes) {
        c.idle_hi = count()-start;
    }
    unsigned work_start = count();
    c.sp = run(p,false);
    unsigned tail_start = count();
    c.last = *PI_STATUS;
    c.final = c.last;
    unsigned seen_before = tail_start;
    for (;;) {
        if (!(c.final & 3u))
            break;
        c.busy = true;
        c.busy_lo = seen_before-start;
        seen_before = count();
        if (seen_before-tail_start > TICKS_FROM_MS(250))
            fail("pi_timeout");
        c.final = *PI_STATUS;
    }
    if (bytes && !c.idle_hi)
        c.idle_hi = count()-start;
    if ((c.first|c.last|c.final)&4u)
        fail("pi_error");
    if (!bytes && c.busy)
        fail("idle_busy");
    *PI_STATUS = 2;
    MEMORY_BARRIER();
    unsigned end = count();
    c.issue = work_start-start;
    c.work = tail_start-work_start;
    c.tail = end-tail_start;
    c.total = end-start;
    c.compute = verify(p);
    c.io = inspect(destination,bytes,false);
    return c;
}

static bool valid(paired_case c)
{
    return !(c.compute.raw+c.compute.logits+c.compute.guards+
             c.io.bad+c.io.before+c.io.after);
}

static void emit_case(shape p, unsigned id, bool active, unsigned bytes, paired_case c)
{
    unsigned n = tile_count(p), sp_in = p.q6 ? Q6_DMA : Q4_DMA, sp_out = p.q6 ? 32 : 64;
    unsigned act = p.q6 ? sizeof(act6) : sizeof(act4);
    debugf("V6P,CASE,id=%u,shape=%s,arm=%c,tiles=%u,bytes=%u,in=%u,out=%u,issue=%u,work=%u,act=%u,drain=%u,tail=%u,total=%u\n",
           id,p.name,active?'a':'i',n,bytes,n*sp_in+p.slabs*act,n*sp_out,
           c.issue,c.work,c.sp.act,c.sp.drain,c.tail,c.total);
    debugf("V6P,PI,id=%u,len=%u,end=%u,first=0x%08x,last=0x%08x,final=0x%08x,busy=%u,busy_lo=%u,idle_hi=%u\n",
           id,c.len,c.len_end,c.first,c.last,c.final,c.busy,c.busy_lo,c.idle_hi);
    debugf("V6P,CHECK,id=%u,raw=%u,logits=%u,guards=%u,words=%u,bad=%u,before=%u,after=%u,digest=0x%08x,ok=%u\n",
           id,n*(p.q6?8:16),p.rows,c.compute.guards,CAPACITY/4,c.io.bad,c.io.before,c.io.after,c.io.digest,valid(c));
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_consumer_pi","v6pi27");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 consumer PI"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    debugf("V6P,BOOT,build=v6pi27,memory=%u\n",(unsigned)get_memory_size());
    debugf("V6P,PLAN,shapes=gate4/dn4/dn6/head6,arms=iaai,cases=16,cart=0x10081000,dram=0x00600040,guard=64\n");
    if (!pipe_profile_init() || !prepare_destination())
        fail("setup");
    for (unsigned k = 0; k < SHAPES_PI; ++k) {
        shape p = shapes[k];
        unsigned n = tile_count(p);
        make_fixture(p);
        unsigned a = count();
        repack(p);
        data_cache_hit_writeback(&packed,n*(p.q6 ? sizeof(tile6) : sizeof(tile4)));
        unsigned repack_time = count()-a;
        a = count();
        prepare(p);
        if (p.q6)
            data_cache_hit_writeback(acts6,p.slabs*sizeof(act6));
        else
            data_cache_hit_writeback(acts4,p.slabs*sizeof(act4));
        unsigned activation_time = count()-a;
        a = count();
        load_setup(p);
        unsigned setup_time = count()-a;
        reference(p);
        debugf("V6P,PREP,shape=%s,rows=%u,cols=%u,native=%u,packed=%u,repack=%u,act=%u,setup=%u\n",
               p.name,p.rows,p.slabs*K,n*LANES*block_bytes(p),
               n*(p.q6 ? sizeof(tile6) : sizeof(tile4)),repack_time,activation_time,setup_time);
        paired_case receipts[4];
        profile = (pipe_profile){0};
        a = count();
        saved_pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
        set_PI_interrupt(0);
        owns_profile = true;
        if (!pipe_profile_enter(&profile))
            fail("profile_enter");
        unsigned enter_time = count()-a;
        unsigned collected = 0;
        for (; collected < 4; ++collected) {
            unsigned i = collected;
            receipts[i] = measured(p,i == 1 || i == 2 ? lengths[k] : 0);
            if (!valid(receipts[i])) {
                ++collected;
                break;
            }
        }
        a = count();
        bool clean = restore();
        unsigned leave_time = count()-a;
        debugf("V6P,PROFILE,shape=%s,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,enter=%u,leave=%u,ok=%u\n",
               p.name,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)profile.data,
               (unsigned)profile.restored,(unsigned)profile.fast_on,(unsigned)profile.fast_end,
               (unsigned)profile.fast_off,enter_time,leave_time,clean);
        if (!clean)
            fail("profile_restore");
        for (unsigned i = 0; i < collected; ++i) {
            paired_case c = receipts[i];
            bool active = i == 1 || i == 2;
            emit_case(p,4*k+i,active,active?lengths[k]:0,c);
            if (!valid(c))
                fail("oracle");
            ++completed;
        }
    }
    finish(0);
}
