
#line 1 "guest.inc"
#include <unistd.h>

extern char *__heap_top, *__heap_end, __bss_end[];
extern int __heap_total_size;
static float adjusted_alpha[SLABS];
static const unsigned cases_per_shape = sizeof schedule-1;

typedef struct {
    unsigned start, issue_start, len_end, prep_start, prep_end, join_start, idle_end, end;
    unsigned issue_status, join_status;
} trace;

static uint8_t *landing(void) { return (uint8_t *)(0xa0000000u+DOWN_TARGET); }

static unsigned poison_errors(const volatile uint8_t *p, unsigned n)
{
    unsigned bad = 0;
    for (unsigned i = 0; i < n; ++i)
        bad += p[i] != 0xa5;
    return bad;
}

static bool setup_heap(void)
{
    if (get_memory_size() != 8388608 || sbrk(0) == (void *)-1 ||
        (uintptr_t)__heap_end >= 0x80600000u || __heap_top != (char *)0x807f0000u)
        return false;
    disable_interrupts();
    __heap_top = (char *)0x80600000u;
    __heap_total_size = (int)((uintptr_t)__heap_top-(uintptr_t)__bss_end);
    enable_interrupts();
    return true;
}

static __attribute__((noinline,noclone)) void launch(bool q6, trace *t)
{
    const unsigned src = down_source(q6), len = down_bytes(q6)-1;
    t->issue_start = count();
    t->issue_status = *PI_STATUS;
    if ((t->issue_status&7u) || (src&15u) || (len&0x00ffffffu)+1 != down_bytes(q6))
        fail("issue");
    *PI_DRAM_ADDR = DOWN_TARGET;
    *PI_CART_ADDR = DOWN_CART+src;
    MEMORY_BARRIER();
    *PI_WR_LEN = len;
    t->len_end = count();
}

static __attribute__((noinline,noclone)) void convert(bool q6, trace *t)
{
    t->prep_start = count();
    prepare(down_shape(q6));
    data_cache_hit_writeback((void *)activation(q6),activation_bytes(q6));
    if (q6)
        for (unsigned s = 0; s < SLABS; ++s)
            if (!t64_q6_scale_prepare_vr4300(alpha[s],adjusted_alpha+s))
                fail("coefficient");
    t->prep_end = count();
}

static __attribute__((noinline,noclone)) void wait_for_pi(trace *t)
{
    t->join_start = count();
    unsigned status = *PI_STATUS;
    t->join_status = status;
    while (status&3u) {
        if ((status&4u) || count()-t->join_start > TICKS_FROM_MS(250))
            fail("pi_join");
        status = *PI_STATUS;
    }
    t->idle_end = count();
    if (status&4u)
        fail("pi_error");
    *PI_STATUS = 2;
    MEMORY_BARRIER();
}

static __attribute__((noinline,noclone)) void measure(bool q6, char arm, trace *t)
{
    t->start = count();
    if (arm == 'a')
        launch(q6,t);
    convert(q6,t);
    if (arm == 's')
        launch(q6,t);
    wait_for_pi(t);
    t->end = count();
}

static void emit_profile(unsigned id, bool ok)
{
    debugf("V6AD,PROFILE,id=%u,mode=%s,boot=0x%08x,data=0x%08x,restored=0x%08x,fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,window=%u,ok=%u\n",
           id,pipe_profile_mode(),(unsigned)profile_boot,(unsigned)profile.data,
           (unsigned)profile.restored,(unsigned)profile.fast_on,(unsigned)profile.fast_end,
           (unsigned)profile.fast_off,window_count,ok);
}

static bool one_case(unsigned id, bool q6, unsigned pair_index)
{
    trace t = {0};
    const char arm = schedule[pair_index];
    const unsigned n = down_bytes(q6);
    memset(landing()-DOWN_GUARD,0xa5,DOWN_CAP+2*DOWN_GUARD);
    memset(&a4,0xa5,sizeof a4);
    memset(&a6,0xa5,sizeof a6);
    data_cache_hit_writeback_invalidate(&a4,sizeof a4);
    data_cache_hit_writeback_invalidate(&a6,sizeof a6);
    memset(adjusted_alpha,0xa5,sizeof adjusted_alpha);
    final_gate();
    open_profile();
    measure(q6,arm,&t);
    const bool restored = close_profile();
    all_restored &= restored;

    unsigned pi_bad = 0;
    const volatile uint8_t *pi = landing();
    for (unsigned i = 0; i < n; ++i)
        pi_bad += pi[i] != down_byte(q6,i);
    const void *a = activation(q6);
    const volatile void *dram = UncachedAddr(a);
    const unsigned act_bytes = activation_bytes(q6);
    const unsigned activation_bad = check_bytes(a,&expected_activation,act_bytes);
    const unsigned dram_bad = check_bytes(dram,&expected_activation,act_bytes);
    const unsigned coefficient_bad = check_coeff(q6,adjusted_alpha);
    const unsigned a4_used = q6 ? 0 : act_bytes;
    const unsigned a6_used = q6 ? act_bytes : 0;
    const unsigned guard_bad = poison_errors(pi-DOWN_GUARD,DOWN_GUARD)+
        poison_errors(pi+n,DOWN_CAP+DOWN_GUARD-n)+
        poison_errors(UncachedAddr(&a4),sizeof a4.pre)+
        poison_errors((volatile uint8_t *)UncachedAddr(a4.body)+a4_used,sizeof a4.body+sizeof a4.post-a4_used)+
        poison_errors(UncachedAddr(&a6),sizeof a6.pre)+
        poison_errors((volatile uint8_t *)UncachedAddr(a6.body)+a6_used,sizeof a6.body+sizeof a6.post-a6_used);
    const bool ok = restored && !(pi_bad|activation_bad|dram_bad|coefficient_bad|guard_bad);
    emit_profile(id,restored);
    debugf("V6AD,CASE,id=%u,shape=%u,arm=%c,warm=%u,src=0x%08x,dst=0x%08x,bytes=%u,wr_len=%u,start=%u,issue_start=%u,len_end=%u,prep_start=%u,prep_end=%u,join_start=%u,idle_end=%u,end=%u,issue_status=0x%08x,join_status=0x%08x\n",
           id,q6 ? 6u : 4u,arm,pair_index>=2,DOWN_CART+down_source(q6),DOWN_TARGET,n,n-1,
           t.start,t.issue_start,t.len_end,t.prep_start,t.prep_end,t.join_start,t.idle_end,t.end,
           t.issue_status,t.join_status);
    debugf("V6AD,CHECK,id=%u,pi_bad=%u,activation_bad=%u,dram_bad=%u,coefficient_bad=%u,guard_bad=%u,ok=%u\n",
           id,pi_bad,activation_bad,dram_bad,coefficient_bad,guard_bad,ok);
    return ok;
}

int main(void)
{
    if (!setup_heap())
        for (;;) {}
    t64_crash_recovery_install();
    t64_status_init("v6_activation_carry","v6ad28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 down activation PI"});
    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_SSTEP;
    const unsigned vi = *(volatile unsigned *)0xa4400004u;
    if (!vi || vi > 0x600000u-320u*512u*4u || !pipe_profile_init())
        fail("setup");
    debugf("V6AD,BOOT,build=v6ad28,memory=%u,schema=1,cases=16\n",(unsigned)get_memory_size());
    debugf("V6AD,PLAN,order=%s,shapes=46,pairs=4,warm_pairs=1\n",schedule);
    unsigned errors = 0, id = 0;
    for (unsigned q6 = 0; q6 < 2; ++q6) {
        if (!down_packet(q6))
            fail("packet");
        final_gate();
        prep_oracle(q6);
        for (unsigned i = 0; i < cases_per_shape; ++i)
            errors += !one_case(id++,q6,i);
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6AD,END,mode=%s,cases=%u,errors=%u,restored=%u\n",
           pipe_profile_mode(),id,errors,all_restored);
    hold();
}
