/* No endpoint or timing programming. AUX remains available as a rescue,
 * and any rescue during a window invalidates it. */
static uint32_t profile_boot, entry_tuple, exit_tuple;
static unsigned window_start, window_count, resets;
static bool saved_pi_irq, owned_profile, all_restored=true;

static bool profile_pi_idle(void)
{
    const unsigned start=count();
    unsigned status;
    while (((status=*PI_STATUS)&3u) != 0)
        if (count()-start>TICKS_FROM_MS(250))
            return false;
    return !(status&4u);
}

static bool pipe_profile_init(void)
{
    if (!profile_pi_idle())
        return false;
    profile_boot=t64_pi_read();
    debugf(PREFIX "IMAGE,mode=boot,boot=0x%08x,aux=%u,ok=1\n",
           (unsigned)profile_boot,(unsigned)sc64aux_ready());
    return true;
}

static const char *pipe_profile_mode(void) { return "boot"; }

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
    *SP_STATUS=SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
    MEMORY_BARRIER();
    unsigned raw=*PI_STATUS;
    /* A failed DMA is never reused. Bound the drain, then use the SDK's
     * normal abort only on fault. No debug PIO if recovery also fails. */
    if (!profile_pi_idle()) {
        if (sc64aux_ready())
            sc64aux_prepare_recovery_io();
        else
            *PI_STATUS=3;
        MEMORY_BARRIER();
    }
    if (owned_profile)
        set_PI_interrupt(saved_pi_irq);
    if (profile_pi_idle()) {
        debugf(PREFIX "FAIL,reason=%s,status=0x%08x,resets=%u\n",
               why,raw,(unsigned)sc64aux_pi_reset_count());
        hold();
    }
    for (;;) {} /* No working PI. Do not claim USB handback. */
}

static void open_profile(void)
{
    if (owned_profile || !profile_pi_idle())
        fail("entry");
    saved_pi_irq=(*(volatile uint32_t *)0xa430000cu & 0x10u)!=0;
    set_PI_interrupt(0);
    owned_profile=true;
    resets=sc64aux_pi_reset_count();
    entry_tuple=t64_pi_read();
    if (entry_tuple!=profile_boot)
        fail("tuple");
    window_start=count();
}

static bool close_profile(void)
{
    if (!profile_pi_idle())
        fail("exit");
    exit_tuple=t64_pi_read();
    window_count=count()-window_start;
    set_PI_interrupt(saved_pi_irq);
    owned_profile=false;
    if (exit_tuple!=profile_boot || resets!=sc64aux_pi_reset_count())
        fail("window");
    return true;
}

static void emit_profile(unsigned id, bool ok)
{
    debugf(PREFIX "PROFILE,id=%u,mode=boot,boot=0x%08x,data=0x%08x,restored=0x%08x,window=%u,ok=%u\n",
           id,(unsigned)profile_boot,(unsigned)entry_tuple,(unsigned)exit_tuple,window_count,ok);
}
