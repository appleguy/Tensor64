/* The accepted profile helper is streamed ahead of this file. */
typedef struct {
    uint32_t ready, restore;
    pipe_profile mode;
    bool ok;
} fast_stamps;

static bool fast_off(uint32_t *value)
{
    return profile_cart_read(PIPE_C_FAST,value) && *value >> 16 == 0x5b00;
}

static bool identify_fast(bool sc)
{
    profile_boot=boot;
    uint32_t raw=0;
    profile_supported=sc && fast_off(&raw);
    debugf("T64STF,IMAGE,mode=%s,boot=0x%08x,tuned=0x%08x,fast=0x%08x,ok=%u\n",
           sc ? (profile_supported ? "image_c" : "unsupported") : "fallback",
           (unsigned)boot,PIPE_C_TUNED,(unsigned)raw,!sc || profile_supported);
    if (profile_supported) {
        t64_crash_recovery_set_pre_crash_hook(pipe_profile_recover);
        sc64aux_set_reboot_hook(pipe_profile_recover);
    }
    return !sc || profile_supported;
}

static __attribute__((noinline,noclone)) bool staged_pi(void *dst, unsigned bytes,
                                struct stamps *clock)
{
    dma_read_raw_async(dst,CART,bytes);
    clock->pi=count();
    const bool ok=profile_pi_idle();
    clock->join=count();
    return ok;
}

static __attribute__((noinline,noclone)) bool fast_transfer(void *dst, unsigned bytes,
                                   fast_stamps *fast, struct stamps *clock)
{
    const bool pi_irq=(*(volatile uint32_t *)0xa430000cu & 0x10u)!=0;
    set_PI_interrupt(0);
    uint32_t raw;
    const bool armed=fast_off(&raw) && pipe_profile_enter(&fast->mode);
    fast->ready=count();
    const bool pi_ok=armed && staged_pi(dst,bytes,clock);
    const bool left=pipe_profile_leave(&fast->mode);
    if (!left)
        pipe_profile_recover();
    /* No SD, PIO logging or return under unverified ownership. */
    if (profile_arming || !fast_off(&raw))
        for (;;) {}
    set_PI_interrupt(pi_irq);
    fast->restore=count();
    fast->ok=armed && pi_ok && left &&
        fast->mode.fast_end >> 16 == 0x5b06 &&
        fast->mode.restored==boot;
    return fast->ok;
}

static void print_fast(unsigned id, const fast_stamps *fast)
{
    debugf("T64STF,FAST,id=%u,ready=%u,restore=%u,data=0x%08x,restored=0x%08x,on=0x%08x,end=0x%08x,off=0x%08x,ok=%u\n",
           id,(unsigned)fast->ready,(unsigned)fast->restore,
           (unsigned)fast->mode.data,(unsigned)fast->mode.restored,
           (unsigned)fast->mode.fast_on,(unsigned)fast->mode.fast_end,
           (unsigned)fast->mode.fast_off,fast->ok);
}
