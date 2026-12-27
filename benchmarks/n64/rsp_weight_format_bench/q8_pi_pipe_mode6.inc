/* Keep tuned timings restricted to an owned PI window. Registers and USB
 * always use the captured boot tuple. CART IRQ can call the AUX PIO path. */
enum {
    PIPE_C_FAST = 0x1fff0040, PIPE_C_TRACE = 0x1fff001c,
    PIPE_C_TUNED = 0x000f0028, PIPE_C_ARM = 0x53430006,
    PIPE_C_DISARM = 0x53430000,
};

typedef struct {
    uint32_t data, restored, fast_on, fast_end, fast_off;
#ifdef Q8_PI_PIPE_SD_MIXED
    bool fast_sampled;
#endif
} pipe_profile;

static uint32_t profile_boot;
static bool profile_supported, profile_arming, profile_cart_irq;

#ifdef __mips__
#include <cop0.h>
#include "../common/t64_pi_profile.h"

static bool profile_pi_idle(void)
{
    uint32_t start = count_read();
    while (*PI_STATUS & 3u)
        if ((uint32_t)(count_read() - start) > TICKS_FROM_MS(250))
            return false;
    return !(*PI_STATUS & 4u);
}

static bool profile_cart_read(uint32_t addr, uint32_t *value)
{
    if (t64_pi_read() != profile_boot || !profile_pi_idle())
        return false;
    *value = *(volatile uint32_t *)(uintptr_t)(0xa0000000u | addr);
    return profile_pi_idle();
}

static bool profile_cart_write(uint32_t value)
{
    if (t64_pi_read() != profile_boot || !profile_pi_idle())
        return false;
    *(volatile uint32_t *)(uintptr_t)(0xa0000000u | PIPE_C_FAST) = value;
    MEMORY_BARRIER();
    return profile_pi_idle();
}

static void profile_reset_pi(void)
{
    *PI_STATUS = 3;
    MEMORY_BARRIER();
}

static bool profile_cart_irq_enabled(void)
{
    return (C0_STATUS() & C0_INTERRUPT_CART) != 0;
}
#endif

static bool pipe_profile_enter(pipe_profile *receipt)
{
    receipt->data = t64_pi_read();
    if (receipt->data != profile_boot || !profile_pi_idle())
        return false;
    if (!profile_supported)
        return true;

    profile_cart_irq = profile_cart_irq_enabled();
    set_CART_interrupt(0);
    /* Mark ownership before the first write so a partial arm is cleaned. */
    profile_arming = true;
    if (!profile_cart_write(PIPE_C_ARM) ||
        !profile_cart_read(PIPE_C_FAST, &receipt->fast_on) ||
        (receipt->fast_on >> 16) != 0x5b06)
        return false;

    receipt->data = t64_pi_set(PIPE_C_TUNED);
    return receipt->data == PIPE_C_TUNED;
}

static bool pipe_profile_leave(pipe_profile *receipt)
{
    if (!profile_arming) {
        receipt->restored = t64_pi_read();
        return receipt->restored == profile_boot;
    }
    if (!profile_pi_idle()) {
        profile_reset_pi();
        if (!profile_pi_idle())
            return false;
    }
    receipt->restored = t64_pi_set(profile_boot);
    if (receipt->restored != profile_boot)
        return false;
    bool end_read =
#ifdef Q8_PI_PIPE_SD_MIXED
        receipt->fast_sampled ||
#endif
        profile_cart_read(PIPE_C_FAST, &receipt->fast_end);
    if (!profile_cart_write(PIPE_C_DISARM) ||
        !profile_cart_read(PIPE_C_FAST, &receipt->fast_off) ||
        (receipt->fast_off >> 16) != 0x5b00)
        return false;

    profile_arming = false;
    set_CART_interrupt(profile_cart_irq);
    return end_read;
}

static void pipe_profile_recover(void)
{
    pipe_profile recovery = {0};
    if (!pipe_profile_leave(&recovery)) {
        profile_reset_pi();
        pipe_profile_leave(&recovery);
    }
}

static const char *pipe_profile_mode(void)
{
    return profile_supported ? "image_c" : "fallback";
}

static bool pipe_profile_init(void)
{
    profile_boot = t64_pi_read();
    uint32_t fast = 0, trace = 0;
    bool cart = sc64aux_ready();
    bool io = !cart || (profile_cart_read(PIPE_C_FAST, &fast) &&
                        profile_cart_read(PIPE_C_TRACE, &trace));
    bool endpoint = (fast >> 24) == 0x5b;
    bool already_active = endpoint && ((fast >> 16) != 0x5b00 || (trace >> 31));
    profile_supported = io && (fast >> 16) == 0x5b00 && (trace >> 16) == 0x0800;
    REPORT("Q8PIPE,IMAGE,mode=%s,boot=0x%08lx,tuned=0x%08x,fast_raw=0x%08lx,"
           "trace_raw=0x%08lx,ok=%d\n", pipe_profile_mode(), (unsigned long)profile_boot,
           PIPE_C_TUNED, (unsigned long)fast, (unsigned long)trace, io && !already_active);
    if (profile_supported) {
        t64_crash_recovery_set_pre_crash_hook(pipe_profile_recover);
        sc64aux_set_reboot_hook(pipe_profile_recover);
    }
    return io && !already_active;
}
