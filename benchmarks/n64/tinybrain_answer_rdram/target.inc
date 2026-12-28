static pipe_profile band_profile;
static bool band_saved_pi_irq;

static bool band_pi_busy(void)
{
    return (*PI_STATUS & 3u) != 0;
}

static unsigned band_sd_status(void)
{
    return io_read(SC_CMD);
}

static bool band_dma_release(bool issued)
{
    const bool idle = profile_pi_idle();
    band_idle_at = tick();
    const bool left = pipe_profile_leave(&band_profile);
    if (!left)
        pipe_profile_recover();
    uint32_t raw;
    /* Neither a cart command nor a successful receipt is safe if the profile
       or PI owner could not be recovered. */
    if (profile_arming || !fast_off(&raw))
        for (;;) {}
    set_PI_interrupt(band_saved_pi_irq);
    enable_interrupts();
    return issued && idle && left && band_profile.fast_end >> 16 == 0x5b06 &&
           band_profile.restored == profile_boot;
}

static bool band_dma_begin(void *dst, unsigned bytes, unsigned page)
{
    data_cache_hit_writeback_invalidate(dst, bytes);
    disable_interrupts();
    band_saved_pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    band_profile = (pipe_profile){0};
    uint32_t raw;
    if (!fast_off(&raw) || !pipe_profile_enter(&band_profile))
        return band_dma_release(false);
    band_len_lo = tick();
    dma_read_raw_async(dst, CART + page * STAGE_SPAN, bytes);
    return true;
}

static bool band_dma_finish(void)
{
    return band_dma_release(true);
}
