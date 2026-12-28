static unsigned release_at, dma_page, dma_bytes;
static void *dma_dst;
static unsigned dma_lba, dma_sectors;
static unsigned mock_finish_bad;

static unsigned band_sd_status(void)
{
    assert(!pi_live && sd_live);
    /* A fixed preceding-work advance for the synthetic checkpoints. */
    if (!async_enabled)
        return 0x80000000u;
    now += 32;
    if (now < done || (fault == TIMEOUT && sd_starts == fault_at))
        return 0x80000000u;
    const bool ok = fault != BAD_JOIN || sd_starts != fault_at;
    cart[sd_page].valid = ok;
    sd_live = false;
    return ok ? 0 : 0x40000000u;
}

static bool band_dma_begin(void *dst, unsigned bytes, unsigned page)
{
    assert(!pi_live && !sd_live && cart[page].valid);
    assert(bytes == cart[page].count * 512);
    dma_dst = dst;
    dma_page = page;
    dma_bytes = bytes;
    dma_lba = cart[page].lba;
    dma_sectors = cart[page].count;
    band_len_lo = tick();
    release_at = now + 10;
    ++pi_count;
    pi_live = true;
    return true;
}

static bool band_pi_busy(void)
{
    assert(pi_live && !sd_live);
    now += 3;
    return now < release_at;
}

static bool band_dma_finish(void)
{
    assert(pi_live && !sd_live && cart[dma_page].valid);
    assert(dma_bytes == dma_sectors * 512);
    if (now < release_at)
        now = release_at;
    band_idle_at = tick();
    bool ok = !mock_finish_bad;
    if (ok)
        fill(dma_dst, dma_lba, dma_sectors);
    pi_live = false;
    cart[dma_page].valid = false;
    return ok;
}
