/* The next request remains bound to its exact LBA, length, and landing even
 * after its cart lease retires. The normal callback alone consumes READY. */
static uint64_t band_pi_bytes, band_pi_launches, band_sd_checks, band_pi_checks;
static uint64_t band_work, band_tail, band_window;
static uint64_t band_start, band_last_busy, band_cpu_edge;
static uint64_t band_cpu, band_pi_lo, band_pi_hi;

static int finish_band_pi(void)
{
    if (!band_pi_live)
        return 0;
    const bool ok = band_dma_finish();
    band_window += tick() - band_start;
    if (ok) {
        band_pi_lo += band_last_busy - band_start;
        band_pi_hi += band_idle_at - band_len_lo;
    }
    band_pi_live = false;
    band_ready = ok && pending.valid;
    if (!ok) {
        fast_error = FAST_PI;
        invalidate_dual();
        return -1;
    }
    return 0;
}

int tb_band_progress(bool terminal)
{
    if (!TB_RDRAM_OVERLAP || !pending.valid || band_ready)
        return 0;
    const uint64_t begin = tick();
    int rc = 0;
    if (band_pi_live) {
        band_cpu += begin - band_cpu_edge;
        if (!terminal)
            ++band_pi_checks;
        if (terminal || !band_pi_busy())
            rc = finish_band_pi();
        else
            band_last_busy = begin;
    } else if (!terminal) {
        ++band_sd_checks;
        const unsigned status = band_sd_status();
        if (!(status & 0x80000000u)) {
            if (status & 0x40000000u) {
                fast_error = FAST_SD;
                invalidate_dual();
                rc = -1;
            } else {
                const unsigned bytes = pending.request.count * SD_SECTOR;
                if (!band_dma_begin(pending.request.dst, bytes, pending.page)) {
                    fast_error = FAST_PI;
                    invalidate_dual();
                    rc = -1;
                } else {
                    band_start = band_last_busy = tick();
                    band_pi_live = true;
                    ++band_pi_launches;
                    band_pi_bytes += bytes;
                }
            }
        }
    }
    const uint64_t end = tick();
    if (band_pi_live)
        band_cpu_edge = end;
    if (terminal)
        band_tail += end - begin;
    else
        band_work += end - begin;
    return rc;
}
