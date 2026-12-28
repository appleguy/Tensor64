static bool model_overlap, mock_pi_live, hold_sd_once;
static unsigned busy_pi_reads;
static struct {
    void *dst;
    uint32_t bytes, cart;
} mock_pi;

static unsigned band_sd_status(void)
{
    assert(active && !cached && !mock_pi_live);
    if (hold_sd_once) {
        hold_sd_once = false;
        return 0x80000000u;
    }
    uint32_t status;
    return sc_idle(&status) ? status : 0x80000000u;
}

static bool band_pi_busy(void)
{
    assert(mock_pi_live && cached);
    if (!busy_pi_reads)
        return false;
    --busy_pi_reads;
    return true;
}

static bool band_dma_begin(void *dst, unsigned bytes, uint32_t cart)
{
    assert(!active && !cached && !mock_pi_live);
    const uintptr_t addr = (uintptr_t)dst;
    const uintptr_t a = (uintptr_t)buffer, b = (uintptr_t)band_extra.data;
    assert((addr >= a && addr + bytes <= a + sizeof buffer) ||
           (addr >= b && addr + bytes <= b + sizeof band_extra.data));
    assert(cart >= 0x10800000 && bytes <= 0x13800000u - cart);
    data_cache_hit_writeback_invalidate(dst, bytes);
    mock_pi.dst = dst;
    mock_pi.bytes = bytes;
    mock_pi.cart = cart;
    mock_pi_live = true;
    busy_pi_reads = 1;
    return true;
}

static bool band_dma_finish(void)
{
    assert(!active && cached && mock_pi_live);
    const struct ahead_request q = pending.request;
    assert(q.dst == mock_pi.dst && q.count * 512 == mock_pi.bytes);
    const uint8_t *src = arena + mock_pi.cart - 0x10800000;
    ++pi_calls;
    pi_B += mock_pi.bytes;
    mock_pi_live = cached = false;
    if (fail_pi)
        return false;
    for (unsigned i = 0; i < mock_pi.bytes; ++i)
        assert(src[i] == payload((q.lba - BASE) * 512 + i));
    memcpy(q.dst, src, mock_pi.bytes);
    return true;
}
