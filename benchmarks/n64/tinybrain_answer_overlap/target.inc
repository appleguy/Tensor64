#include <fatfs/ff.h>
#include <fatfs/diskio.h>

enum {
    SC_CMD = 0x1fff0000, SC_ARG0 = 0x1fff0004, SC_ARG1 = 0x1fff0008,
    TIMEOUT_MS = 6500,
};
static uint32_t boot_pi, terminal_pi, guard[4], cfg_rom, cfg_dd, cfg_isv;
static bool idle_safe = true, guards_ok = true, pi_checked, irq_saved;
static unsigned denied;
static uint32_t pi_reset_epoch;

static uint32_t timing(void)
{
    volatile uint32_t *pi = (void *)0xa4600014;
    return pi[0] | pi[1] << 8 | pi[2] << 16 | pi[3] << 24;
}

static bool stock_pi_busy(void)
{
    return (*PI_STATUS & 3u) != 0;
}

static bool wait_pi(void)
{
    const uint64_t start = tick();
    while (stock_pi_busy())
        if (tick() - start >= TICKS_FROM_MS(TIMEOUT_MS)) return false;
    return true;
}

static bool stock_sd_status(bool wait, uint32_t *status)
{
    if (wait && !wait_pi()) return false;
    const uint64_t start = wait ? tick() : 0;
    do {
        if (stock_pi_busy()) return false;
        *status = io_read(SC_CMD);
        if (!(*status & 0x80000000u)) return true;
    } while (wait && tick() - start < TICKS_FROM_MS(TIMEOUT_MS));
    return false;
}

static void command(unsigned cmd, uint32_t a, uint32_t b)
{
    io_write(SC_ARG0, a);
    io_write(SC_ARG1, b);
    io_write(SC_CMD, cmd);
}

static bool stock_sd_select(uint32_t lba);
static void stock_sd_start(uint32_t cart, uint32_t sectors)
{
    command('s', cart, sectors);
}

static bool stock_pi_start(void *dst, uint32_t cart, unsigned bytes)
{
    if (!wait_pi() || timing() != boot_pi || (*PI_STATUS & 4u))
        return false;
    data_cache_hit_writeback_invalidate(dst, bytes);
    disable_interrupts();
    irq_saved = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    pi_reset_epoch = sc64aux_pi_reset_count();
    dma_read_raw_async(dst, cart, bytes);
    enable_interrupts();
    return true;
}

/* -1 still owns PI, 0 idle with an error, 1 idle and valid bytes. */
static int stock_pi_finish(void)
{
    if (!wait_pi()) return -1;
    const bool ok = !(*PI_STATUS & 4u) && timing() == boot_pi &&
                    pi_reset_epoch == sc64aux_pi_reset_count();
    *PI_STATUS = 2; /* clear completion interrupt before restoring its mask */
    set_PI_interrupt(irq_saved);
    return ok;
}

extern int tb_landing_id(const void *, unsigned);
/* LEASE */

static bool stock_sd_select(uint32_t lba)
{
    uint32_t value = 0;
    if (stock_pi_busy() || timing() != boot_pi || !stock_sd_status(true, &value)) {
        sd_live = (value & 0x80000000u) != 0;
        return false;
    }
    sd_live = true;
    command('I', lba, 0);
    if (!stock_sd_status(true, &value))
        return false;
    sd_live = false;
    return !(value & 0x40000000u);
}

static void sample_guards(uint32_t out[4])
{
    for (unsigned i = 0; i < 2; ++i) {
        const uint32_t page = cart_addr(i) - STAGE_SECTOR;
        out[2*i] = io_read(page + STAGE_SECTOR - 4);
        out[2*i+1] = io_read(page + PAGE - STAGE_SECTOR);
    }
}

static bool read_config(unsigned key, uint32_t *value)
{
    uint32_t status;
    command('c', key, 0);
    if (!stock_sd_status(true, &status)) {
        idle_safe = false;
        return false;
    }
    if (status & 0x40000000u) return false;
    *value = io_read(SC_ARG1);
    return true;
}

extern bool tb_overlap_guards(bool init);

static void enable_transport(void)
{
    scratch = TB_SCRATCH;
    boot_pi = timing();
    if (!scratch) return;
    uint32_t status;
    if (cart_type != CART_SC || cart_size < scratch + 2 * PAGE) {
        fault = HAND_BACK;
        return;
    }
    if (!stock_sd_status(true, &status)) {
        fault = HAND_BACK;
        idle_safe = false;
        return;
    }
    if (!read_config(0, &cfg_rom) || !read_config(3, &cfg_dd) || !read_config(4, &cfg_isv) ||
        cfg_rom || (cfg_dd & 1u) || cfg_isv) {
        fault = HAND_BACK;
        return;
    }
    enabled = true;
    sample_guards(guard);
    tb_overlap_guards(true);
}

static void transport_cleanup(void)
{
    if (!enabled) return;
    idle_safe = drain() && wait_pi();
    uint32_t raw;
    idle_safe = idle_safe && stock_sd_status(true, &raw);
    if (!idle_safe) {
        fault = HAND_BACK;
        return;
    }
    terminal_pi = timing();
    pi_checked = true;
    uint32_t after[4];
    sample_guards(after);
    guards_ok = memcmp(after, guard, sizeof guard) == 0 && tb_overlap_guards(false);
    if ((!guards_ok || terminal_pi != boot_pi) && !fault) fault = HAND_BACK;
}

/* Called only by the linked AUX handler before HALT/REBOOT acknowledgement.
 * An SC write still owns its scratch page even if the handler reset PI. */
bool tb_overlap_aux_can_handoff(void)
{
    if (!enabled && idle_safe)
        return true;
    uint32_t raw;
    if (!stock_sd_status(true, &raw))
        return false;
    sd_live = false;
    if (pi_live) {
        if (stock_pi_busy()) return false;
        set_PI_interrupt(irq_saved);
        pi_live = false;
    }
    fault = HAND_BACK;
    return true;
}

int tb_answer_model_sectors(void *dst, uint32_t lba, uint32_t n, bool direct)
{
    const uint64_t begin = tick();
    const int rc = stock_read(dst, lba, n, direct);
    ++stats.calls;
    if (!rc) stats.sectors += n;
    account(n, tick() - begin, rc);
    return rc;
}

void tb_band_copy(void *dst, const void *src)
{
    memcpy(dst, src, STAGE_SECTOR);
}

int tb_overlap_offer(struct ahead_request current, struct ahead_request next, unsigned edge)
{
    if (edge >= EDGES) return -1;
    return offer(current, next, (enum edge)edge);
}

DRESULT __wrap_disk_write(BYTE drive, const BYTE *src, LBA_t lba, UINT n)
{
    (void)drive; (void)src; (void)lba; (void)n;
    ++denied;
    return RES_WRPRT;
}

int __wrap_cart_card_wr_dram(const void *src, uint32_t lba, uint32_t n)
{
    (void)src; (void)lba; (void)n;
    ++denied;
    return -1;
}

int __wrap_cart_card_wr_cart(uint32_t src, uint32_t lba, uint32_t n)
{
    (void)src; (void)lba; (void)n;
    ++denied;
    return -1;
}
