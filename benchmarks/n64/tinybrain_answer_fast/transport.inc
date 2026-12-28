/* Included in the native answer translation unit, after the FAST primitives. */
#include <fatfs/ff.h>
#include <fatfs/diskio.h>

enum { FAST_OK, FAST_PREFLIGHT, FAST_SD, FAST_PI };
static bool fast_available, fast_restored = true, cleanup_blocked;
static unsigned fast_error, denied;
static struct measure transport[2];

static bool transport_preflight(void)
{
    profile_boot = t64_pi_read();
    if (!sc64aux_ready())
        return true;
    uint32_t raw;
    if (!profile_cart_read(PIPE_C_FAST, &raw) ||
        ((raw >> 24) == 0x5b && (raw >> 16) != 0x5b00)) {
        fast_error = FAST_PREFLIGHT;
        fast_restored = false;
        return false;
    }
    profile_supported = (raw >> 16) == 0x5b00;
    if (profile_supported) {
        t64_crash_recovery_set_pre_crash_hook(pipe_profile_recover);
        sc64aux_set_reboot_hook(pipe_profile_recover);
    }
    return true;
}

static void enable_transport(void)
{
    fast_available = profile_supported && cart_type == CART_SC &&
        cart_size >= CART_WORKSPACE + STAGE_SPAN;
}

static __attribute__((noinline,noclone)) int staged_model_read(void *dst, uint32_t lba,
                                                               uint32_t count)
{
    uint32_t status;
    /* SD and the SC64 command registers always see the captured boot tuple. */
    if (!fast_off(&status)) {
        fast_error = FAST_PREFLIGHT;
        fast_restored = false;
        return -1;
    }
    if (!sc_command('I', lba, 0) || !sc_idle(&status)) {
        fast_error = FAST_SD;
        return -1;
    }
    sc_issue('s', CART, count);
    if (!sc_join(&status)) {
        fast_error = FAST_SD;
        return -1;
    }
    const unsigned bytes = count * SD_SECTOR;
    data_cache_hit_writeback_invalidate(dst, bytes);
    struct stamps clocks = {0};
    fast_stamps fast = {0};
    if (!fast_transfer(dst, bytes, &fast, &clocks)) {
        fast_error = FAST_PI;
        return -1;
    }
    return 0;
}

static void transport_cleanup_begin(void)
{
    if (fast_error == FAST_PREFLIGHT && fast_available) {
        uint32_t raw;
        cleanup_blocked = !fast_off(&raw);
    } else if (fast_error == FAST_SD) {
        uint32_t status;
        /* Preserve unmount on failure. Avoid the SDK's unbounded exit wait if
           the controller still owns the failed request. */
        cleanup_blocked = !sc_idle(&status);
    }
}

static void transport_cleanup_end(void)
{
    if (profile_supported) {
        uint32_t raw;
        fast_restored = !profile_arming && fast_off(&raw);
    }
    restored = restored && fast_restored && !cleanup_blocked;
}

static int measured_read(void *dst, uint32_t lba, uint32_t count, bool direct)
{
    const uint64_t begin = tick();
    const bool fast = use_fast(fast_available, direct, (uintptr_t)dst, lba, count);
    const int rc = fast_error ? -1 : fast ? staged_model_read(dst, lba, count) :
        __real_cart_card_rd_dram(dst, lba, count);
    const uint64_t elapsed = tick() - begin;
    struct measure *arm = &transport[fast];
    ++arm->calls;
    arm->sd += elapsed;
    if (rc)
        ++arm->errors;
    else
        arm->sectors += count;
    account(count, elapsed, rc);
    return rc;
}

/* This entry is called only by sd_reader.c after it binds the model extent. */
int tb_answer_model_sectors(void *dst, uint32_t lba, uint32_t count, bool direct)
{
    return measured_read(dst, lba, count, direct);
}

DRESULT __wrap_disk_write(BYTE drive, const BYTE *src, LBA_t lba, UINT sectors)
{
    (void)drive; (void)src; (void)lba; (void)sectors;
    ++denied;
    return RES_WRPRT;
}

DRESULT __real_disk_ioctl(BYTE drive, BYTE cmd, void *dst);

DRESULT __wrap_disk_ioctl(BYTE drive, BYTE cmd, void *dst)
{
    if (cmd == CTRL_SYNC) {
        ++denied;
        return RES_WRPRT;
    }
    return __real_disk_ioctl(drive, cmd, dst);
}

int __wrap_cart_card_wr_dram(const void *src, uint32_t lba, uint32_t count)
{
    (void)src; (void)lba; (void)count;
    ++denied;
    return -1;
}

int __wrap_cart_card_wr_cart(uint32_t src, uint32_t lba, uint32_t count)
{
    (void)src; (void)lba; (void)count;
    ++denied;
    return -1;
}
