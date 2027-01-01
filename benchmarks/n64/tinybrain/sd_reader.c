#include "sd_reader.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include <libdragon.h>
#include <fatfs/ff.h>
#include <libcart/cart.h>

#include "sectors.h"

#ifdef TB_MODEL_CONFIG
volatile uint32_t tb_pwd0_retain_reason;
static unsigned handoff_resets;
#define V8C_MAPPED_FILE tb_sc64_pwd0_read_sectors
#include "v8_image_c.h"

static struct v8_image_c metadata_io, first_io, later_io;
static struct v8_image_c *phase_io = &metadata_io;
#endif

static int read_sectors(uint32_t lba, void *dst, uint32_t sectors);
static struct tb_disk disk;
static bool mounted, ready;
static char error[128];

static int fat_error(const char *operation, FRESULT status)
{
    snprintf(error, sizeof(error), "%s failed (FatFs %d)", operation, (int)status);
    return -1;
}

static int message(const char *text)
{
    snprintf(error, sizeof(error), "%s", text);
    return -1;
}

static int map_file(FIL *file, uint32_t size, uint32_t *base)
{
    FATFS *fs = file->obj.fs;
    uint32_t start = file->obj.sclust;
    uint32_t spc = fs->csize;
    if (!spc || start < 2 || start >= fs->n_fatent)
        return message("Invalid model file allocation");

    uint32_t cluster_bytes = spc * SECTOR_BYTES;
    uint32_t clusters = (uint32_t)(((uint64_t)size + cluster_bytes - 1) / cluster_bytes);
    uint32_t sectors = (uint32_t)(((uint64_t)size + SECTOR_BYTES - 1) / SECTOR_BYTES);
    if ((uint64_t)start + clusters > fs->n_fatent)
        return message("Model file extends past the volume");

    uint64_t lba = (uint64_t)fs->database + (uint64_t)(start - 2) * spc;
    if (lba > UINT32_MAX || lba + sectors - 1 > UINT32_MAX)
        return message("Model file outside the cartridge's SD address range");

    /* FatFs NoFatChain explicitly represents a contiguous exFAT allocation.
       Otherwise confirm the whole FAT chain once. At an exact cluster end
       f_lseek leaves clust on the cluster just traversed. */
    if (!(fs->fs_type == FS_EXFAT && (file->obj.stat & 3) == 2)) {
        for (uint32_t i = 0; i < clusters; ++i) {
            FSIZE_t end = (FSIZE_t)(i + 1) * cluster_bytes;
            if (end > size)
                end = size;
            FRESULT result = f_lseek(file, end);
            if (result != FR_OK)
                return fat_error("Checking model allocation", result);
            if (f_tell(file) != end || file->clust != start + i)
                return message("Model file must be contiguous on the SD card");
        }
    }
    *base = (uint32_t)lba;
    return 0;
}

int tb_sd_open(const char *path, uint32_t expected_bytes)
{
    if (!expected_bytes)
        return message("Invalid expected model size");
    if (mounted)
        return message("Model file already opened");

    error[0] = 0;
    if (!debug_init_sdfs("sd:/", -1)) {
        if (cart_type >= 0)
            cart_exit();
        return message("Could not mount the cartridge SD filesystem");
    }
    mounted = true;
    FIL file;
    FRESULT result = f_open(&file, path, FA_READ);
    if (result != FR_OK)
        return fat_error("Opening model", result);

    int rc;
    if (f_size(&file) == expected_bytes) {
        rc = map_file(&file, expected_bytes, &disk.base);
    } else {
        snprintf(error, sizeof(error), "Wrong model size (got %llu, expected %u)",
                 (unsigned long long)f_size(&file), (unsigned)expected_bytes);
        rc = -1;
    }
    result = f_close(&file);
    if (rc != 0)
        return rc;
    if (result != FR_OK)
        return fat_error("Closing model metadata", result);
    disk.read = read_sectors;
    disk.bytes = expected_bytes;
    disk.partial_valid = false;
    ready = true;
#ifdef TB_MODEL_CONFIG
    debugf("TB_SD_MAP,path=%s,lba=%u,sectors=%u,bytes=%u\n", path, (unsigned)disk.base,
           (unsigned)(((uint64_t)expected_bytes + SECTOR_BYTES - 1) / SECTOR_BYTES),
           (unsigned)expected_bytes);
#endif
    return 0;
}

static int read_sectors(uint32_t lba, void *dst, uint32_t sectors)
{
#ifdef TB_MODEL_CONFIG
    struct v8_image_c *controller = phase_io;
    controller->active = true;
    controller->acquired = true;
    controller->epoch = sc64aux_pi_reset_count();
    bool pi_irq = v8c_pi_enabled();
    bool cart_irq = (C0_STATUS() & C0_INTERRUPT_CART) != 0;
    set_CART_interrupt(0);
    set_PI_interrupt(0);
    /* FatFs and USB leave the PI under SDK ownership between calls. Drain
       that traffic before clearing a sticky status at the handoff. The
       shared reader still retains custody for errors during its own work. */
    uint32_t start = v8c_clock();
    uint32_t status;
    while ((status = *PI_STATUS) & 3u) {
        if (v8c_clock() - start >= TICKS_FROM_MS(250))
            v8c_retain(controller, 101);
    }
    if (status & 4u) {
        if (handoff_resets)
            v8c_retain(controller, 114);
        ++handoff_resets;
        *PI_STATUS = 3;
        MEMORY_BARRIER();
        v8c_idle(controller);
    }
    int rc = 0;
    while (sectors) {
        uint32_t count = sectors > V8C_MAX ? V8C_MAX : sectors;
        rc = tb_sc64_pwd0_read_sectors(controller, lba, count, dst);
        if (rc)
            break;
        dst = (uint8_t *)dst + count * SECTOR_BYTES;
        lba += count;
        sectors -= count;
    }
    set_PI_interrupt(pi_irq);
    set_CART_interrupt(cart_irq);
    if (controller->failure == 8 &&
        (controller->armed != controller->restored || (controller->last_mode >> 16) != 0x5b06))
        return message("PWD0_FAST_MODE: expected SC64 mode 0x5b06");
#else
    int rc = cart_card_rd_dram(dst, lba, sectors);
#endif
    if (rc == 0)
        return 0;
    snprintf(error, sizeof(error), "SD read failed at LBA %u (%u sectors, rc %d)",
             (unsigned)lba, (unsigned)sectors, rc);
    return -1;
}

int tb_sd_read_at(uint32_t offset, void *dst, size_t size)
{
    error[0] = 0;
    if (!ready)
        return message("Model file not open");
    if (tb_disk_read(&disk, offset, dst, size) != 0)
        return error[0] ? -1 : message("Model read outside the file");
    return 0;
}

const char *tb_sd_error(void)
{
    return error[0] ? error : NULL;
}

void tb_sd_close(void)
{
    ready = false;
    disk.partial_valid = false;
    if (mounted) {
        debug_close_sdfs();
        cart_exit();
        mounted = false;
    }
}

#ifdef TB_MODEL_CONFIG
unsigned tb_sd_pi_handoff_resets(void)
{
    return handoff_resets;
}
#endif

#ifdef TB_MODEL_CONFIG
void tb_sd_begin_token(unsigned index)
{
    phase_io = index ? &later_io : &first_io;
}

static void log_io(const char *phase, const struct v8_image_c *io)
{
    debugf("TB_SD_IO,phase=%s,reads=%" PRIu32 ",sectors=%" PRIu32
           ",select=%" PRIu64 ",sd=%" PRIu64 ",pi=%" PRIu64
           ",arm=%" PRIu64 ",cache=%" PRIu64 ",join=%" PRIu64
           ",restore=%" PRIu64 "\n", phase, io->calls, io->sectors,
           io->select_ticks, io->sd_ticks, io->pi_ticks, io->arm_ticks,
           io->cache_ticks, io->join_ticks, io->restore_ticks);
}

void tb_sd_log_io(void)
{
    log_io("metadata", &metadata_io);
    log_io("first", &first_io);
    log_io("later", &later_io);
}
#endif
