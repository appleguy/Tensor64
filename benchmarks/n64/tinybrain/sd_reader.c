#include "sd_reader.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include <libdragon.h>
#include <fatfs/ff.h>
#include <libcart/cart.h>

#include "sectors.h"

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
    return 0;
}

static int read_sectors(uint32_t lba, void *dst, uint32_t sectors)
{
    int rc = cart_card_rd_dram(dst, lba, sectors);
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
