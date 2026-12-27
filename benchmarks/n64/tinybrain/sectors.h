#ifndef TENSOR64_TINYBRAIN_SECTORS_H
#define TENSOR64_TINYBRAIN_SECTORS_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* The ROM passes libcart sectors, the host verifier supplies file-backed
 * sectors. No read crosses the last allocated sector or writes outside
 * the caller's buffer. All DMA destinations are cache-line aligned. */
enum { SECTOR_BYTES = 512, BOUNCE_SECTORS = 16, CACHE_LINE = 16 };

struct tb_disk {
    int (*read)(uint32_t lba, void *dst, uint32_t sectors);
    uint32_t base, bytes, partial_lba;
    bool partial_valid;
    _Alignas(CACHE_LINE) uint8_t bounce[BOUNCE_SECTORS * SECTOR_BYTES];
    _Alignas(CACHE_LINE) uint8_t partial[SECTOR_BYTES];
};

static int tb_disk_read(struct tb_disk *disk, uint32_t offset, void *dst, size_t size)
{
    if (offset > disk->bytes || size > disk->bytes - offset || (size && !dst))
        return -1;
    uint8_t *out = dst;
    while (size != 0) {
        uint32_t lba = disk->base + offset / SECTOR_BYTES;
        size_t skew = offset % SECTOR_BYTES;
        size_t n;
        if (skew || size < SECTOR_BYTES) {
            if (!disk->partial_valid || disk->partial_lba != lba) {
                disk->partial_valid = false;
                if (disk->read(lba, disk->partial, 1) != 0)
                    return -1;
                disk->partial_lba = lba;
                disk->partial_valid = true;
            }
            n = SECTOR_BYTES - skew;
            if (n > size)
                n = size;
            memcpy(out, disk->partial + skew, n);
        } else {
            uint32_t sectors = (uint32_t)(size / SECTOR_BYTES);
            bool aligned = (uintptr_t)out % CACHE_LINE == 0;
            if (!aligned && sectors > BOUNCE_SECTORS)
                sectors = BOUNCE_SECTORS;
            if (disk->read(lba, aligned ? out : disk->bounce, sectors) != 0)
                return -1;
            n = (size_t)sectors * SECTOR_BYTES;
            if (!aligned)
                memcpy(out, disk->bounce, n);
        }
        out += n;
        offset += (uint32_t)n;
        size -= n;
    }
    return 0;
}

#endif
