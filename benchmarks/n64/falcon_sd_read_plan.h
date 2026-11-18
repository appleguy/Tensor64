#ifndef T64_FALCON_SD_READ_PLAN_H
#define T64_FALCON_SD_READ_PLAN_H

#include <stdbool.h>
#include <stdint.h>

#define SD_CARD_SECTOR_BYTES 512u
#define SD_CARD_READ_MAX_SECTORS 16u
#define SD_CARD_CACHE_LINE_BYTES 16u

typedef struct {
    uint32_t sector_offset;
    uint32_t sectors;
    uint32_t copy_bytes;
    bool direct;
} falcon_sd_read_chunk_t;

/* Caller bounds the request to the logical bank and supplies a nonzero size.
 * A cart DMA requires at least 8-byte alignment, but the post-DMA cache
 * invalidate requires a whole, isolated 16-byte line. The bounce buffer
 * supplies that isolation for partial sectors or misaligned destinations. */
static inline falcon_sd_read_chunk_t falcon_sd_read_chunk(
    uint32_t offset, uint32_t bytes, uintptr_t dst, bool allow_direct)
{
    uint32_t sector_offset = offset % SD_CARD_SECTOR_BYTES;
    bool direct = allow_direct && sector_offset == 0 && bytes >= SD_CARD_SECTOR_BYTES
        && dst % SD_CARD_CACHE_LINE_BYTES == 0;
    uint32_t sectors = direct ? bytes / SD_CARD_SECTOR_BYTES :
        (uint32_t)(((uint64_t)sector_offset + bytes + SD_CARD_SECTOR_BYTES - 1u) /
            SD_CARD_SECTOR_BYTES);
    if (sectors > SD_CARD_READ_MAX_SECTORS) sectors = SD_CARD_READ_MAX_SECTORS;
    uint32_t available = sectors * SD_CARD_SECTOR_BYTES - sector_offset;
    return (falcon_sd_read_chunk_t){
        sector_offset, sectors, bytes < available ? bytes : available, direct,
    };
}

#endif
