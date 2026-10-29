#ifndef T64_SD_PROBE_GEOMETRY_H
#define T64_SD_PROBE_GEOMETRY_H
/* Read-only on-media geometry guard. Never infers capacity from cart SDRAM.
 *
 * An MBR FAT/exFAT partition or FAT superfloppy must cover all requested
 * sector addresses. This validates self-reported filesystem layout, NOT
 * physical CSD capacity or data ownership. Malformed/GPT media fail closed.
 * No formatter, host filesystem write or partition modification is used.
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define T64_SD_SECTOR_SIZE 512u

typedef struct {
    uint32_t partition_first_lba;
    uint32_t partition_last_lba;
    uint32_t declared_sectors;
    uint8_t layout; /* 1=MBR, 2=FAT superfloppy */
} t64_sd_geometry_t;

static inline uint16_t t64_sd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline uint32_t t64_sd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
        ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline bool t64_sd_partition_type(uint8_t t) {
    return t == 0x06 || t == 0x07 || t == 0x0B ||
           t == 0x0C || t == 0x0E;
}
static inline bool t64_sd_geometry_from_sector0(
    const uint8_t *sector, uint32_t first_requested,
    uint32_t last_requested, t64_sd_geometry_t *out)
{
    if (!sector || !out || first_requested > last_requested ||
        sector[510] != 0x55 || sector[511] != 0xAA)
        return false;
    *out = (t64_sd_geometry_t){0};
    /* Standard FAT/exFAT MBR. Partition must cover the entire read range;
     * 64-bit addition prevents a forged 32-bit overflow. */
    for (unsigned i = 0; i != 4; ++i) {
        const uint8_t *entry = sector + 446 + 16 * i;
        if (!t64_sd_partition_type(entry[4]))
            continue;
        uint32_t start = t64_sd_le32(entry + 8);
        uint32_t length = t64_sd_le32(entry + 12);
        if (!start || !length)
            continue;
        uint64_t end = (uint64_t)start + length - 1u;
        if (start <= first_requested && end >= last_requested &&
            end <= UINT32_MAX) {
            out->partition_first_lba = start;
            out->partition_last_lba = (uint32_t)end;
            out->declared_sectors = length;
            out->layout = 1;
            return true;
        }
    }
    /* Superfloppy volumes have their BPB directly in LBA0. Reject sector
     * sizes !=512, non-FAT signatures and claimed capacity < required. */
    if (t64_sd_le16(sector + 11) != T64_SD_SECTOR_SIZE ||
        (sector[0] != 0xEB && sector[0] != 0xE9) ||
        !((memcmp(sector + 54, "FAT", 3) == 0) ||
          (memcmp(sector + 82, "FAT", 3) == 0)))
        return false;
    uint32_t sectors16 = t64_sd_le16(sector + 19);
    uint32_t sectors = sectors16 ? sectors16 : t64_sd_le32(sector + 32);
    if (sectors <= last_requested)
        return false;
    out->partition_first_lba = 0;
    out->partition_last_lba = sectors - 1u;
    out->declared_sectors = sectors;
    out->layout = 2;
    return true;
}
#endif /* T64_SD_PROBE_GEOMETRY_H */
