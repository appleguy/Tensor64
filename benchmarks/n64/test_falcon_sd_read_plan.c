#include "falcon_sd_read_plan.h"

#include <assert.h>
#include <string.h>

#define BANK_LOGICAL_BYTES 103345920u
#define BANK_SECTORS 201848u

static uint8_t sector_byte(uint32_t addr)
{
    return (uint8_t)((addr * 53u) ^ (addr >> 9) ^ (addr >> 17));
}

/* Emulate whole-sector DMA, enforce its bounds and the cache API preconditions,
 * then compare the requested byte range and both adjacent guard regions. */
static void check_request(uint32_t offset, uint32_t size, unsigned residue,
    bool allow_direct)
{
    _Alignas(16) uint8_t output[32768];
    _Alignas(16) uint8_t bounce[SD_CARD_SECTOR_BYTES * SD_CARD_READ_MAX_SECTORS];
    uint8_t *start = output + 16 + residue;
    uint8_t *dest = start;
    uint32_t left = size;
    uint32_t next = offset;
    memset(output, 0xa5, sizeof(output));
    while (left) {
        falcon_sd_read_chunk_t c = falcon_sd_read_chunk(next, left,
            (uintptr_t)dest, allow_direct);
        uint32_t sector = next / SD_CARD_SECTOR_BYTES;
        uint32_t read_size = c.sectors * SD_CARD_SECTOR_BYTES;
        uint8_t *dma = c.direct ? dest : bounce;
        assert(c.sectors > 0 && c.sectors <= SD_CARD_READ_MAX_SECTORS);
        assert(sector + c.sectors <= BANK_SECTORS);
        assert((uintptr_t)dma % 16 == 0 && read_size % 16 == 0);
        assert(c.sector_offset == next % SD_CARD_SECTOR_BYTES);
        assert(c.copy_bytes > 0 && c.copy_bytes <= left);
        assert(c.sector_offset + c.copy_bytes <= read_size);
        if (c.direct) {
            assert(allow_direct && c.sector_offset == 0 && c.copy_bytes == read_size);
        }
        for (uint32_t i = 0; i < read_size; i++) {
            dma[i] = sector_byte(sector * SD_CARD_SECTOR_BYTES + i);
        }
        if (!c.direct) memcpy(dest, bounce + c.sector_offset, c.copy_bytes);
        next += c.copy_bytes;
        dest += c.copy_bytes;
        left -= c.copy_bytes;
    }
    for (uint32_t i = 0; i < size; i++) assert(start[i] == sector_byte(offset + i));
    for (uint8_t *p = output; p < start; p++) assert(*p == 0xa5);
    for (uint8_t *p = dest; p < output + sizeof(output); p++) assert(*p == 0xa5);
}

int main(void)
{
    static const uint32_t sizes[] = {1, 511, 512, 513, 8191, 8192, 8193, 18003};
    static const uint32_t offsets[] = {0, 1, 511, 512, 4096, 8111, 8192};
    assert(falcon_sd_read_chunk(0, 512, 0x1000, true).direct);
    assert(!falcon_sd_read_chunk(0, 512, 0x1008, true).direct);
    assert(!falcon_sd_read_chunk(0, 512, 0x1000, false).direct);
    assert(falcon_sd_read_chunk(0, 513, 0x1000, true).copy_bytes == 512);
    for (unsigned d = 0; d < 2; d++) {
        for (unsigned r = 0; r < 16; r++) {
            for (unsigned i = 0; i < sizeof(sizes) / sizeof(*sizes); i++) {
                for (unsigned j = 0; j < sizeof(offsets) / sizeof(*offsets); j++) {
                    check_request(offsets[j], sizes[i], r, d);
                }
                check_request(BANK_LOGICAL_BYTES - sizes[i], sizes[i], r, d);
            }
        }
    }
    return 0;
}
