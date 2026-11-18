/* Host-only read-plan calculator. No ROM/device I/O. */
#include "../falcon_sd_read_plan.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#define W8_LOGICAL_BYTES UINT32_C(103345920)
#define W8_SECTORS UINT32_C(201848)

int main(int argc, char **argv)
{
    const bool detail = argc == 2 && !strcmp(argv[1], "--chunks");
    if (argc != 1 && !detail)
        return 2;
    uint32_t offset, len, residue, mode;
    int fields;
    while ((fields = scanf("%" SCNu32 " %" SCNu32 " %" SCNu32 " %" SCNu32,
                     &offset, &len, &residue, &mode)) == 4) {
        if (offset >= W8_LOGICAL_BYTES || !len || len > W8_LOGICAL_BYTES - offset ||
            residue >= SD_CARD_CACHE_LINE_BYTES || mode > 1)
            return 2;
        uint32_t calls = 0, sectors = 0, direct = 0, bounced = 0, done = 0;
        while (done < len) {
            falcon_sd_read_chunk_t chunk =
                falcon_sd_read_chunk(offset + done, len - done, residue + done, mode);
            if (!chunk.copy_bytes || chunk.copy_bytes > len - done || !chunk.sectors ||
                chunk.sectors > SD_CARD_READ_MAX_SECTORS ||
                (offset + done) / SD_CARD_SECTOR_BYTES + chunk.sectors > W8_SECTORS)
                return 3;
            if (detail)
                printf("C %" PRIu32 " %" PRIu32 " %" PRIu32 " %" PRIu32 " %d\n",
                       (offset + done) / SD_CARD_SECTOR_BYTES, chunk.sectors,
                       chunk.sector_offset, chunk.copy_bytes, chunk.direct);
            calls++;
            sectors += chunk.sectors;
            if (chunk.direct)
                direct += chunk.copy_bytes;
            else
                bounced += chunk.copy_bytes;
            done += chunk.copy_bytes;
        }
        printf("%s%" PRIu32 " %" PRIu32 " %" PRIu32 " %" PRIu32 "\n",
               detail ? "T " : "", calls, sectors, direct, bounced);
    }
    return fields == EOF && !ferror(stdin) && !ferror(stdout) ? 0 : 4;
}
