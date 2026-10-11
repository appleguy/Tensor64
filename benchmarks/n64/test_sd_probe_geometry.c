/* Host-only fail-closed SD media layout parser tests. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "sd_probe_geometry.h"

static void le16(uint8_t *p, uint16_t x) {
    p[0] = x & 255;
    p[1] = x >> 8;
}
static void le32(uint8_t *p, uint32_t x) {
    p[0] = x & 255;
    p[1] = (x >> 8) & 255;
    p[2] = (x >> 16) & 255;
    p[3] = x >> 24;
}
int main(void)
{
    uint8_t sector[512] = {0};
    t64_sd_geometry_t g;
    sector[510] = 0x55; sector[511] = 0xAA;
    sector[446 + 4] = 0x0C;
    le32(sector + 446 + 8, 2048);
    le32(sector + 446 + 12, 8388608);
    assert(t64_sd_geometry_from_sector0(sector, 8192, 524544, &g));
    assert(g.layout == 1 && g.partition_first_lba == 2048);
    assert(g.partition_last_lba == 8390655);
    assert(!t64_sd_geometry_from_sector0(sector, 8192, 8390656, &g));
    sector[446 + 4] = 0xEE;  /* GPT requires a separately validated parser */
    assert(!t64_sd_geometry_from_sector0(sector, 8192, 524544, &g));
    sector[446 + 4] = 0x0C;
    le32(sector + 446 + 8, 0xFFFFFFF0u);
    le32(sector + 446 + 12, 500u); /* unsigned addition overflow */
    assert(!t64_sd_geometry_from_sector0(sector, 8192, 524544, &g));
    memset(sector, 0, sizeof(sector));
    sector[0] = 0xEB;
    sector[510] = 0x55; sector[511] = 0xAA;
    le16(sector + 11, 512);
    le32(sector + 32, 3000000);
    memcpy(sector + 82, "FAT32", 5);
    assert(t64_sd_geometry_from_sector0(sector, 8192, 524544, &g));
    assert(g.layout == 2 && g.partition_last_lba == 2999999);
    le16(sector + 11, 4096);
    assert(!t64_sd_geometry_from_sector0(sector, 8192, 524544, &g));
    le16(sector + 11, 512);
    le32(sector + 32, 500000);
    assert(!t64_sd_geometry_from_sector0(sector, 8192, 524544, &g));
    sector[511] = 0;
    assert(!t64_sd_geometry_from_sector0(sector, 8192, 524544, &g));
    puts("PASS sd geometry: MBR FAT, insufficient bound, GPT, overflow, BPB");
    return 0;
}
