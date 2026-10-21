/* Host test: x5e_calc_lba must equal the repository driver's sc64_sd_engram_calc_lba for the same bank; row decode and CRCs. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "x5v4_engram.h"
#include "sc64_sd_engram.h"

int main(void) {
    t64_sd_engram_config_t cfg = {X5E_START_LBA, X5E_SECTORS, 128, 64, SC64_SD_ENGRAM_SDRAM_STAGING, true};
    assert(sc64_sd_engram_init(&cfg) == 0);          /* host build: mock MMIO, config only */
    uint32_t seed = 12345u;
    for (unsigned n = 0; n < 200000; ++n) {
        seed = seed * 1664525u + 1013904223u; uint32_t p = seed >> 16;
        seed = seed * 1664525u + 1013904223u; uint32_t c = seed >> 16;
        uint32_t e1 = 9, e2 = 9;
        uint32_t l1 = sc64_sd_engram_calc_lba(p, c, &e1), l2 = x5e_calc_lba(p, c, &e2);
        assert(l1 == l2 && e1 == e2 && l2 >= X5E_START_LBA && l2 <= X5E_LBA_MAX && e2 < 4);
    }
    /* lookups: 8 per token, deterministic, distinct keys per (order, head) for a typical context */
    uint8_t ids[2 * 4] = {0, 5, 1, 2, 3, 4, 0x1f, 0xff};
    uint32_t seen[8]; unsigned distinct = 0;
    for (unsigned j = 0; j < 8; ++j) {
        uint32_t e; seen[j] = x5e_lookup(ids, 3, j, &e) * 4 + e;
        unsigned dup = 0; for (unsigned q = 0; q < j; ++q) dup |= seen[q] == seen[j];
        distinct += !dup;
    }
    assert(distinct == 8);
    assert(x5e_lookup(ids, 0, 0, NULL) >= X5E_START_LBA);                 /* missing context = 0 */
    /* FP16 and row decode */
    assert(x5e_fp16_to_f32(0x3c00) == 1.0f && x5e_fp16_to_f32(0xc000) == -2.0f && x5e_fp16_to_f32(0x0001) == 0.0f &&
           x5e_fp16_to_f32(0x7c00) == 0.0f && x5e_fp16_to_f32(0x7e00) == 0.0f && x5e_fp16_to_f32(0x0000) == 0.0f);
    uint8_t sec[512]; memset(sec, 0, sizeof sec);
    uint8_t *e = sec + 2 * 128; for (unsigned m = 0; m < 32; ++m) e[m] = (uint8_t)(((m & 15u) << 4) | (15u - (m & 15u))); e[32] = 0x40; e[33] = 0x00; /* scale 2.0 */
    float out[64]; x5e_decode_row(sec, 2, out);
    assert(out[0] == (0 - 8) * 2.0f && out[1] == (15 - 8) * 2.0f && out[2] == (1 - 8) * 2.0f);
    assert(out[62] == ((31 & 15) - 8) * 2.0f && out[63] == (15 - (31 & 15) - 8) * 2.0f);
    /* CRC32 matches the zlib check value */
    assert(x5e_crc32(0, "123456789", 9) == 0xCBF43926u);
    int32_t v[2] = {0x01020304, -1}; uint8_t be[8] = {1, 2, 3, 4, 255, 255, 255, 255};
    assert(x5e_crc32_i32be(v, 2) == x5e_crc32(0, be, 8));
    puts("x5v4 engram tests: PASS"); return 0;
}
