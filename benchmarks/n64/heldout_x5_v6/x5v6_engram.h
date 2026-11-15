/* X5 v4 Engram stand-in helpers: LBA hashing, row decode, CRC. Portable C (N64 ROM and host tests, no libdragon).
 *
 * The LBA hash is a verbatim copy of sc64_sd_engram_calc_lba (benchmarks/n64/sc64_sd_engram.c, MurmurHash2 seed
 * 0x9747B28C over the four big-endian bytes of prev,curr) with the bank placed at LBAs [X5E_START_LBA, X5E_START_LBA +
 * X5E_SECTORS), the span ROM A / sd_tail_probe verified against the card geometry (8192..524288), 128 B entries (4 per
 * sector). test_x5v6_engram.c compiles the real sc64_sd_engram.c on the host, configures the same bank and compares.
 * The driver itself is NOT used on the console: its SC64 MMIO path is broken on hardware
 * (2026-10-19_sd_tail_probe_physical_results_v1.md finding 5); reads go through libcart cart_card_rd_dram.
 *
 * One token = 8 lookups = 2 orders (bigram, trigram) x 4 heads. calc_lba takes one (prev, curr) pair, so each lookup
 * derives its own "prev" key: order 2 uses prev, order 3 folds prev2 into prev, head k perturbs it (constants below).
 * This is a stand-in key derivation with the real hash, not the trained model's Engram v2 hash (engram_v2.py).
 *
 * Row layout (stand-in for Engram v2, INT4): the entry (slot 0..3 of the 512 B sector, 128 B apart) starts with 32 B
 * of packed INT4 codes (element 2m = high nibble of byte m, 2m+1 = low nibble; value = nibble - 8, the offset-binary
 * the model's INT4 tiles use) then a big-endian IEEE FP16 scale. Sector bytes on the card are whatever the card holds:
 * the ROM and verifier treat them as opaque data and prove consistency (see receipt), not content. */
#ifndef X5V6_ENGRAM_H
#define X5V6_ENGRAM_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { X5E_START_LBA = 8192, X5E_LBA_MAX = 524288, X5E_SECTORS = X5E_LBA_MAX - X5E_START_LBA + 1,
       X5E_ENTRIES_PER_SECTOR = 4, X5E_ENTRY_BYTES = 128, X5E_ROW_ELEMS = 64, X5E_LOOKUPS = 8, X5E_VEC = 512 };
/* Engram input vector stays 8 x 64 = X5E_VEC; the K/V outputs, norms and the residual update are residual-width wide (E_D_CFG). */
#ifndef E_D_CFG
#define E_D_CFG 512
#endif
#if E_D_CFG == 640
#define X5E_SQRT_D 25.298221281347036f /* sqrtf(640.0f), as e2e_core.h E_SQRT_D */
#else
#define X5E_SQRT_D 22.627416997969522f /* sqrtf(512.0f) */
#endif
enum { X5E_D = E_D_CFG };

static inline uint32_t x5e_murmur2(const uint8_t *key, size_t len, uint32_t seed) {
    const uint32_t m = 0x5BD1E995u; const int r = 24;
    uint32_t h = seed ^ (uint32_t)len;
    while (len >= 4) {
        uint32_t k = (uint32_t)key[0] | ((uint32_t)key[1] << 8) | ((uint32_t)key[2] << 16) | ((uint32_t)key[3] << 24);
        k *= m; k ^= k >> r; k *= m; h *= m; h ^= k; key += 4; len -= 4;
    }
    switch (len) {
        case 3: h ^= (uint32_t)key[2] << 16; /* fallthrough */
        case 2: h ^= (uint32_t)key[1] << 8;  /* fallthrough */
        case 1: h ^= (uint32_t)key[0]; h *= m; break;
        default: break;
    }
    h ^= h >> 13; h *= m; h ^= h >> 15;
    return h;
}
/* Same arithmetic as sc64_sd_engram_calc_lba with start_lba=X5E_START_LBA, total_sectors=X5E_SECTORS, entry_size=128. */
static inline uint32_t x5e_calc_lba(uint32_t prev, uint32_t curr, uint32_t *entry_in_sector) {
    uint8_t kb[4] = {(uint8_t)((prev >> 8) & 0xff), (uint8_t)(prev & 0xff), (uint8_t)((curr >> 8) & 0xff), (uint8_t)(curr & 0xff)};
    uint32_t h = x5e_murmur2(kb, 4, 0x9747B28Cu);
    uint32_t slots = (uint32_t)X5E_SECTORS * X5E_ENTRIES_PER_SECTOR;
    uint32_t idx = h % slots;
    if (entry_in_sector) *entry_in_sector = idx % X5E_ENTRIES_PER_SECTOR;
    return X5E_START_LBA + idx / X5E_ENTRIES_PER_SECTOR;
}
/* Lookup j = order*4 + head. ids[] is the token id sequence, i the index of the token being processed. Missing context = 0. */
static inline uint32_t x5e_lookup(const uint8_t *ids_be16, unsigned i, unsigned j, uint32_t *entry_in_sector) {
    uint32_t cur = ((uint32_t)ids_be16[2 * i] << 8) | ids_be16[2 * i + 1];
    uint32_t p1 = i >= 1 ? (((uint32_t)ids_be16[2 * (i - 1)] << 8) | ids_be16[2 * (i - 1) + 1]) : 0u;
    uint32_t p2 = i >= 2 ? (((uint32_t)ids_be16[2 * (i - 2)] << 8) | ids_be16[2 * (i - 2) + 1]) : 0u;
    unsigned order = j / 4u, head = j % 4u;
    uint32_t a = order == 0u ? p1 : ((p2 * 8209u + p1) & 0xffffu);
    uint32_t prev = (a * 40503u + head * 0x9E37u + order * 0x1234u) & 0xffffu;
    return x5e_calc_lba(prev, cur, entry_in_sector);
}
/* FP16 -> float; subnormals, Inf and NaN all map to 0.0f (VR4300 FPU subnormal trap rule; sector bytes are arbitrary). */
static inline float x5e_fp16_to_f32(uint16_t h) {
    uint32_t exp = (h >> 10) & 31u, man = h & 1023u, sign = (uint32_t)(h >> 15) << 31;
    if (exp == 0u || exp == 31u) return 0.0f;
    uint32_t bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    float f; memcpy(&f, &bits, 4); return f;
}
static inline void x5e_decode_row(const uint8_t *sector512, unsigned entry, float *out64) {
    const uint8_t *e = sector512 + (size_t)entry * X5E_ENTRY_BYTES;
    float sc = x5e_fp16_to_f32((uint16_t)(((unsigned)e[32] << 8) | e[33]));
    for (unsigned m = 0; m < 32; ++m) {
        out64[2 * m] = (float)((int)(e[m] >> 4) - 8) * sc;
        out64[2 * m + 1] = (float)((int)(e[m] & 15u) - 8) * sc;
    }
}
/* zlib-compatible CRC32 (start 0). */
static inline uint32_t x5e_crc32(uint32_t crc, const void *p, size_t n) {
    const uint8_t *b = p; crc = ~crc;
    while (n--) { crc ^= *b++; for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u))); }
    return ~crc;
}
/* CRC32 over big-endian bytes of n int32 values (host-endian independent). */
static inline uint32_t x5e_crc32_i32be(const int32_t *v, unsigned n) {
    uint32_t crc = 0;
    for (unsigned i = 0; i < n; ++i) {
        uint32_t u = (uint32_t)v[i]; uint8_t b[4] = {(uint8_t)(u >> 24), (uint8_t)(u >> 16), (uint8_t)(u >> 8), (uint8_t)u};
        crc = x5e_crc32(crc, b, 4);
    }
    return crc;
}
#endif
