/*
 * Per-pack weight check functions, payload generator and test injections.
 * Shared by the probe ROM (big-endian N64) and the host oracle (any endianness): no libdragon includes.
 * Design and predictions: docs/research_notes/2026-10-24_fast_pi_per_pack_check_design_v1.md
 *   crc32  zlib CRC32 over the pack bytes, slice-by-4 (option C of the note)
 *   fl64   Fletcher-64 over big-endian 64-bit words: s1 += w; s2 += s1 (option E)
 *   sig16  8 lanes x 16 bit: lane-wise sum, mod 2^16, of every 16-byte vector (what an RSP `lqv` + `vaddc` produces)
 */
#ifndef T64_WC_CHECKS_H
#define T64_WC_CHECKS_H
#include <stddef.h>
#include <stdint.h>

#define WC_PACKS 6u
#define WC_PACK_BYTES 1378688u
#define WC_PACK_WORDS (WC_PACK_BYTES / 4u)
#define WC_SEED 0x9E3779B9u
#define WC_CHECK_ENTRY_BYTES 64u /* crc32 u32, pad u32, fl_s1 u64, fl_s2 u64, sig[8] u16, zero pad to 64 */

enum { WC_KIND_CRC32 = 0, WC_KIND_FL64 = 1, WC_KIND_SIG16 = 2, WC_NKINDS = 3 };
enum { WC_INJ_NONE = 0, WC_INJ_BITFLIP = 1, WC_INJ_STALE = 2, WC_INJ_SWAP4 = 3 };

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define WC_BE 1
#else
#define WC_BE 0
#endif

static inline uint32_t wc_be32(const void *p) {
#if WC_BE
    return *(const volatile uint32_t *)p;
#else
    const uint8_t *b = (const uint8_t *)p;
    return ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | b[3];
#endif
}
static inline void wc_set_be32(void *p, uint32_t v) {
#if WC_BE
    *(volatile uint32_t *)p = v;
#else
    uint8_t *b = (uint8_t *)p;
    b[0] = (uint8_t)(v >> 24); b[1] = (uint8_t)(v >> 16); b[2] = (uint8_t)(v >> 8); b[3] = (uint8_t)v;
#endif
}
static inline uint64_t wc_be64(const void *p) {
#if WC_BE
    return *(const volatile uint64_t *)p;
#else
    return ((uint64_t)wc_be32(p) << 32) | wc_be32((const uint8_t *)p + 4);
#endif
}

/* ---- payload: pack p, word w = xorshift32 stream seeded WC_SEED * (p + 1), stored big-endian ---- */
static inline uint32_t wc_xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *s = x;
}
static inline uint32_t wc_payload_seed(unsigned pack) { return WC_SEED * (pack + 1u); }

/* ---- crc32 (zlib), slice-by-4 ---- */
static uint32_t wc_crc_tab[4][256];
static inline void wc_crc_init(void) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        wc_crc_tab[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i)
        for (int t = 1; t < 4; ++t) wc_crc_tab[t][i] = (wc_crc_tab[t - 1][i] >> 8) ^ wc_crc_tab[0][wc_crc_tab[t - 1][i] & 0xFFu];
}
static inline uint32_t wc_bswap32(uint32_t w) {
    return (w >> 24) | ((w >> 8) & 0xFF00u) | ((w << 8) & 0xFF0000u) | (w << 24);
}
static inline uint32_t wc_crc32(const void *p, size_t nbytes) {
    uint32_t c = ~0u;
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < nbytes; i += 4) {
        c ^= wc_bswap32(wc_be32(b + i)); /* zlib consumes bytes b0..b3 as b0 | b1<<8 | ... */
        c = wc_crc_tab[3][c & 0xFFu] ^ wc_crc_tab[2][(c >> 8) & 0xFFu] ^ wc_crc_tab[1][(c >> 16) & 0xFFu] ^ wc_crc_tab[0][c >> 24];
    }
    return ~c;
}

/* ---- fl64 ---- */
static inline void wc_fl64(const void *p, size_t nbytes, uint64_t out[2]) {
    uint64_t s1 = 0, s2 = 0;
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < nbytes; i += 8) { s1 += wc_be64(b + i); s2 += s1; }
    out[0] = s1; out[1] = s2;
}

/* ---- sig16 ---- */
static inline void wc_sig16(const void *p, size_t nbytes, uint16_t lane[8]) {
    uint32_t hi[4] = {0, 0, 0, 0}, lo[4] = {0, 0, 0, 0};
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < nbytes; i += 16)
        for (int j = 0; j < 4; ++j) {
            uint32_t w = wc_be32(b + i + 4u * (unsigned)j);
            hi[j] += w >> 16; lo[j] += w & 0xFFFFu;
        }
    for (int j = 0; j < 4; ++j) { lane[2 * j] = (uint16_t)hi[j]; lane[2 * j + 1] = (uint16_t)lo[j]; }
}

/* ---- test injections (applied to the buffer through the uncached alias on the ROM) ---- */
static inline unsigned wc_inj_word(int mode, unsigned pack) {
    switch (mode) {
    case WC_INJ_BITFLIP: return 4096u + 17u * pack;
    case WC_INJ_STALE: return 777u;
    case WC_INJ_SWAP4: return 1000u;
    default: return 0u;
    }
}
static inline void wc_inject(void *buf, int mode, unsigned pack) {
    uint8_t *b = (uint8_t *)buf;
    unsigned i = wc_inj_word(mode, pack);
    if (mode == WC_INJ_BITFLIP) {
        wc_set_be32(b + 4u * i, wc_be32(b + 4u * i) ^ (1u << (pack + 3u)));
    } else if (mode == WC_INJ_STALE) {
        wc_set_be32(b + 4u * i, wc_be32(b + 4u * (i - 1u)));
    } else if (mode == WC_INJ_SWAP4) {
        uint32_t a = wc_be32(b + 4u * i), c = wc_be32(b + 4u * (i + 4u));
        wc_set_be32(b + 4u * i, c); wc_set_be32(b + 4u * (i + 4u), a);
    }
}
#endif
