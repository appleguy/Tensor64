/*
 * l1_sd_engram.c — step 3c: deploy Engram rows served from cartridge SD.
 *
 * Console build (__mips__/MIPS): the row asset lives in cartridge SD space.
 * Each 64-byte row is one 512-byte sector read (8 rows share a sector, but
 * consecutive decoder keys are scattered across the table, so a row read is a
 * single sector). The read goes through an aligned RDRAM bounce with
 * cart_card_rd_dram, the data-cache writeback/invalidate and the PI reset-count
 * guard (the l1_sd_tier.c / l1_overlay.c pattern). No staging into cart SDRAM
 * (sdtier RESULT §2 forbids SD reads targeting cart SDRAM during decode) and no
 * RDRAM FIFO: l1_engram consumes each row immediately and retains no pointer.
 *
 * Host build: no cartridge exists. attach() takes an in-memory copy of the row
 * asset and rows are served from it.
 */
#include "l1_sd_engram.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) && (defined(__mips__) || defined(__mips64__) || defined(MIPS))
#define L1_SD_ENGRAM_CONSOLE 1
#include <libcart/cart.h>
#include <n64sys.h>
#include "../sc64aux.h"
#else
#define L1_SD_ENGRAM_CONSOLE 0
#endif

/* Module state: row window + stats counters. */
static int g_booted;                /* boot succeeded and release not called */
static uint32_t g_lba_base;
static uint64_t g_row_count;        /* rows in the window */
static uint64_t g_rows, g_sectors, g_bytes;

#if L1_SD_ENGRAM_CONSOLE
/* Cache ops over the toolchain intrinsics (l1_sd_tier.c pattern). */
static inline void kernel_cache_wbi(void *p, size_t n) {
    data_cache_hit_writeback_invalidate(p, n);
}
static inline void kernel_cache_inv(void *p, size_t n) {
    data_cache_hit_invalidate(p, n);
}

/* One-sector aligned bounce (cart_card_rd_dram needs a 64-byte-aligned RDRAM
 * destination; sector LBAs are the only granularity the SD path exposes). */
static uint8_t g_bounce[512] __attribute__((aligned(64)));
#endif

#if !L1_SD_ENGRAM_CONSOLE
/* Host backend: the caller's blob, copied by attach(). */
static uint8_t *g_blob;
#endif

static int engram_reset(void) {
    int had = g_row_count ? 1 : 0;
#if !L1_SD_ENGRAM_CONSOLE
    if (g_blob) { free(g_blob); g_blob = NULL; }
#endif
    g_booted = 0;
    g_lba_base = 0;
    g_row_count = 0;
    g_rows = 0;
    g_sectors = 0;
    g_bytes = 0;
    return had;
}

int l1_sd_engram_attach(const uint8_t *blob, size_t size) {
    if (g_row_count) return 0; /* previous attachment not released */
    if (size % L1_SD_ENGRAM_ROW_BYTES) return 0; /* asset is whole rows */
#if L1_SD_ENGRAM_CONSOLE
    /* Console: the asset is read from cartridge SD; record only the size. */
    (void)blob;
    if (!size) return 0;
    g_row_count = size / L1_SD_ENGRAM_ROW_BYTES; /* provisional; boot confirms */
    return 1;
#else
    if (!blob || !size) return 0;
    uint8_t *copy = malloc(size);
    if (!copy) return 0;
    memcpy(copy, blob, size);
    g_blob = copy;
    g_row_count = size / L1_SD_ENGRAM_ROW_BYTES;
    return 1;
#endif
}

int l1_sd_engram_boot(uint32_t lba_base, uint32_t row_count) {
    if (!row_count) return 0;
    size_t size = (size_t)row_count * L1_SD_ENGRAM_ROW_BYTES;
#if L1_SD_ENGRAM_CONSOLE
    if (g_booted) return 0; /* already booted */
    if (g_row_count && size != g_row_count * L1_SD_ENGRAM_ROW_BYTES) return 0;
    if (cart_init() != 0 || cart_type != CART_SC) return 0;
    if (cart_card_init() != 0) return 0;
    g_booted = 1;
    g_lba_base = lba_base;
    g_row_count = row_count;
    return 1;
#else
    (void)lba_base; /* host path serves from the attached blob, no SD window */
    if (!g_blob) return 0; /* host requires an attached blob first */
    if (g_booted) return 0; /* already booted */
    if (size != g_row_count * L1_SD_ENGRAM_ROW_BYTES) return 0; /* blob is asset */
    g_booted = 1;
    return 1;
#endif
}

int l1_sd_engram_is_booted(void) {
    return g_booted;
}

int l1_sd_engram_row(uint32_t key, uint8_t *dst) {
    if (!g_booted) return 0; /* not booted */
    if (!dst || key >= g_row_count) return 0;
#if L1_SD_ENGRAM_CONSOLE
    /* 8 rows per 512-byte sector; one sector read serves the whole row. */
    uint32_t lba = g_lba_base + key / 8u;
    uint32_t in_sector = (key & 7u) * L1_SD_ENGRAM_ROW_BYTES;
    uint32_t reset_count = sc64aux_pi_reset_count();
    kernel_cache_wbi(g_bounce, sizeof g_bounce);
    if (cart_card_rd_dram(g_bounce, lba, 1u) != 0) return 0;
    if (sc64aux_pi_reset_count() != reset_count) return 0;
    kernel_cache_inv(g_bounce, sizeof g_bounce);
    memcpy(dst, g_bounce + in_sector, L1_SD_ENGRAM_ROW_BYTES);
    g_sectors++;
#else
    memcpy(dst, g_blob + (size_t)key * L1_SD_ENGRAM_ROW_BYTES,
           L1_SD_ENGRAM_ROW_BYTES);
#endif
    g_rows++;
    g_bytes += L1_SD_ENGRAM_ROW_BYTES;
    return 1;
}

int l1_sd_engram_release(void) {
    return engram_reset();
}

struct l1_sd_engram_stats l1_sd_engram_stats_get(void) {
    struct l1_sd_engram_stats s;
    s.attached = g_row_count ? 1 : 0;
    s.booted = g_booted;
    s.lba_base = g_lba_base;
    s.row_count = g_row_count;
    s.rows = g_rows;
    s.sectors = g_sectors;
    s.bytes = g_bytes;
    return s;
}