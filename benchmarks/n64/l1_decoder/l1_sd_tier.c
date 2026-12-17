/*
 * l1_sd_tier.c — step 3a: SD tier for the per-prompt tokenizer asset.
 *
 * Console build (__mips__/MIPS): the T64TOKC1 asset lives in cartridge SD
 * space. Reads are served one sector at a time through an aligned RDRAM
 * bounce with cart_card_rd_dram, the data-cache writeback/invalidate and the
 * PI reset-count guard (guest_binding.h pattern). No staging into cart SDRAM
 * (sdtier RESULT §2 forbids SD reads targeting cart SDRAM during decode).
 *
 * Host build: no cartridge exists. attach() takes an in-memory copy of the
 * asset and reads are served from it.
 */
#include "l1_sd_tier.h"
#include "../g3_champ16k_runtime_v1/visitor_cart_reader.h"
#include "../g3_champ16k_runtime_v1/visitor_cart_encode.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) && (defined(__mips__) || defined(__mips64__) || defined(MIPS))
#define L1_SD_TIER_CONSOLE 1
#include <libcart/cart.h>
#include <n64sys.h>
#include "../sc64aux.h"
#else
#define L1_SD_TIER_CONSOLE 0
#endif

/*
 * Module state. The visitor cart carries its own 512-byte hash-page cache;
 * attach/boot/release manage it plus the asset window and the stats counters.
 */
static visitor_cart g_cart;
static int g_cart_ready;           /* visitor_cart_init succeeded */
static uint32_t g_lba_base;        /* boot window base (console) */
static uint64_t g_asset_size;      /* attached asset length */
static uint64_t g_reads, g_sectors;

#if L1_SD_TIER_CONSOLE
/* Cache ops over the toolchain intrinsics (w7_overlap_v1/w7b_main.c pattern). */
static inline void kernel_cache_wbi(void *p, size_t n) {
    data_cache_hit_writeback_invalidate(p, n);
}
static inline void kernel_cache_inv(void *p, size_t n) {
    data_cache_hit_invalidate(p, n);
}

/* One-sector aligned bounce. cart_card_rd_dram needs a 64-byte-aligned RDRAM
 * destination; sector LBAs are the only granularity the SD path exposes. */
static uint8_t g_bounce[512] __attribute__((aligned(64)));
#endif

#if !L1_SD_TIER_CONSOLE
/* Host backend: the caller's blob, copied by attach(). */
static uint8_t *g_blob;
#endif

static int tier_reset(void) {
    int had = g_cart_ready || g_asset_size;
#if L1_SD_TIER_CONSOLE
    /* nothing else to drop: no RAM copy, cart state lives in libcart */
#else
    if (g_blob) { free(g_blob); g_blob = NULL; }
#endif
    memset(&g_cart, 0, sizeof g_cart);
    g_cart_ready = 0;
    g_lba_base = 0;
    g_asset_size = 0;
    g_reads = 0;
    g_sectors = 0;
    return had;
}

int l1_sd_tier_attach(const uint8_t *blob, size_t size) {
    if (g_cart_ready || g_asset_size) return 0; /* previous attachment not released */
#if L1_SD_TIER_CONSOLE
    /* Console: the asset is read from cartridge SD; record only the size. */
    (void)blob;
    if (!size) return 0;
    g_asset_size = size;
    return 1;
#else
    if (!blob || !size) return 0;
    uint8_t *copy = malloc(size);
    if (!copy) return 0;
    memcpy(copy, blob, size);
    g_blob = copy;
    g_asset_size = size;
    return 1;
#endif
}

#if L1_SD_TIER_CONSOLE
/*
 * Console read callback for the visitor reader: file-relative offset -> SD LBA.
 * Inverts cart_card_rd_dram (0 = success) into the visitor contract (nonzero =
 * success). Each request is served sector by sector through the aligned
 * bounce, with the PI reset-count guard per sector (guest_binding.h pattern).
 */
static int tier_read(void *opaque, uint32_t offset, void *dst, size_t n) {
    (void)opaque;
    if (offset > g_asset_size || n > g_asset_size - offset) return 0;
    uint32_t lba = g_lba_base + offset / 512u;
    uint32_t left = (uint32_t)n;
    uint32_t pos = offset;
    uint32_t reset_count = sc64aux_pi_reset_count();
    while (left) {
        uint32_t in_sector = pos & 511u;
        uint32_t chunk = 512u - in_sector;
        if (chunk > left) chunk = left;
        kernel_cache_wbi(g_bounce, sizeof g_bounce);
        if (cart_card_rd_dram(g_bounce, lba, 1u) != 0) return 0;
        if (sc64aux_pi_reset_count() != reset_count) return 0;
        kernel_cache_inv(g_bounce, sizeof g_bounce);
        memcpy((uint8_t *)dst + (pos - offset), g_bounce + in_sector, chunk);
        g_sectors++;
        pos += chunk;
        left -= chunk;
        lba++;
    }
    g_reads++;
    return 1;
}
#else
static int tier_read(void *opaque, uint32_t offset, void *dst, size_t n) {
    (void)opaque;
    if (!g_blob || offset > g_asset_size || n > g_asset_size - offset) return 0;
    memcpy(dst, g_blob + offset, n);
    g_reads++;
    return 1;
}
#endif

int l1_sd_tier_boot(uint32_t lba_base, size_t size) {
    (void)lba_base; /* host path serves from the attached blob, no SD window */
    if (!size || size > UINT32_MAX) return 0;
#if L1_SD_TIER_CONSOLE
    if (g_cart_ready) return 0; /* already booted */
    if (g_asset_size && g_asset_size != size) return 0; /* contradicts attach */
    if (cart_init() != 0 || cart_type != CART_SC) return 0;
    if (cart_card_init() != 0) return 0;
    g_lba_base = lba_base;
    g_asset_size = size;
    if (!visitor_cart_init(&g_cart, tier_read, NULL, (uint32_t)size)) {
        g_lba_base = 0;
        g_asset_size = 0;
        return 0;
    }
    g_cart_ready = 1;
    return 1;
#else
    if (!g_blob) return 0; /* host requires an attached blob first */
    if (g_cart_ready) return 0;
    if (size != g_asset_size) return 0; /* host blob is the asset */
    if (!visitor_cart_init(&g_cart, tier_read, NULL, (uint32_t)size)) return 0;
    g_cart_ready = 1;
    return 1;
#endif
}

unsigned l1_sd_tier_encode(const uint8_t *input, size_t n, uint32_t *out,
                           size_t out_cap) {
    if (!g_cart_ready) return 0;
    if (!input || !out || !n || n > 512 || !out_cap) return 0;
    if (out_cap > UINT32_MAX) return 0;
    return visitor_cart_encode(&g_cart, input, n, out, (unsigned)out_cap);
}

int l1_sd_tier_piece(uint32_t token, uint8_t *dst, size_t dst_cap,
                     size_t *length) {
    if (!g_cart_ready) return 0;
    size_t len = 0;
    int ok = visitor_cart_piece(&g_cart, token, dst, dst_cap, &len);
    if (length) *length = ok ? len : 0;
    return ok;
}

int l1_sd_tier_release(void) {
    return tier_reset();
}

struct l1_sd_tier_stats l1_sd_tier_stats_get(void) {
    struct l1_sd_tier_stats s;
    s.attached = g_asset_size ? 1 : 0;
    s.booted = g_cart_ready;
    s.lba_base = g_lba_base;
    s.asset_size = g_asset_size;
    s.reads = g_reads;
    s.sectors = g_sectors;
    return s;
}