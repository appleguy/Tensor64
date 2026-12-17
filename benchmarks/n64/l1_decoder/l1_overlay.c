/*
 * l1_overlay.c — step 3b: 32 KiB RDRAM code-overlay slot with SD backing.
 *
 * Console build (__mips__/MIPS): the backing image lives in cartridge SD
 * space. Loads are served one sector at a time through an aligned RDRAM
 * bounce with cart_card_rd_dram and the PI reset-count guard (same pattern as
 * l1_sd_tier.c). No staging into cart SDRAM (sdtier RESULT §2).
 *
 * Host build: no cartridge exists. attach() takes an in-memory copy of the
 * image and loads are served from it.
 */
#include "l1_overlay.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) && (defined(__mips__) || defined(__mips64__) || defined(MIPS))
#define L1_OVERLAY_CONSOLE 1
#include <libcart/cart.h>
#include <n64sys.h>
#include "../sc64aux.h"
#else
#define L1_OVERLAY_CONSOLE 0
#endif

/* Module state: backing window + stats counters. */
static int g_booted;                /* boot succeeded and release not called */
static uint32_t g_lba_base;
static uint64_t g_backing_size;
static uint64_t g_loads, g_sectors, g_bytes;

#if L1_OVERLAY_CONSOLE
/* Cache ops over the toolchain intrinsics (l1_sd_tier.c pattern). */
static inline void kernel_cache_wbi(void *p, size_t n) {
    data_cache_hit_writeback_invalidate(p, n);
}
static inline void kernel_cache_inv(void *p, size_t n) {
    data_cache_hit_invalidate(p, n);
}

/* One-sector aligned bounce (cart_card_rd_dram needs a 64-byte-aligned
 * RDRAM destination; sector LBAs are the only granularity the SD path
 * exposes). */
static uint8_t g_bounce[512] __attribute__((aligned(64)));
#endif

#if !L1_OVERLAY_CONSOLE
/* Host backend: the caller's blob, copied by attach(). */
static uint8_t *g_blob;
#endif

static int overlay_reset(void) {
    int had = g_backing_size ? 1 : 0;
#if !L1_OVERLAY_CONSOLE
    if (g_blob) { free(g_blob); g_blob = NULL; }
#endif
    g_booted = 0;
    g_lba_base = 0;
    g_backing_size = 0;
    g_loads = 0;
    g_sectors = 0;
    g_bytes = 0;
    return had;
}

int l1_overlay_attach(const uint8_t *blob, size_t size) {
    if (g_backing_size) return 0; /* previous attachment not released */
#if L1_OVERLAY_CONSOLE
    /* Console: the image is read from cartridge SD; record only the size. */
    (void)blob;
    if (!size) return 0;
    g_backing_size = size;
    return 1;
#else
    if (!blob || !size) return 0;
    uint8_t *copy = malloc(size);
    if (!copy) return 0;
    memcpy(copy, blob, size);
    g_blob = copy;
    g_backing_size = size;
    return 1;
#endif
}

int l1_overlay_boot(uint32_t lba_base, size_t size) {
    if (!size || size > UINT32_MAX) return 0;
#if L1_OVERLAY_CONSOLE
    if (g_booted) return 0; /* already booted */
    if (g_backing_size && g_backing_size != size) return 0; /* contradicts attach */
    if (cart_init() != 0 || cart_type != CART_SC) return 0;
    if (cart_card_init() != 0) return 0;
    g_booted = 1;
    g_lba_base = lba_base;
    g_backing_size = size;
    return 1;
#else
    (void)lba_base; /* host path serves from the attached blob, no SD window */
    if (!g_blob) return 0; /* host requires an attached blob first */
    if (g_booted) return 0; /* already booted */
    if (size != g_backing_size) return 0; /* host blob is the image */
    g_booted = 1;
    return 1;
#endif
}

int l1_overlay_load(void *slot, size_t slot_cap, uint32_t offset, size_t n) {
    if (!g_booted) return 0; /* not booted */
    if (!slot || !n || n > slot_cap) return 0;
    if (offset > g_backing_size || n > g_backing_size - offset) return 0;
#if L1_OVERLAY_CONSOLE
    uint32_t lba = g_lba_base + offset / 512u;
    uint32_t left = (uint32_t)n;
    uint32_t pos = offset;
    uint32_t reset_count = sc64aux_pi_reset_count();
    uint8_t *dst = (uint8_t *)slot;
    while (left) {
        uint32_t in_sector = pos & 511u;
        uint32_t chunk = 512u - in_sector;
        if (chunk > left) chunk = left;
        kernel_cache_wbi(g_bounce, sizeof g_bounce);
        if (cart_card_rd_dram(g_bounce, lba, 1u) != 0) return 0;
        if (sc64aux_pi_reset_count() != reset_count) return 0;
        kernel_cache_inv(g_bounce, sizeof g_bounce);
        memcpy(dst + (pos - offset), g_bounce + in_sector, chunk);
        g_sectors++;
        pos += chunk;
        left -= chunk;
        lba++;
    }
    /* Push the slot to RDRAM and drop stale I-cache lines so the CPU
     * refetches the newly loaded code. */
    data_cache_hit_writeback_invalidate((volatile void *)slot, n);
    inst_cache_hit_invalidate((volatile void *)slot, n);
#else
    memcpy(slot, g_blob + offset, n);
#endif
    g_loads++;
    g_bytes += n;
    return 1;
}

int l1_overlay_release(void) {
    return overlay_reset();
}

struct l1_overlay_stats l1_overlay_stats_get(void) {
    struct l1_overlay_stats s;
    s.attached = g_backing_size ? 1 : 0;
    s.booted = g_booted;
    s.lba_base = g_lba_base;
    s.backing_size = g_backing_size;
    s.loads = g_loads;
    s.sectors = g_sectors;
    s.bytes = g_bytes;
    return s;
}