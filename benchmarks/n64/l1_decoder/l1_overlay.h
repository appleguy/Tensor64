/*
 * l1_overlay.h — step 3b: 32 KiB RDRAM code-overlay slot with SD backing.
 *
 * The cold tail of the DEPLOY image (printf/scanf family, FAT, debug/USB,
 * time/zone — see RUNTIME-NOTES.md step-3b split) stays on cartridge SD and
 * is paged into one RDRAM slot on demand. There is no cart-XIP on this boot
 * path (IPL3 stage 2 PI-DMA-copies every PT_LOAD into RDRAM at its VMA), so
 * the overlay slot must reclaim RDRAM space, and loaded code executes from
 * that RDRAM slot.
 *
 * Swap contract (caller's responsibility, per the rsp_imem_paging precedent):
 * load only at declared safe points, own the DMA path exclusively, and never
 * overwrite the code the CPU is executing from. This module writes the slot,
 * pushes it to RDRAM (data-cache writeback+invalidate) and invalidates the
 * instruction-cache lines so the CPU refetches the new code.
 *
 * The console build reads the backing blob from cartridge SD one sector at a
 * time through a 64 B-aligned RDRAM bounce with cart_card_rd_dram and the PI
 * reset-count guard (same pattern as l1_sd_tier.c; sdtier RESULT §2: never
 * target cart SDRAM with SD reads during decode). The host build serves from
 * an attached in-memory copy.
 */
#ifndef L1_OVERLAY_H
#define L1_OVERLAY_H

#include <stddef.h>
#include <stdint.h>

/*
 * Attach an overlay backing blob for on-demand loads.
 *
 * blob: bytes of the overlay image (concatenated slot payloads); size: its
 * length. The host build takes its own copy (the blob may be freed by the
 * caller afterwards). The console build reads the image from cartridge SD, so
 * it records only the size and makes no RAM copy. Returns 1 on success, 0
 * when the arguments are invalid or a previous attachment has not been
 * released. On failure the previous attachment is left untouched.
 */
int l1_overlay_attach(const uint8_t *blob, size_t size);

/*
 * Boot the overlay staging.
 *
 * lba_base: first SD LBA of the backing window. size: exact byte length of
 * the backing image. Card geometry bounds (SD_LBA_MIN..SD_LBA_MAX) are the
 * caller's responsibility; this function does not re-validate SD geometry.
 *
 * Console build: verifies the cartridge is an SC64 card (cart_init,
 * cart_type == CART_SC) and brings the card up (cart_card_init); returns 1 on
 * success, 0 on failure.
 *
 * Host build: no cartridge exists. Requires an in-memory blob attached first;
 * reads are served from that blob. Returns 1 on success, 0 otherwise.
 *
 * l1_overlay_load fails until boot succeeds.
 */
int l1_overlay_boot(uint32_t lba_base, size_t size);

/*
 * Load n bytes of the backing image into the slot at offset.
 *
 * slot: the RDRAM overlay slot (caller-owned; at least slot_cap bytes).
 * offset: byte offset into the backing image. n: bytes to load. The caller
 * guarantees the slot is not the code the CPU is executing from (safe point).
 *
 * Returns 1 on success, 0 on error (not booted, bad slot/args, range outside
 * the backing image, or an SD read/PI-guard failure). On success the slot has
 * been written back to RDRAM and its instruction-cache lines invalidated, so
 * the loaded code is executable immediately.
 */
int l1_overlay_load(void *slot, size_t slot_cap, uint32_t offset, size_t n);

/*
 * Release the staging and the boot window. Safe to call at any time; clears
 * every counter. Returns 1 when something was released, 0 when nothing was
 * attached.
 */
int l1_overlay_release(void);

/* Stats for the runtime ledger / measurement tools. All read-only. */
struct l1_overlay_stats {
    int attached;         /* 1 once attach succeeded and release not called */
    int booted;           /* 1 once boot succeeded and release not called */
    uint32_t lba_base;    /* boot window base, 0 when not booted */
    uint64_t backing_size;/* bytes of the attached backing image */
    uint64_t loads;       /* successful l1_overlay_load calls */
    uint64_t sectors;     /* 512-B sectors fetched from SD (console only) */
    uint64_t bytes;       /* bytes loaded into slots */
};
struct l1_overlay_stats l1_overlay_stats_get(void);

#endif /* L1_OVERLAY_H */