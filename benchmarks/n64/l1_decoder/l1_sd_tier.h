/*
 * l1_sd_tier.h — step 3a: SD tier for the per-prompt tokenizer asset.
 *
 * The tokenizer asset (T64TOKC1, built by
 * benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_layout.py) is staged in
 * cartridge SD space and read on demand. This module owns the staging window
 * and the visitor-cart encode/piece entry points; the decoder prompt wiring
 * (step 3a follow-up) will call l1_sd_tier_encode / l1_sd_tier_piece per
 * prompt and release the staging after encoding.
 *
 * The visitor reader callback contract (visitor_cart_reader.h): read returns
 * nonzero on success, zero on error. cart_card_rd_dram is the inverse (0 =
 * success), so the console backend inverts it. Reads go through an aligned
 * RDRAM bounce with the data-cache writeback/invalidate and the PI reset-count
 * guard, following the guest_binding.h SD read pattern; the console backend
 * must not target cart SDRAM (sdtier RESULT §2), so no staging into cart SDRAM
 * here.
 *
 * The host build (non-MIPS) has no cartridge: attach() takes an in-memory
 * blob instead, which is what the host tests and any offline tooling use.
 */
#ifndef L1_SD_TIER_H
#define L1_SD_TIER_H

#include <stddef.h>
#include <stdint.h>

/*
 * Attach a tokenizer asset blob for on-demand reads.
 *
 * blob: bytes of the T64TOKC1 asset; size: its length. The host build takes
 * its own copy (the blob may be freed by the caller afterwards). The console
 * build reads the asset from cartridge SD, so it records only the size and
 * makes no RAM copy. Returns 1 on success, 0 when the arguments are invalid
 * or a previous attachment has not been released. On failure the previous
 * attachment is left untouched.
 */
int l1_sd_tier_attach(const uint8_t *blob, size_t size);

/*
 * Boot the tokenizer staging.
 *
 * lba_base: first SD LBA of the asset window. size: exact byte length of the
 * asset window (it must equal the asset's base extent, the length
 * visitor_cart_layout.build produces; the BYTELEVEL encoder requires
 * cart->size == visitor_cart_base_extent). Card geometry bounds
 * (SD_LBA_MIN..SD_LBA_MAX, verified in sd_tail_probe/main.c) are the caller's
 * responsibility; this function does not re-validate the SD geometry.
 *
 * Console build: verifies the cartridge is an SC64 card (cart_init,
 * cart_type == CART_SC), brings the card up (cart_card_init), and reads the
 * asset header through cart_card_rd_dram via visitor_cart_init; returns 1 on
 * success, 0 on failure.
 *
 * Host build: no cartridge exists. Requires an in-memory blob attached first;
 * reads are served from that blob. Returns 1 on success, 0 otherwise.
 *
 * l1_sd_tier_encode / l1_sd_tier_piece fail until boot succeeds.
 */
int l1_sd_tier_boot(uint32_t lba_base, size_t size);

/*
 * Encode ASCII input into visitor token ids.
 *
 * Mirrors visitor_cart_encode: input must be 1..512 bytes of ASCII without
 * NUL; out receives at most out_cap ids. Returns the id count, or 0 on error
 * (mirrors the visitor encoder's zero-on-error contract). The staging asset
 * must be booted.
 */
unsigned l1_sd_tier_encode(const uint8_t *input, size_t n, uint32_t *out,
                           size_t out_cap);

/*
 * Decode one visitor token id into its piece bytes.
 *
 * Mirrors visitor_cart_piece: dst receives at most dst_cap bytes; returns 1
 * on success, 0 on error. length (optional, may be NULL) receives the piece
 * length on success and 0 on error. The staging asset must be booted.
 */
int l1_sd_tier_piece(uint32_t token, uint8_t *dst, size_t dst_cap,
                     size_t *length);

/*
 * Release the staging asset and the boot window. Safe to call at any time;
 * clears every read cache. Returns 1 when something was released, 0 when
 * nothing was attached.
 */
int l1_sd_tier_release(void);

/* Stats for the runtime ledger / measurement tools. All read-only. */
struct l1_sd_tier_stats {
    int attached;        /* 1 once attach succeeded and release not called */
    int booted;          /* 1 once boot succeeded and release not called */
    uint32_t lba_base;   /* boot window base, 0 when not booted */
    uint64_t asset_size; /* bytes of the attached asset */
    uint64_t reads;      /* sector reads served from the asset */
    uint64_t sectors;    /* 512-B sectors fetched from SD */
};
struct l1_sd_tier_stats l1_sd_tier_stats_get(void);

#endif /* L1_SD_TIER_H */