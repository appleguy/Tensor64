/*
 * l1_sd_engram.h — step 3c: deploy Engram rows served from cartridge SD.
 *
 * The R1 decoder reads eight 64-byte big-endian fp16 Engram rows per token,
 * indexed by a global row id (the bank offset plus a hash within the bank's
 * table; sum of the eight hash_sizes = 8,388,608 rows = 512 MiB). In the
 * DEPLOY build those rows are not resident: this module serves them on demand
 * from cartridge SD so the recurrent core fits the 63% region without the
 * 512 MiB table in RDRAM.
 *
 * Row identity is the decoder's global key. Row i occupies bytes [i*64, i*64+64)
 * of the SD asset, so row i lives at SD LBA base + (i*64)/512 with the row's 64
 * bytes at in-sector offset (i*64) % 512. One row is one 512-byte sector read
 * (rows are scattered across the table, so consecutive keys do not share a
 * sector); this matches the measured sdtier cost of 8 sector reads per token.
 *
 * The console build reads through an aligned RDRAM bounce with cart_card_rd_dram,
 * the data-cache writeback/invalidate and the PI reset-count guard (the
 * l1_sd_tier.c / l1_overlay.c pattern). It never stages into cart SDRAM
 * (sdtier RESULT §2 forbids SD reads targeting cart SDRAM during decode), and it
 * adds no RDRAM FIFO: l1_engram consumes each row immediately and retains no
 * pointer, so there is nothing to stage.
 *
 * The host build (non-MIPS) has no cartridge: attach() takes an in-memory blob
 * instead, which is what the host tests and any offline tooling use.
 *
 * The row->SD-LBA layout above is this module's own asset convention. The
 * existing 512 MiB Engram table is already on SD (sdtier §3.2, "does not move
 * it"), but its on-SD row layout is not recorded in any source this lane read;
 * building the matching deploy asset is a follow-up (see RUNTIME-NOTES §(c)).
 */
#ifndef L1_SD_ENGRAM_H
#define L1_SD_ENGRAM_H

#include <stddef.h>
#include <stdint.h>

/* Bytes in one Engram row: 32 big-endian fp16 values. */
#define L1_SD_ENGRAM_ROW_BYTES 64u

/*
 * Attach an Engram row blob for on-demand reads.
 *
 * blob: bytes of the row asset (row_count * 64); size: its length. The host
 * build takes its own copy (the blob may be freed by the caller afterwards).
 * The console build reads the asset from cartridge SD, so it records only the
 * size and makes no RAM copy. Returns 1 on success, 0 when the arguments are
 * invalid or a previous attachment has not been released. On failure the
 * previous attachment is left untouched.
 */
int l1_sd_engram_attach(const uint8_t *blob, size_t size);

/*
 * Boot the Engram row staging.
 *
 * lba_base: first SD LBA of the row window. row_count: number of 64-byte rows
 * in the window (total rows = sum of the eight hash_sizes). Card geometry bounds
 * (SD_LBA_MIN..SD_LBA_MAX) are the caller's responsibility; this function does
 * not re-validate the SD geometry.
 *
 * Console build: verifies the cartridge is an SC64 card (cart_init,
 * cart_type == CART_SC) and brings the card up (cart_card_init); returns 1 on
 * success, 0 on failure.
 *
 * Host build: no cartridge exists. Requires an in-memory blob attached first;
 * reads are served from that blob. Returns 1 on success, 0 otherwise.
 *
 * l1_sd_engram_row fails until boot succeeds.
 */
int l1_sd_engram_boot(uint32_t lba_base, uint32_t row_count);

/*
 * Whether the row staging is booted (and release has not been called). The
 * deploy decoder hook uses this to decide between serving a real row and
 * falling back to the zero row before the SD backend is up.
 */
int l1_sd_engram_is_booted(void);

/*
 * Fetch one 64-byte Engram row into dst.
 *
 * key: the decoder's global row id. dst: caller-owned buffer of at least
 * L1_SD_ENGRAM_ROW_BYTES (64) bytes; on success it holds the row's big-endian
 * fp16 bytes exactly as the decoder stores them.
 *
 * Returns 1 on success, 0 on error (not booted, key outside the window, or an
 * SD read / PI-guard failure). The row is consumed immediately by the caller;
 * dst may be a scratch buffer reused for the next row.
 */
int l1_sd_engram_row(uint32_t key, uint8_t *dst);

/*
 * Release the staging and the boot window. Safe to call at any time; clears
 * every counter. Returns 1 when something was released, 0 when nothing was
 * attached.
 */
int l1_sd_engram_release(void);

/* Stats for the runtime ledger / measurement tools. All read-only. */
struct l1_sd_engram_stats {
    int attached;         /* 1 once attach succeeded and release not called */
    int booted;           /* 1 once boot succeeded and release not called */
    uint32_t lba_base;    /* boot window base, 0 when not booted */
    uint64_t row_count;   /* rows in the window */
    uint64_t rows;        /* successful l1_sd_engram_row calls */
    uint64_t sectors;     /* 512-B sectors fetched from SD (console only) */
    uint64_t bytes;       /* bytes served into row buffers */
};
struct l1_sd_engram_stats l1_sd_engram_stats_get(void);

#endif /* L1_SD_ENGRAM_H */