#ifndef T64_SD_ROW_READER_H
#define T64_SD_ROW_READER_H
#include <stddef.h>
#include <stdint.h>

#define T64_ROW_BYTES 272u
#define T64_SECTOR_BYTES 512u
#define T64_MANIFEST_BYTES 36u

typedef struct {
    uint32_t count, first_lba, extent_sectors, card_first, card_last;
} t64_row_manifest;

typedef enum {
    T64_ROW_OK = 0, T64_ROW_ARGUMENT, T64_ROW_MANIFEST, T64_ROW_BOUNDS,
    T64_ROW_SHORT, T64_ROW_INTEGRITY, T64_ROW_BACKEND, T64_ROW_TIMEOUT
} t64_row_status;

/* Synchronous: callback exclusively borrows dst until it returns, including on
 * timeout/error; it must have stopped all writes/DMA before return. On success
 * set *bytes_read to actual bytes delivered. No retry or timeout is imposed by
 * the reader: a backend must itself enforce the caller's timeout_ms. */
typedef t64_row_status (*t64_fetch_sector)(void *context, uint32_t lba,
    uint8_t *dst, size_t capacity, uint32_t timeout_ms, size_t *bytes_read);

uint32_t t64_crc32(const uint8_t *data, size_t len);
t64_row_status t64_row_manifest_decode(t64_row_manifest *out, const uint8_t *wire, size_t len);
t64_row_status t64_row_validate(const uint8_t *sector, size_t len);
/* Caller owns an unaliased 512-byte stage, manifest and out pointer storage.
 * After success *row points into stage and is valid until stage is reused.
 * On failure *row is NULL and stage contents are unspecified. No hidden row
 * buffer. trusted_first/last are inclusive geometry obtained independently of
 * the manifest; caller must also prove allocation and disjoint protected extents.
 * Concurrent operations require independent stage and backend state. */
t64_row_status t64_row_fetch(const t64_row_manifest *manifest, uint32_t token,
    uint8_t *stage, size_t stage_size, t64_fetch_sector fetch, void *context,
    uint32_t timeout_ms, uint32_t trusted_first, uint32_t trusted_last, const uint8_t **row);
#endif
