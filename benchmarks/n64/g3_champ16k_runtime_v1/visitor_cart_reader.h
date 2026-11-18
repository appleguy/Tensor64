#ifndef VISITOR_CART_READER_H
#define VISITOR_CART_READER_H
#include <stddef.h>
#include <stdint.h>

/* Reader RAM only; the on-cart T64TOKC1 hash layout is unchanged. */
#ifndef VISITOR_CART_HASH_PAGE_BYTES
#define VISITOR_CART_HASH_PAGE_BYTES 512
#endif
#if VISITOR_CART_HASH_PAGE_BYTES != 512 && VISITOR_CART_HASH_PAGE_BYTES != 256 && VISITOR_CART_HASH_PAGE_BYTES != 128
#error "visitor hash page must be 128, 256 or 512 bytes"
#endif
#define VISITOR_CART_HASH_PAGE_SLOTS (VISITOR_CART_HASH_PAGE_BYTES / 16u)

/* Fetch exactly n bytes from the file-relative offset. Returns zero on error.
 * The caller owns PI arbitration, alignment, and D-cache coherency. */
typedef int (*visitor_cart_read)(void *opaque, uint32_t offset, void *dst, size_t n);
typedef struct {
    visitor_cart_read read;
    void *opaque;
    uint32_t size, count, merges, slots, byte_off, index_off, pool_off, hash_off;
    uint32_t cached_block, special_off, special_count;
    uint8_t block[VISITOR_CART_HASH_PAGE_BYTES];
} visitor_cart;

int visitor_cart_init(visitor_cart *, visitor_cart_read, void *, uint32_t size);
int visitor_cart_special_id(visitor_cart *, uint32_t index, uint32_t *id);
int visitor_cart_byte_id(visitor_cart *, uint8_t byte, uint32_t *id);
/* Returns 1 when present, 0 when absent, -1 on read or format error. */
int visitor_cart_pair(visitor_cart *, uint32_t a, uint32_t b, uint32_t *out, uint32_t *rank);
/* Returns 1 on success, 0 on invalid ID, too-small buffer, or read error. */
int visitor_cart_piece(visitor_cart *, uint32_t id, uint8_t *dst, size_t cap, size_t *length);
/* ABI-neutral extension after the C1 special-ID list. */
uint32_t visitor_cart_base_extent(const visitor_cart *);
int visitor_cart_lfm3_index(visitor_cart *, uint32_t *rows_off, uint32_t *count);
/* Returns 1 for full byte match, 0 if absent, -1 on transport/format failure. */
int visitor_cart_lfm3_whole(visitor_cart *, uint32_t rows_off, uint32_t count,
                           const uint8_t *src, size_t n, uint32_t *id);
#endif
