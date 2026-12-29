#ifndef T64_V8_BAND_READER_H
#define T64_V8_BAND_READER_H
#include <stddef.h>
#include <stdint.h>
#include "v8_lookup_generated.h"

/* read_at must read exactly size bytes or return nonzero (tb_reader contract).
 * base and band sector are byte and sector offsets respectively; image_bytes
 * bounds the packed image inside the callback's address space. Buffer contains
 * the complete padded backing extent, and payload is valid only on success.
 * A callback reporting success after a short read violates this contract. */
static inline int v8_read_band(int (*read_at)(uint32_t,void *,size_t),
    uint32_t file_base, uint32_t image_bytes, const struct v8_band *band,
    void *buffer, size_t capacity, const void **payload) {
    if (payload) *payload = NULL;
    if (!payload || !read_at || !band || !buffer || ((uintptr_t)buffer & 15u) ||
        (file_base & 511u) || !image_bytes || (image_bytes & 511u) ||
        !band->valid_bytes || !band->padded_bytes || (band->padded_bytes & 511u) ||
        (band->payload_in_sector & 15u) || band->payload_in_sector >= 512 ||
        band->payload_in_sector > band->padded_bytes ||
        band->valid_bytes > band->padded_bytes - band->payload_in_sector ||
        capacity < band->padded_bytes) return -1;
    uint64_t start = (uint64_t)band->sector * 512u;
    if (start + band->padded_bytes > image_bytes ||
        (uint64_t)file_base + image_bytes > (uint64_t)UINT32_MAX + 1u ||
        (uint64_t)file_base + start > UINT32_MAX) return -1;
    if (read_at(file_base + (uint32_t)start, buffer, band->padded_bytes)) return -1;
    *payload = (const uint8_t *)buffer + band->payload_in_sector;
    return 0;
}
#endif
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24 */
