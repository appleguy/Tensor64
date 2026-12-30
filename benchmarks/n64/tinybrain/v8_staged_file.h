#ifndef T64_V8_STAGED_FILE_H
#define T64_V8_STAGED_FILE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct v8_staged_extent {
    uint32_t file_sector, lba, sectors;
};

struct v8_staged_file {
    uint32_t file_bytes;
    /* Actual file allocation in logical order, including any split runs.
     * The table and scratch stay exclusively bound until unbind succeeds. */
    const struct v8_staged_extent *extents;
    size_t extent_count;
    void *scratch;
    uint32_t scratch_bytes, max_sectors;
    void *context;
    /* Stage the complete sectors into granted cart SDRAM, then return a
     * coherent landing via payload PWD0. Zero certifies complete success.
     * On error the backend retains custody until independently quiesced. */
    int (*read_sectors)(void *, uint32_t lba, uint32_t sectors, void *scratch);
    /* Optional copy-site trace. Called after each actual CPU copy. */
    void (*copied)(void *, size_t bytes);
};

struct v8_staged_grant {
    void *base;
    size_t bytes;
    /* Successful direct chunks, after the backend certifies coherence. */
    void (*direct_ready)(void *context, void *dst, size_t bytes);
};

/* Single active session, matching the decoder's context-free tb_reader ABI.
 * All entry points are called by one owner. Callback reentry is rejected. */
int v8_staged_bind(const struct v8_staged_file *);
/* Whole-request direct PI requires an explicit exclusive range of KSEG0
 * cache lines on target. No other consumer may access the destination
 * during the callback. Keep the range reserved through its last use and,
 * on error, until backend handback. The grant is copied at bind time. */
int v8_staged_bind_direct(const struct v8_staged_file *,
                          const struct v8_staged_grant *);
/* Bind both files to one scratch, callback and context. Each descriptor
 * supplies its own file length and extent table. Both readers use scratch
 * and a backend error disables both until quiesced unbind. */
int v8_staged_bind_pair(const struct v8_staged_file *native,
                        const struct v8_staged_file *packed);
/* Direct applies only to whole-sector packed requests aligned and contained
 * in the explicit grant. The native reader still uses scratch. Keep the
 * grant exclusive through all consumers' final SP/CPU/DMA use. On backend
 * failure both readers stop until quiesced unbind. */
int v8_staged_bind_pair_direct(const struct v8_staged_file *native,
                               const struct v8_staged_file *packed,
                               const struct v8_staged_grant *);
int v8_staged_read_at(uint32_t offset, void *dst, size_t size);
int v8_staged_read_packed_at(uint32_t offset, void *dst, size_t size);
/* Read a nonempty native slice into an exclusive, 16-byte-aligned grant
 * starting at the first backing sector. The complete rounded backing must
 * fit within both the grant and the file. On success *view points past the
 * leading sector fringe. Keep the grant through the view's last use and,
 * on backend failure, through verified handback. An overlapping packed
 * grant may only be used at a separate lifetime. The result pointer is
 * written only on success and its storage must be outside the landing.
 * No scratch fallback. */
int v8_staged_read_native_view(uint32_t offset, size_t size,
                               const struct v8_staged_grant *grant,
                               const void **view);
/* Only pass true after confirming backend handback. A failed read may have
 * written a prefix to dst. Its contents are valid only on full success. */
int v8_staged_unbind(bool backend_quiesced);

#endif
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · GPT-6.2 Sol · trial-dlq.12.45.24 */
