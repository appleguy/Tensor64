#ifndef T64_V8_GROUPED_GATE_H
#define T64_V8_GROUPED_GATE_H

#include "v8_executor.h"
#include "v8_staged_file.h"

enum {
    V8G_LIST_SPANS = 8, V8G_BAND_SECTORS = 56,
    V8G_BAND_BACKING = 28672, V8G_BAND_VALID = 28416
};

struct v8g_ops {
    bool (*lookup)(void *, unsigned, enum v8a_role, unsigned, unsigned, struct v8a_band *);
    int (*begin)(void *, void *, const uint32_t lba[V8G_LIST_SPANS], bool overlap);
    int (*read)(void *, uint32_t lba, void *landing);
    /* Zero certifies quiescent hardware even after an earlier error. */
    int (*finish)(void *);
};

struct v8g_ticket {
    uint32_t op, request, packet, lease, offset, lba;
};

/* Zero initialize. A single owner keeps the landing exclusively granted
 * through all consumers and successful hardware handback. */
struct v8g_session {
    const struct v8g_ops *ops;
    void *context, *landing;
    struct v8g_ticket ticket[V8X_BANDS];
    uint32_t list[V8G_LIST_SPANS];
    unsigned next;
    bool active, held, fault;
};

/* Validate all manifest bands and file mappings before touching the backend.
 * The sealed serial executor supplies the live layer/expert and issue order. */
int v8g_begin(struct v8g_session *, const struct v8g_ops *, void *context,
    const struct v8_staged_extent *, size_t extent_count, uint32_t image_bytes,
    unsigned layer, const struct v8x_batch *, void *landing, size_t capacity, bool overlap);

int v8g_read(struct v8g_session *, const struct v8x_op *, const void **payload);
/* Call after every consumer of this ticket has joined final SP/CPU use. */
int v8g_release(struct v8g_session *, const struct v8x_op *);
/* Always finish an active session, including after failed begin/read.
 * False sp_idle never calls the backend. On confirmed handback active
 * clears. An incomplete or faulted session still returns an error. */
int v8g_finish(struct v8g_session *, bool sp_idle);

#endif
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24 */
