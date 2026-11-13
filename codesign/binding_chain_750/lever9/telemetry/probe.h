#ifndef LEVER9_BOUNDED_PROBE_H
#define LEVER9_BOUNDED_PROBE_H
/* Staged producer: each partition has exactly one writer. Main must never
 * write the IRQ partition or vice versa. */
#include <stdint.h>

#define L9_MAIN_CAP 682u
#define L9_IRQ_CAP 1216u
#define L9_STAMP 1u
#define L9_NULL 0u

typedef struct {
    uint32_t seq, tick, token, key, pi_status, sp_status, irq_status, reserved;
} l9_record;
typedef char l9_record_must_be_32_bytes[(sizeof(l9_record) == 32) ? 1 : -1];
/* Sequence is the partition index; token and key fit in one word. */
typedef struct {
    uint32_t tick, token_key, pi_status, sp_status, irq_status, reserved;
} l9_compact_record;
typedef char l9_compact_must_be_24_bytes[(sizeof(l9_compact_record) == 24) ? 1 : -1];
typedef struct {
    uint32_t used, lost;
    l9_compact_record records[L9_MAIN_CAP];
} l9_main_partition;
typedef struct {
    uint32_t used, lost;
    l9_compact_record records[L9_IRQ_CAP];
} l9_irq_partition;
typedef struct { l9_main_partition main; l9_irq_partition irq; } l9_probe;

/* token is the zero-based measured token, not the absolute prompt position.
 * key is an integration-defined packed load/phase/event; zero is reserved.
 * Sampling and synchronization are the caller's responsibility. */
static inline int l9_selected(uint32_t token) {
    return (token >= 16 && token <= 19) || (token >= 112 && token <= 115);
}
static inline void l9_write(uint32_t *used, uint32_t *lost, l9_compact_record *rows,
                            uint32_t cap, uint32_t mode, uint32_t token,
                            uint32_t key, uint64_t tick, uint32_t pi,
                            uint32_t sp, uint32_t irq) {
    uint32_t n;
    l9_compact_record *r;
    if (!l9_selected(token)) return;
    n = *used;
    if (n >= cap) { if (*lost != UINT32_MAX) ++*lost; return; }
    r = &rows[n];
    /* Null retains allocation, selection, capacity branch and writes, but
     * callers must arrange equivalent status/tick sampling control flow. */
    r->tick = mode == L9_STAMP ? tick : 0;
    r->token_key = (token << 10) | key;
    r->pi_status = mode == L9_STAMP ? pi : 0;
    r->sp_status = mode == L9_STAMP ? sp : 0;
    r->irq_status = mode == L9_STAMP ? irq : 0;
    r->reserved = mode == L9_STAMP ? (uint32_t)(tick >> 32) : 0;
    *used = n + 1;
}
static inline void l9_expand(const l9_compact_record *r, uint32_t seq, l9_record *out) {
    out->seq = seq; out->tick = r->tick;
    out->token = r->token_key >> 10; out->key = r->token_key & 1023u;
    out->pi_status = r->pi_status; out->sp_status = r->sp_status;
    out->irq_status = r->irq_status; out->reserved = r->reserved;
}
static inline void l9_main_write(l9_probe *p, uint32_t mode, uint32_t token,
                                 uint32_t key, uint64_t tick, uint32_t pi,
                                 uint32_t sp, uint32_t irq) {
    l9_write(&p->main.used, &p->main.lost, p->main.records, L9_MAIN_CAP,
             mode, token, key, tick, pi, sp, irq);
}
static inline void l9_irq_write(l9_probe *p, uint32_t mode, uint32_t token,
                                uint32_t key, uint64_t tick, uint32_t pi,
                                uint32_t sp, uint32_t irq) {
    l9_write(&p->irq.used, &p->irq.lost, p->irq.records, L9_IRQ_CAP,
             mode, token, key, tick, pi, sp, irq);
}
#endif
