/* Bounded CP0 edge capture. Main and PI IRQ each own a buffer: an IRQ may
 * preempt a main append, so sharing a producer index is not safe. Allocate the
 * storage before the measured window and drain it only after both producers
 * have stopped. Ticks wrap modulo 2^32; a capture must be shorter than 2^31
 * CP0 ticks for the merge ordering to be unambiguous. */
#ifndef G3_EDGE_RING_H
#define G3_EDGE_RING_H
#include <stdbool.h>
#include <stdint.h>

typedef struct { uint32_t count; uint16_t id; uint8_t event, detail; } g3_edge;
typedef struct { g3_edge *data; uint32_t capacity, used, lost; } g3_edge_writer;
typedef struct { g3_edge_writer main, irq; } g3_edge_ring;

static inline void g3_edge_init(g3_edge_ring *r, g3_edge *main, uint32_t nm,
                                g3_edge *irq, uint32_t ni) {
    r->main = (g3_edge_writer){main, nm, 0, 0};
    r->irq = (g3_edge_writer){irq, ni, 0, 0};
}
/* Only the owning producer may call this for a given writer. Overflow never
 * overwrites earlier evidence; the saturating lost counter is mandatory. */
static inline void g3_edge_append(g3_edge_writer *w, uint32_t count,
                                  uint8_t event, uint16_t id, uint8_t detail) {
    if (w->used == w->capacity) {
        if (w->lost != UINT32_MAX) ++w->lost;
        return;
    }
    w->data[w->used++] = (g3_edge){count, id, event, detail};
}
/* Stable for equal ticks: the source order in that case is not known. */
static inline bool g3_edge_next(const g3_edge_ring *r, uint32_t *m, uint32_t *i,
                                g3_edge *out, bool *from_irq) {
    if (*m == r->main.used && *i == r->irq.used) return false;
    bool irq = *m == r->main.used || (*i < r->irq.used &&
        (int32_t)(r->irq.data[*i].count - r->main.data[*m].count) < 0);
    *out = irq ? r->irq.data[(*i)++] : r->main.data[(*m)++];
    *from_irq = irq;
    return true;
}
#endif
