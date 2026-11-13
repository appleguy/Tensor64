#ifndef T64_SC64_TRANSPORT_H
#define T64_SC64_TRANSPORT_H
#include "../c_reader/row_reader.h"
#define T64_SC_STATUS 0x1fff0000u
#define T64_SC_DATA0  0x1fff0004u
#define T64_SC_DATA1  0x1fff0008u
#define T64_SC_BRAM   0x1ffe0000u
#define T64_SC_BUSY   0x80000000u
#define T64_SC_ERROR  0x40000000u
#define T64_SC_SECTOR 'I'
#define T64_SC_READ   's'

/* This is an abstract host model, NOT an MMIO backend or proof of a deadline.
 * All callbacks must be bounded/nonblocking, and only observe model events. */
typedef enum { M_IDLE, M_SET_WAIT, M_READ_WAIT, M_PI_WAIT, M_RETAINED } model_state;
typedef enum { E_SET, E_READ, E_CACHE_PRE, E_PI, E_CACHE_POST, E_ABORT } model_event;
typedef enum { P_BUSY, P_OK, P_ERROR, P_QUIESCENT } model_poll;
typedef struct {
    void (*event)(void *, model_event, uint32_t, uint32_t);
    model_poll (*poll)(void *, model_state);
    void *ctx;
} model_ops;
typedef struct { model_state state; unsigned owned; } model_transport;
typedef struct {
    uint32_t allocated_first, allocated_last, protected_first, protected_last;
    uint32_t cart_first, cart_last;
    unsigned ownership_exclusive, card_block_addressed;
} model_admission;
/* Inclusive extents: both supplied by allocator, not inferred from geometry. */
int model_begin(model_transport *, const model_admission *, uint32_t lba,
                uintptr_t stage, size_t stage_bytes, unsigned budget, const model_ops *);
/* Explicit recovery only on a new independent proof that ALL writers are idle. */
int model_recover(model_transport *, int all_writers_quiescent);
/* Production callback is intentionally permanently closed. */
t64_row_status sc64_fetch_refused(void *, uint32_t, uint8_t *, size_t, uint32_t, size_t *);
#endif
