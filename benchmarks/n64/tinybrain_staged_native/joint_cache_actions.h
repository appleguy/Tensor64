#ifndef TENSOR64_JOINT_CACHE_ACTIONS_H
#define TENSOR64_JOINT_CACHE_ACTIONS_H

#include <stdbool.h>
#include <stdint.h>

enum jc_op { JC_WB = 1, JC_INV, JC_WBINV };
enum jc_phase { JC_BEFORE_READ = 1, JC_BEFORE_WRITE, JC_AFTER_READ, JC_AFTER_WRITE };

struct jc_action {
    uint32_t address, size;
    enum jc_op op;
};

struct jc_boundary {
    uint32_t ticket;
    enum jc_phase phase;
    uint32_t address, size, lease_lo, lease_hi, first, count;
};

struct jc_plan {
    const struct jc_boundary *boundaries;
    uint32_t count;
    const struct jc_action *actions;
    uint32_t action_count;
};

struct jc_cursor {
    uint32_t next;
    bool faulted;
};

struct jc_ops {
    bool (*hit)(void *context, enum jc_op, uint32_t address, uint32_t size);
    void (*barrier)(void *context);
};

/* The caller holds the live line-exclusive lease and validates device status.
 * Initialize the cursor to {0}. Any failure retains custody at the caller. */
static inline bool jc_cache_step(struct jc_cursor *cursor, const struct jc_plan *plan,
                           uint32_t ticket, enum jc_phase phase,
                           uint32_t address, uint32_t size,
                           uint32_t lease_lo, uint32_t lease_hi,
                           const struct jc_ops *ops, void *context)
{
    if (cursor->faulted)
        return false;
    if (!ticket || phase < JC_BEFORE_READ || phase > JC_AFTER_WRITE ||
        lease_lo < 0x80000000u || lease_hi > 0x80800000u ||
        lease_lo >= lease_hi || ((lease_lo | lease_hi) & 15u) ||
        address < lease_lo || address >= lease_hi || !size || size > lease_hi - address ||
        cursor->next >= plan->count || !ops->hit || !ops->barrier)
        goto fault;

    const struct jc_boundary *row = &plan->boundaries[cursor->next];
    if (row->ticket != ticket || row->phase != phase ||
        row->address != address || row->size != size ||
        row->lease_lo != lease_lo || row->lease_hi != lease_hi ||
        row->first > plan->action_count || row->count > plan->action_count - row->first)
        goto fault;

    uint32_t start = address & ~15u;
    uint32_t end = (address + size + 15u) & ~15u;
    uint32_t last = start;
    for (uint32_t i = 0; i < row->count; ++i) {
        const struct jc_action *a = &plan->actions[row->first + i];
        if (a->address < last || a->address >= end || !a->size ||
            ((a->address | a->size) & 15u) || a->size > end - a->address ||
            a->op < JC_WB || a->op > JC_WBINV ||
            (phase == JC_BEFORE_READ && a->op != JC_WB) ||
            (phase == JC_BEFORE_WRITE && a->op == JC_WB) ||
            (phase == JC_AFTER_WRITE && (a->op != JC_INV || a->address != last)) ||
            phase == JC_AFTER_READ)
            goto fault;
        last = a->address + a->size;
    }
    if (phase == JC_AFTER_WRITE && last != end)
        goto fault;

    for (uint32_t i = 0; i < row->count; ++i) {
        const struct jc_action *a = &plan->actions[row->first + i];
        if (!ops->hit(context, a->op, a->address, a->size))
            goto fault;
    }
    ops->barrier(context);
    ++cursor->next;
    return true;

fault:
    cursor->faulted = true;
    return false;
}

static inline bool jc_done(const struct jc_cursor *cursor, const struct jc_plan *plan)
{
    return !cursor->faulted && cursor->next == plan->count;
}

#ifdef TENSOR64_JC_LIBDRAGON
#include <libdragon.h>

static inline bool jc_libdragon_hit(void *context, enum jc_op op,
                                    uint32_t address, uint32_t size)
{
    (void)context;
    void *base = (void *)(uintptr_t)address;
    switch (op) {
    case JC_WB: data_cache_hit_writeback(base, size); return true;
    case JC_INV: data_cache_hit_invalidate(base, size); return true;
    case JC_WBINV: data_cache_hit_writeback_invalidate(base, size); return true;
    }
    return false;
}

static inline void jc_libdragon_barrier(void *context)
{
    (void)context;
    __asm__ volatile("sync" ::: "memory");
}

static const struct jc_ops jc_libdragon_ops = {jc_libdragon_hit, jc_libdragon_barrier};
#endif

#endif
