#ifndef TB_PK_SOFTMAX_H
#define TB_PK_SOFTMAX_H

#include "attention.h"

/* Optional counters. Count fields are zero unless built with TB_PK_SM_CLOCK
 * on N64. load_count includes both IMEM images as needed. group_count
 * includes cache, table, data, launch, return and any CPU fallback. */
struct tb_pk_sm_stats {
    unsigned groups, cpu_groups;
    uint32_t load_count, group_count;
};

/* Same inputs and leases as tb_pk_attend. Replaces only the softmax
 * reduction. Per three heads, finite |score| < 512 uses signed Q21,
 * max subtraction, interpolated exp2, Q24 sum and reciprocal, then FP32
 * probabilities. Gaps >=37 become zero. Wider finite groups use the
 * supplied reader callback on the intact scores. NaN/Inf fail.
 * No retry after SP faults. On false discard all outputs and retain SP,
 * scratch and KV until tb_pk_drain succeeds. Failure stays sticky.
 * Exclusive, non-reentrant. Optional stats must not alias operands.
 * Build softmax.c instead of attention.c, embed both tasks. Define
 * TB_PK_SM_WITH_ACTIVATION for the combined activation/router/SwiGLU/
 * attention/projection translation unit and link their images too.
 *
 * Additional charge per query layer: one 760 B high IMEM reload (even
 * if the 376 B low task is resident), four launches, four 1040 B table
 * reads, four padded 3-row FP32 sends and up to four equal receives.
 * A fallback has no receive for that group and pays three CPU reductions.
 * Static scratch 1536 B plus the 1040 B read-only table. */
bool tb_pk_attend_sm(struct tb_pk_sp *sp, const struct tb_pk_kv *kv, unsigned live,
                     const float *q, float *out, void (*cpu_softmax)(float *, int),
                     struct tb_pk_sm_stats *stats);

#ifdef TB_PK_SM_AUDIT
/* Fixture-only group entry, aligned FP32 [3][round_up(live,8)]. */
bool tb_pk_sm_test(struct tb_pk_sp *sp, float *rows, unsigned live,
                   void (*cpu_softmax)(float *, int), struct tb_pk_sm_stats *stats);
unsigned tb_pk_sm_model(float *row, unsigned live);
#ifdef TB_PK_HOST_TEST
extern unsigned tb_pk_sm_inject;
#endif
#endif
#endif
