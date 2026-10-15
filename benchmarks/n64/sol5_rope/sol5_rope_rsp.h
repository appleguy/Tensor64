#ifndef SOL5_ROPE_RSP_H
#define SOL5_ROPE_RSP_H

#include "sol5_rope.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Call after rspq_init(); registration is idempotent in this module. */
void sol5_rope_rsp_init(void);

/*
 * Run the RSP overlay for 2 or 8 contiguous 64-element heads. x, both
 * 32-entry Q15 tables, and out must be 8-byte aligned; out must not overlap
 * any input. The wrapper validates shape/alignment, performs cache maintenance,
 * queues/waits for one command, then invalidates the output. It returns false
 * on unsupported exponent, table, or Q14 range.
 * No CPU writer may modify cache lines intersecting out until return.
 */
bool sol5_rope_rsp_run(const float *x, const int16_t *cos_q15,
                       const int16_t *sin_q15, unsigned heads, float *out);

#ifdef __cplusplus
}
#endif

#endif
