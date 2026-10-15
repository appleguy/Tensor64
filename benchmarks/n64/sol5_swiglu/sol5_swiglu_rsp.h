#ifndef SOL5_SWIGLU_RSP_H
#define SOL5_SWIGLU_RSP_H

#include "sol5_swiglu.h"

/* Call after libdragon startup; registration is idempotent. */
void sol5_swiglu_rsp_init(void);

/*
 * Runs the fixed contract on the RSP. Prepared arrays must come from
 * sol5_swiglu_prepare and remain alive through return. All pointers must be
 * 16-byte aligned; n is 1024, 2048, or 4096. Output exponents lie in
 * [SOL5_SWIGLU_OUTPUT_EXP_MIN, SOL5_SWIGLU_OUTPUT_EXP_MAX].
 */
bool sol5_swiglu_rsp_run(const int16_t *gate_q8_8,
                         const int16_t *gate_q14,
                         const int16_t *up_q14, unsigned n,
                         const Sol5SwigluMeta *meta,
                         int32_t *output_q28, int8_t *output_exp2);

#endif
