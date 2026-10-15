#ifndef SOL5_NORMQ_RSP_H
#define SOL5_NORMQ_RSP_H

#include "sol5_normq.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Call after rspq_init(); registration is idempotent within this module. */
void sol5_normq_rsp_init(void);

/*
 * Runs the RSP overlay. x, gamma, act, sums, and scale must be 8-byte aligned;
 * `n` must be 128, 256, or 512. The sums storage must hold n/64 int32 values.
 * The caller gives the synchronous command exclusive ownership of every
 * cache line intersecting the outputs until this function returns.
 * Returns false for invalid shape/range or a rejected binary32/gamma input.
 */
bool sol5_normq_rsp_run(const float *x, const float *gamma, unsigned n,
                        int16_t *act, int32_t *sums,
                        sol5_normq_scale *scale);

#ifdef __cplusplus
}
#endif

#endif
