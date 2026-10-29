#ifndef STUDENT_V1_ORACLE_H
#define STUDENT_V1_ORACLE_H

#include "t64_kernels.h"

/* Independent scalar reference. This file may share data structures with the
 * kernels, but never calls a t64_* arithmetic function. */
bool oracle_quantize_act(const float *x, unsigned cols, int16_t *act,
                         int32_t *sums, float *scale);
bool oracle_gemv_q6(const t64_mat *mat, const int16_t *act,
                    int32_t *scores);
bool oracle_q6_epilogue(int32_t q6, float activation_scale, float *out);
bool oracle_router_logits(const float *input, const float *weights,
                          unsigned experts, unsigned width, float *logits);
bool oracle_router_softmax(const float *logits, unsigned experts,
                           float *probabilities, uint32_t *best,
                           float *raw_gate);

#endif
