#ifndef SOL5_QUANT_H
#define SOL5_QUANT_H
#include "sol5_normq.h"

/* Experimental standalone FP32 -> 24-bit aligned significand -> signed13 GEMV input.
 * Finite subnormals map to zero. The maximum includes the FP32 1e-8 floor.
 * RNE is used for both integer conversions. Floor-dominated vectors preserve
 * the legacy binary32 reciprocal/multiply rounding. Supported shapes: 128..4096,
 * multiples of 128. Max input exponent must be within [-100,100].
 * Validation precedes all code/sum writes. Scale uses the existing Q31 ABI. */
bool sol5_quant_ref_fixed(const float *x, unsigned n, int16_t *act,
                         int32_t *sums, sol5_normq_scale *scale);
float sol5_quant_scale_to_float(const sol5_normq_scale *scale);
void sol5_quant_rsp_init(void);
bool sol5_quant_rsp_run(const float *x, unsigned n, int16_t *act,
                       int32_t *sums, sol5_normq_scale *scale);
#endif
