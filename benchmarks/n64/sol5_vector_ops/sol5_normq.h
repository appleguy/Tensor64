#ifndef SOL5_NORMQ_H
#define SOL5_NORMQ_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    SOL5_NORMQ_GROUP = 64,
    SOL5_NORMQ_MIN = 128,
    SOL5_NORMQ_MAX = 512,
    SOL5_NORMQ_QMAX = 8191
};

enum {
    SOL5_NORMQ_STATUS_OK = 0,
    SOL5_NORMQ_STATUS_EMPTY = 1,
    SOL5_NORMQ_STATUS_INVALID = 2
};

/* Represents mantissa_q31 / 2^31 * 2^exponent2. */
typedef struct {
    uint32_t mantissa_q31;
    int16_t exponent2;
    uint16_t status;
} sol5_normq_scale;

/*
 * Fixed contract:
 *   - n is 128, 256, or 512 (64-element group count is even for SP DMA).
 *   - x and gamma are finite IEEE binary32 vectors.
 *   - max floor(log2(abs(x))) is in [-12, 14]; subnormal x values round to 0.
 *   - abs(gamma) <= 1.99993896484375 (signed Q14 representable range).
 *   - x is block-scaled to signed Q14 by RNE and clamped to +/-16383; gamma
 *     is rounded to signed Q14. VU VMULF computes
 *     floor((x_q14 * gamma_q14 + 8192) / 2^14), including its tie direction.
 *     The result is dynamically quantized to [-8191,8191] using the vector
 *     max-absolute t. Sums are per 64 codes.
 *   - RMS uses the same x_q14 block scale and epsilon 1e-6. It sums
 *     VU_round(x_q14^2 / 2^15) per element, shifts that sum by
 *     15-log2(n) to retain the Q28 mean-square fraction, then adds
 *     round-even(1e-6 * 2^(28 - 2*E)), E = max_x_exponent + 1.
 *     RMS cancels from activation codes and is used only for `scale`.
 *
 * The reference is portable C and uses integer operations for the fixed
 * contract. No caller-visible output is modified on invalid input.
 */
bool sol5_normq_ref_fixed(const float *x, const float *gamma, unsigned n,
                          int16_t *act, int32_t *sums,
                          sol5_normq_scale *scale);

/* Convert one fixed scalar metadata pair to the FP32 scale used by E2E. */
float sol5_normq_scale_to_float(const sol5_normq_scale *scale);

/* Baseline FP32 RMSNorm+dynamic-quant oracle used only by host error checks. */
bool sol5_normq_ref_float(const float *x, const float *gamma, unsigned n,
                          int16_t *act, int32_t *sums, float *scale,
                          float *normalized);

#ifdef __cplusplus
}
#endif

#endif
