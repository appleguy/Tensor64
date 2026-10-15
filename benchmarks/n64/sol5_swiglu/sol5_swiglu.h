#ifndef SOL5_SWIGLU_H
#define SOL5_SWIGLU_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    SOL5_SWIGLU_MIN = 1024,
    SOL5_SWIGLU_MAX = 4096,
    SOL5_SWIGLU_CHUNK = 64,
    SOL5_SWIGLU_STATUS_OK = 0,
    SOL5_SWIGLU_STATUS_BAD_ARGUMENT = 1,
    SOL5_SWIGLU_STATUS_NONFINITE = 2,
    SOL5_SWIGLU_STATUS_RANGE = 3,
    SOL5_SWIGLU_STATUS_UNSUPPORTED = 4,
    SOL5_SWIGLU_OUTPUT_EXP_MIN = -73,
    SOL5_SWIGLU_OUTPUT_EXP_MAX = -7
};

typedef struct {
    int16_t gate_exp2;
    int16_t up_exp2;
} Sol5SwigluMeta;

/* y = mantissa_q28 * 2^exponent2; full-width product, floored once after sigmoid. */
typedef struct {
    int32_t mantissa_q28;
    int8_t exponent2;
    uint8_t reserved;
} Sol5SwigluValue;

/* Caller supplies three `n`-element buffers. Gate is limited to [-16,16]. */
int sol5_swiglu_prepare(const float *gate, const float *up, unsigned n,
                        int16_t *gate_q8_8, int16_t *gate_q14,
                        int16_t *up_q14, Sol5SwigluMeta *meta);

/* Exact portable C oracle for the fixed RSP contract. */
int sol5_swiglu_ref_fixed(const int16_t *gate_q8_8,
                          const int16_t *gate_q14,
                          const int16_t *up_q14, unsigned n,
                          const Sol5SwigluMeta *meta,
                          Sol5SwigluValue *output);

#ifdef __cplusplus
}
#endif

#endif
