#ifndef SOL5_SOFTMAX_H
#define SOL5_SOFTMAX_H

#include <stdint.h>

#define SOL5_MAX_CONTEXT 128u
#define SOL5_QUERY_HEADS 8u
#define SOL5_SCORE_Q8_MIN (-32768)
#define SOL5_SCORE_Q8_MAX 32767
#define SOL5_VSCALE_EXP_MIN (-32000)
#define SOL5_VSCALE_EXP_MAX 32000
#define SOL5_Q23_ONE 8388608u

#if defined(__GNUC__)
#define SOL5_ALIGN16 __attribute__((aligned(16)))
#else
#define SOL5_ALIGN16
#endif

enum {
    SOL5_TOKEN_VALID = 1u,
};

typedef enum {
    SOL5_STATUS_OK = 0,
    SOL5_STATUS_EMPTY = 1,
    SOL5_STATUS_BAD_LENGTH = 2,
    SOL5_STATUS_BAD_TOKEN = 3,
    SOL5_STATUS_BAD_SCALE_EXP = 4,
    SOL5_STATUS_BAD_ARGUMENT = 5,
} Sol5SoftmaxStatus;

/*
 * Input V scale represents:
 *   value = mant_q15 / 32768 * 2^exp2
 *
 * Zero is represented by mant_q15 == 0. Nonzero mantissas must be in
 * [0x8000, 0xffff]. The CPU converts FP32 scales to this format inside the
 * timed attention path. The RSP converts this unsigned [1,2) form into a
 * signed Q1.15 [0.5,1) form before vector multiplication.
 */
typedef struct {
    int16_t score_q8;       /* signed Q8.8; no saturation is permitted */
    uint16_t vscale_mant_q15;
    int16_t vscale_exp2;
    uint16_t flags;         /* only SOL5_TOKEN_VALID is defined */
} Sol5SoftmaxToken;

typedef struct SOL5_ALIGN16 {
    uint16_t n;             /* number of leading slots to inspect, 0..128 */
    uint16_t reserved0;
    uint32_t reserved1[3];
    Sol5SoftmaxToken token[SOL5_MAX_CONTEXT];
} Sol5SoftmaxInput;

/*
 * Output weights are signed, nonnegative Q0.15 codes in [0, 32767].
 * The scalar is represented exactly as a BF numerator plus a Q23 denominator:
 *
 *   numerator = scale_mant_q15 / 32768 * 2^scale_exp2
 *   sum_exp   = sum_exp_q23 / 2^23
 *   output_scale = numerator / (sum_exp * 32768)
 *
 * Thus weights[i] * output_scale approximates
 * exp(score[i]-max_score) * vscale[i] / sum_exp. The CPU's conversion of this
 * compact ratio to the consumer's chosen fixed/float format remains timed.
 */
typedef struct SOL5_ALIGN16 {
    uint32_t sum_exp_q23;
    uint16_t scale_mant_q15;
    int16_t scale_exp2;
    uint16_t status;
    uint16_t reserved0;
    uint32_t reserved1;
    int16_t weight[SOL5_MAX_CONTEXT];
} Sol5SoftmaxOutput;

/* Deterministic CPU conversion helpers. They return nonzero on range/error. */
int sol5_score_to_q8_8(float score, int16_t *out_q8_8);
int sol5_score_from_dot(int32_t dot, float qscale, float kscale,
                        int16_t *out_q8_8);
int sol5_vscale_from_f32(float value, uint16_t *mant_q15, int16_t *exp2);

/* Exact host implementation of the fixed contract used by the RSP overlay. */
Sol5SoftmaxStatus sol5_softmax_reference(const Sol5SoftmaxInput *input,
                                         Sol5SoftmaxOutput *output);
Sol5SoftmaxStatus sol5_softmax_reference8(
    const Sol5SoftmaxInput input[SOL5_QUERY_HEADS],
    Sol5SoftmaxOutput output[SOL5_QUERY_HEADS]);

#endif
