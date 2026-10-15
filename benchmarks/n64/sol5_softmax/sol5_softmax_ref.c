#include "sol5_softmax.h"
#include "sol5_softmax_lut.h"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

_Static_assert(sizeof(Sol5SoftmaxToken) == 8, "SOL5 token ABI must be 8 bytes");
_Static_assert(sizeof(Sol5SoftmaxInput) == 1040,
               "SOL5 input ABI must be 1040 bytes");
_Static_assert(sizeof(Sol5SoftmaxOutput) == 272,
               "SOL5 output ABI must be 272 bytes");

typedef struct {
    int16_t mant_q15; /* signed Q1.15 in [0.5, 1) */
    int16_t exp2;
} Sol5BfInternal;

static int16_t q15_multiply_round(int16_t a, int16_t b)
{
    /* Matches RSP VMULF: (a*b + 0x4000) >> 15 for positive operands. */
    int32_t product = (int32_t)a * (int32_t)b;
    return (int16_t)((product + 16384) >> 15);
}

static Sol5BfInternal exp_delta_q8(int32_t delta_q8)
{
    /* delta is in [-65535, 0]. Split exp(delta) into integer and fraction. */
    uint32_t magnitude = (uint32_t)(-(int64_t)delta_q8);
    uint32_t integer = magnitude >> 8;
    uint32_t fraction = magnitude & 0xffu;
    Sol5BfInternal result = {
        .mant_q15 = sol5_exp_integer[integer].mant_q15,
        .exp2 = sol5_exp_integer[integer].exp2,
    };

    if (fraction != 0u) {
        result.mant_q15 = q15_multiply_round(
            result.mant_q15, (int16_t)sol5_exp_fraction[fraction]);
        while (result.mant_q15 < 16384) {
            result.mant_q15 = (int16_t)(result.mant_q15 << 1);
            --result.exp2;
        }
    }
    return result;
}

static Sol5BfInternal multiply_bf(Sol5BfInternal a, Sol5BfInternal b)
{
    Sol5BfInternal result;
    result.mant_q15 = q15_multiply_round(a.mant_q15, b.mant_q15);
    result.exp2 = (int16_t)(a.exp2 + b.exp2);
    if (result.mant_q15 < 16384) {
        result.mant_q15 = (int16_t)(result.mant_q15 << 1);
        --result.exp2;
    }
    return result;
}

static Sol5BfInternal vscale_internal(const Sol5SoftmaxToken *token)
{
    Sol5BfInternal result = {
        .mant_q15 = (int16_t)(token->vscale_mant_q15 >> 1),
        .exp2 = (int16_t)(token->vscale_exp2 + 1),
    };
    return result;
}

static uint32_t exp_to_q23(Sol5BfInternal value)
{
    int32_t shift = (int32_t)value.exp2 + 8;
    if (shift >= 0) {
        return (uint32_t)value.mant_q15 << (uint32_t)shift;
    }

    uint32_t right_shift = (uint32_t)(-shift);
    if (right_shift >= 16u) {
        return 0u;
    }
    uint32_t rounding = 1u << (right_shift - 1u);
    return ((uint32_t)value.mant_q15 + rounding) >> right_shift;
}

static int bf_greater(Sol5BfInternal a, Sol5BfInternal b)
{
    return a.exp2 > b.exp2 ||
           (a.exp2 == b.exp2 && a.mant_q15 > b.mant_q15);
}

static uint32_t ratio_q15_round(uint16_t numerator, uint16_t denominator)
{
    /* 16-bit restoring division; quotient is round((numerator/denominator)*2^15). */
    uint32_t remainder = numerator;
    uint32_t quotient = 0u;
    if (remainder >= denominator) {
        remainder -= denominator;
        quotient = 1u;
    }
    for (unsigned bit = 0; bit < 15; ++bit) {
        remainder <<= 1;
        quotient <<= 1;
        if (remainder >= denominator) {
            remainder -= denominator;
            quotient |= 1u;
        }
    }
    if (remainder * 2u >= denominator) {
        ++quotient;
    }
    return quotient;
}

static int16_t quantize_weight(Sol5BfInternal value, Sol5BfInternal maximum)
{
    int32_t exponent_delta = (int32_t)value.exp2 - maximum.exp2;
    if (exponent_delta > 0) {
        return 0;
    }
    if (exponent_delta < -16) {
        /* Strictly below half of the smallest Q0.15 code. */
        return 0;
    }

    uint32_t code = ratio_q15_round((uint16_t)value.mant_q15,
                                    (uint16_t)maximum.mant_q15);
    if (exponent_delta < 0) {
        uint32_t shift = (uint32_t)(-exponent_delta);
        code = (code + (1u << (shift - 1u))) >> shift;
    }
    if (code > 32767u) {
        code = 32767u;
    }
    return (int16_t)code;
}

static Sol5SoftmaxStatus validate_input(const Sol5SoftmaxInput *input,
                                        unsigned *valid_count)
{
    if (input->n > SOL5_MAX_CONTEXT) {
        return SOL5_STATUS_BAD_LENGTH;
    }

    *valid_count = 0u;
    for (unsigned i = 0; i < input->n; ++i) {
        const Sol5SoftmaxToken *token = &input->token[i];
        if ((token->flags & ~SOL5_TOKEN_VALID) != 0u) {
            return SOL5_STATUS_BAD_TOKEN;
        }
        if ((token->flags & SOL5_TOKEN_VALID) == 0u) {
            continue;
        }
        ++*valid_count;
        if (token->vscale_mant_q15 != 0u &&
            token->vscale_mant_q15 < 0x8000u) {
            return SOL5_STATUS_BAD_TOKEN;
        }
        if (token->vscale_mant_q15 != 0u &&
            (token->vscale_exp2 < SOL5_VSCALE_EXP_MIN ||
             token->vscale_exp2 > SOL5_VSCALE_EXP_MAX)) {
            return SOL5_STATUS_BAD_SCALE_EXP;
        }
    }
    return *valid_count == 0u ? SOL5_STATUS_EMPTY : SOL5_STATUS_OK;
}

Sol5SoftmaxStatus sol5_softmax_reference(const Sol5SoftmaxInput *input,
                                         Sol5SoftmaxOutput *output)
{
    if (output == NULL) {
        return SOL5_STATUS_BAD_ARGUMENT;
    }
    memset(output, 0, sizeof(*output));
    if (input == NULL) {
        output->status = SOL5_STATUS_BAD_ARGUMENT;
        return SOL5_STATUS_BAD_ARGUMENT;
    }

    unsigned valid_count;
    Sol5SoftmaxStatus status = validate_input(input, &valid_count);
    if (status == SOL5_STATUS_BAD_LENGTH ||
        status == SOL5_STATUS_BAD_TOKEN ||
        status == SOL5_STATUS_BAD_SCALE_EXP) {
        output->status = (uint16_t)status;
        return status;
    }
    if (valid_count == 0u) {
        output->status = SOL5_STATUS_EMPTY;
        return SOL5_STATUS_EMPTY;
    }

    int16_t maximum_score = INT16_MIN;
    for (unsigned i = 0; i < input->n; ++i) {
        const Sol5SoftmaxToken *token = &input->token[i];
        if ((token->flags & SOL5_TOKEN_VALID) != 0u &&
            token->score_q8 > maximum_score) {
            maximum_score = token->score_q8;
        }
    }

    Sol5BfInternal maximum_weight = {0, 0};
    int have_weight = 0;
    uint32_t sum_exp_q23 = 0u;
    for (unsigned i = 0; i < input->n; ++i) {
        const Sol5SoftmaxToken *token = &input->token[i];
        if ((token->flags & SOL5_TOKEN_VALID) == 0u) {
            continue;
        }

        Sol5BfInternal exponential = exp_delta_q8(
            (int32_t)token->score_q8 - (int32_t)maximum_score);
        sum_exp_q23 += exp_to_q23(exponential);
        if (token->vscale_mant_q15 == 0u) {
            continue;
        }

        Sol5BfInternal scaled = multiply_bf(exponential, vscale_internal(token));
        if (!have_weight || bf_greater(scaled, maximum_weight)) {
            maximum_weight = scaled;
            have_weight = 1;
        }
    }
    output->sum_exp_q23 = sum_exp_q23;

    if (have_weight) {
        for (unsigned i = 0; i < input->n; ++i) {
            const Sol5SoftmaxToken *token = &input->token[i];
            if ((token->flags & SOL5_TOKEN_VALID) == 0u ||
                token->vscale_mant_q15 == 0u) {
                continue;
            }
            Sol5BfInternal exponential = exp_delta_q8(
                (int32_t)token->score_q8 - (int32_t)maximum_score);
            Sol5BfInternal scaled = multiply_bf(exponential, vscale_internal(token));
            output->weight[i] = quantize_weight(scaled, maximum_weight);
        }

        /* Convert internal [0.5,1) mantissa to public unsigned [1,2) BF. */
        output->scale_mant_q15 =
            (uint16_t)((uint16_t)maximum_weight.mant_q15 << 1);
        output->scale_exp2 = (int16_t)(maximum_weight.exp2 - 1);
    }

    output->status = SOL5_STATUS_OK;
    return SOL5_STATUS_OK;
}

Sol5SoftmaxStatus sol5_softmax_reference8(
    const Sol5SoftmaxInput input[SOL5_QUERY_HEADS],
    Sol5SoftmaxOutput output[SOL5_QUERY_HEADS])
{
    if (input == NULL || output == NULL) {
        return SOL5_STATUS_BAD_ARGUMENT;
    }
    Sol5SoftmaxStatus aggregate = SOL5_STATUS_OK;
    for (unsigned head = 0; head < SOL5_QUERY_HEADS; ++head) {
        Sol5SoftmaxStatus status = sol5_softmax_reference(&input[head],
                                                          &output[head]);
        if (status != SOL5_STATUS_OK && aggregate == SOL5_STATUS_OK) {
            aggregate = status;
        }
    }
    return aggregate;
}
