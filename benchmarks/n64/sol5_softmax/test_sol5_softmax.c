#include "sol5_softmax.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state = 0x3f25a17du;

static uint32_t random_u32(void)
{
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static float float_from_bits(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static double vscale_to_double(uint16_t mant_q15, int16_t exp2)
{
    if (mant_q15 == 0u) {
        return 0.0;
    }
    return ldexp((double)mant_q15 / 32768.0, exp2);
}

static double output_scale_to_double(const Sol5SoftmaxOutput *output)
{
    if (output->scale_mant_q15 == 0u || output->sum_exp_q23 == 0u) {
        return 0.0;
    }
    double numerator = ldexp((double)output->scale_mant_q15 / 32768.0,
                             output->scale_exp2);
    double denominator = ((double)output->sum_exp_q23 / 8388608.0) * 32768.0;
    return numerator / denominator;
}

static int check_case(const char *name, const Sol5SoftmaxInput *input,
                      const float score_f32[SOL5_MAX_CONTEXT],
                      const double scale_f64[SOL5_MAX_CONTEXT],
                      double *maximum_error)
{
    Sol5SoftmaxOutput output;
    Sol5SoftmaxStatus status = sol5_softmax_reference(input, &output);
    if (status != SOL5_STATUS_OK && status != SOL5_STATUS_EMPTY) {
        fprintf(stderr, "%s: unexpected status %d\n", name, (int)status);
        return 1;
    }

    double expected[SOL5_MAX_CONTEXT] = {0};
    double max_score = -DBL_MAX;
    unsigned valid_count = 0;
    for (unsigned i = 0; i < input->n; ++i) {
        if ((input->token[i].flags & SOL5_TOKEN_VALID) != 0u) {
            if (score_f32[i] > max_score) {
                max_score = score_f32[i];
            }
            ++valid_count;
        }
    }
    if (valid_count != 0u) {
        double denominator = 0.0;
        for (unsigned i = 0; i < input->n; ++i) {
            if ((input->token[i].flags & SOL5_TOKEN_VALID) != 0u) {
                denominator += exp((double)score_f32[i] - max_score);
            }
        }
        for (unsigned i = 0; i < input->n; ++i) {
            if ((input->token[i].flags & SOL5_TOKEN_VALID) != 0u) {
                expected[i] = exp((double)score_f32[i] - max_score) *
                              scale_f64[i] / denominator;
            }
        }
    }

    double scale = output_scale_to_double(&output);
    double target_l1 = 0.0;
    double error_l1 = 0.0;
    for (unsigned i = 0; i < SOL5_MAX_CONTEXT; ++i) {
        double actual = (double)output.weight[i] * scale;
        target_l1 += fabs(expected[i]);
        error_l1 += fabs(actual - expected[i]);
        if (i >= input->n && output.weight[i] != 0) {
            fprintf(stderr, "%s: padded weight[%u] is not zero\n", name, i);
            return 1;
        }
        if (i < input->n &&
            (input->token[i].flags & SOL5_TOKEN_VALID) == 0u &&
            output.weight[i] != 0) {
            fprintf(stderr, "%s: masked weight[%u] is not zero\n", name, i);
            return 1;
        }
        if (output.weight[i] < 0 || output.weight[i] > 32767) {
            fprintf(stderr, "%s: weight[%u] outside [0,32767]\n", name, i);
            return 1;
        }
    }

    double relative_l1 = target_l1 == 0.0 ? error_l1 : error_l1 / target_l1;
    if (relative_l1 > *maximum_error) {
        *maximum_error = relative_l1;
    }
    if (relative_l1 > 0.006) {
        fprintf(stderr, "%s: relative coefficient L1 error %.9g > 0.006\n",
                name, relative_l1);
        return 1;
    }
    return 0;
}

static int make_token(Sol5SoftmaxInput *input, float score, float vscale,
                      unsigned index)
{
    Sol5SoftmaxToken *token = &input->token[index];
    if (sol5_score_to_q8_8(score, &token->score_q8) != 0 ||
        sol5_vscale_from_f32(vscale, &token->vscale_mant_q15,
                             &token->vscale_exp2) != 0) {
        return 1;
    }
    token->flags = SOL5_TOKEN_VALID;
    return 0;
}

static int test_converters(void)
{
    int16_t score;
    if (sol5_score_to_q8_8(0.5f / 256.0f, &score) != 0 || score != 0 ||
        sol5_score_to_q8_8(1.5f / 256.0f, &score) != 0 || score != 2 ||
        sol5_score_to_q8_8(-0.5f / 256.0f, &score) != 0 || score != 0 ||
        sol5_score_to_q8_8(-1.5f / 256.0f, &score) != 0 || score != -2 ||
        sol5_score_to_q8_8(-128.0f, &score) != 0 || score != INT16_MIN ||
        sol5_score_to_q8_8(32767.0f / 256.0f, &score) != 0 ||
        score != INT16_MAX) {
        fprintf(stderr, "score Q8.8 nearest-even conversion mismatch\n");
        return 1;
    }
    if (sol5_score_to_q8_8(nextafterf(-128.0f, -INFINITY), &score) == 0 ||
        sol5_score_to_q8_8(nextafterf(32767.0f / 256.0f, INFINITY), &score) == 0 ||
        sol5_score_to_q8_8(NAN, &score) == 0 ||
        sol5_score_to_q8_8(INFINITY, &score) == 0) {
        fprintf(stderr, "score Q8.8 range rejection mismatch\n");
        return 1;
    }

    if (sol5_score_from_dot(256, 1.0f, 1.0f, &score) != 0 || score != 8192 ||
        sol5_score_from_dot(INT32_MAX, 1.0f, 1.0f, &score) == 0) {
        fprintf(stderr, "dot scaling/range rejection mismatch\n");
        return 1;
    }

    uint16_t mantissa;
    int16_t exponent;
    if (sol5_vscale_from_f32(0.0f, &mantissa, &exponent) != 0 ||
        mantissa != 0u || exponent != 0 ||
        sol5_vscale_from_f32(1.0f, &mantissa, &exponent) != 0 ||
        mantissa != 0x8000u || exponent != 0 ||
        sol5_vscale_from_f32(float_from_bits(1u), &mantissa, &exponent) != 0 ||
        mantissa != 0x8000u || exponent != -149 ||
        sol5_vscale_from_f32(FLT_MAX, &mantissa, &exponent) != 0 ||
        mantissa < 0x8000u || exponent < 127 ||
        sol5_vscale_from_f32(-1.0f, &mantissa, &exponent) == 0 ||
        sol5_vscale_from_f32(INFINITY, &mantissa, &exponent) == 0) {
        fprintf(stderr, "VScale BF16 conversion mismatch\n");
        return 1;
    }
    return 0;
}

static int test_empty_and_errors(void)
{
    Sol5SoftmaxInput input;
    Sol5SoftmaxOutput output;
    memset(&input, 0, sizeof(input));
    input.n = SOL5_MAX_CONTEXT;
    if (sol5_softmax_reference(&input, &output) != SOL5_STATUS_EMPTY ||
        output.sum_exp_q23 != 0u || output.scale_mant_q15 != 0u) {
        fprintf(stderr, "all-padded input did not produce zero output\n");
        return 1;
    }
    for (unsigned i = 0; i < SOL5_MAX_CONTEXT; ++i) {
        if (output.weight[i] != 0) {
            fprintf(stderr, "all-padded output weight[%u] was nonzero\n", i);
            return 1;
        }
    }

    input.n = SOL5_MAX_CONTEXT + 1u;
    if (sol5_softmax_reference(&input, &output) != SOL5_STATUS_BAD_LENGTH) {
        fprintf(stderr, "n>128 was not rejected\n");
        return 1;
    }

    memset(&input, 0, sizeof(input));
    input.n = 1u;
    input.token[0].flags = SOL5_TOKEN_VALID;
    input.token[0].vscale_mant_q15 = 0x7fffu;
    if (sol5_softmax_reference(&input, &output) != SOL5_STATUS_BAD_TOKEN) {
        fprintf(stderr, "unnormalized VScale mantissa was not rejected\n");
        return 1;
    }
    input.token[0].vscale_mant_q15 = 0x8000u;
    input.token[0].vscale_exp2 = INT16_MAX;
    if (sol5_softmax_reference(&input, &output) != SOL5_STATUS_BAD_SCALE_EXP) {
        fprintf(stderr, "out-of-domain VScale exponent was not rejected\n");
        return 1;
    }

    input.token[0].vscale_exp2 = 0;
    input.token[0].flags = 2u;
    if (sol5_softmax_reference(&input, &output) != SOL5_STATUS_BAD_TOKEN) {
        fprintf(stderr, "unsupported token flag was not rejected\n");
        return 1;
    }
    return 0;
}

static int test_fixed_contract_extrema(void)
{
    Sol5SoftmaxInput input;
    Sol5SoftmaxOutput output;
    memset(&input, 0, sizeof(input));
    input.n = SOL5_MAX_CONTEXT;
    for (unsigned i = 0; i < input.n; ++i) {
        input.token[i].flags = SOL5_TOKEN_VALID;
        input.token[i].score_q8 = (i & 1u) ? INT16_MIN : INT16_MAX;
        input.token[i].vscale_mant_q15 = (i & 2u) ? 0xffffu : 0x8000u;
        input.token[i].vscale_exp2 = (i & 4u) ? -32000 : 32000;
    }
    if (sol5_softmax_reference(&input, &output) != SOL5_STATUS_OK ||
        output.sum_exp_q23 < SOL5_Q23_ONE ||
        output.sum_exp_q23 > (128u * SOL5_Q23_ONE)) {
        fprintf(stderr, "finite integer extrema overflowed or failed\n");
        return 1;
    }

    memset(&input, 0, sizeof(input));
    input.n = SOL5_MAX_CONTEXT;
    for (unsigned i = 0; i < input.n; ++i) {
        input.token[i] = (Sol5SoftmaxToken){
            .score_q8 = -1234,
            .vscale_mant_q15 = 0x8000u,
            .vscale_exp2 = 0,
            .flags = SOL5_TOKEN_VALID,
        };
    }
    if (sol5_softmax_reference(&input, &output) != SOL5_STATUS_OK ||
        output.sum_exp_q23 != 128u * SOL5_Q23_ONE ||
        output.scale_mant_q15 != 0x8000u || output.scale_exp2 != 0) {
        fprintf(stderr, "128-way equal-score denominator did not fit Q9.23\n");
        return 1;
    }
    for (unsigned i = 0; i < input.n; ++i) {
        if (output.weight[i] != 32767) {
            fprintf(stderr, "equal-score weight[%u] was not maximal\n", i);
            return 1;
        }
    }

    /* The low-score, high-scale item must survive the exp LUT tail. */
    memset(&input, 0, sizeof(input));
    input.n = 2u;
    input.token[0] = (Sol5SoftmaxToken){
        .score_q8 = INT16_MAX, .vscale_mant_q15 = 0x8000u,
        .vscale_exp2 = -1000, .flags = SOL5_TOKEN_VALID,
    };
    input.token[1] = (Sol5SoftmaxToken){
        .score_q8 = INT16_MIN, .vscale_mant_q15 = 0xffffu,
        .vscale_exp2 = 1000, .flags = SOL5_TOKEN_VALID,
    };
    if (sol5_softmax_reference(&input, &output) != SOL5_STATUS_OK ||
        output.weight[1] != 32767 || output.weight[0] != 0) {
        fprintf(stderr, "BF exp tail did not retain the scale-dominant token\n");
        return 1;
    }
    return 0;
}

static int test_random_float_cases(double *maximum_error, unsigned *case_count)
{
    for (unsigned trial = 0; trial < 256; ++trial) {
        Sol5SoftmaxInput input;
        float score[SOL5_MAX_CONTEXT] = {0};
        double scale[SOL5_MAX_CONTEXT] = {0};
        memset(&input, 0, sizeof(input));
        input.n = (uint16_t)(1u + random_u32() % SOL5_MAX_CONTEXT);
        for (unsigned i = 0; i < input.n; ++i) {
            score[i] = ((int32_t)(random_u32() % 40001u) - 20000) / 1000.0f;
            int scale_exp = (int)(random_u32() % 277u) - 149;
            float mantissa = 0.5f + (float)(random_u32() & 0xffffu) / 131072.0f;
            float vscale = ldexpf(mantissa, scale_exp);
            if (!isfinite(vscale) || vscale == 0.0f) {
                vscale = 1.0f;
            }
            if (make_token(&input, score[i], vscale, i) != 0) {
                fprintf(stderr, "random converter rejected a finite in-range case\n");
                return 1;
            }
            scale[i] = vscale;
            input.token[i].flags = (random_u32() % 5u) == 0u ? 0u : SOL5_TOKEN_VALID;
        }
        if (check_case("random", &input, score, scale, maximum_error) != 0) {
            return 1;
        }
        ++*case_count;
    }
    return 0;
}

static int test_float_extrema(double *maximum_error, unsigned *case_count)
{
    Sol5SoftmaxInput input;
    float scores[SOL5_MAX_CONTEXT] = {0};
    double scales[SOL5_MAX_CONTEXT] = {0};
    memset(&input, 0, sizeof(input));
    input.n = 4u;
    scores[0] = -128.0f;
    scores[1] = 32767.0f / 256.0f;
    scores[2] = -12.0f;
    scores[3] = 0.00390625f;
    if (make_token(&input, scores[0], float_from_bits(1u), 0u) != 0 ||
        make_token(&input, scores[1], FLT_MAX, 1u) != 0 ||
        make_token(&input, scores[2], 1.0f, 2u) != 0 ||
        make_token(&input, scores[3], 0.5f, 3u) != 0) {
        fprintf(stderr, "float-extrema input conversion failed\n");
        return 1;
    }
    for (unsigned i = 0; i < input.n; ++i) {
        scales[i] = vscale_to_double(input.token[i].vscale_mant_q15,
                                     input.token[i].vscale_exp2);
    }
    if (check_case("float-extrema", &input, scores, scales,
                   maximum_error) != 0) {
        return 1;
    }
    ++*case_count;

    memset(&input, 0, sizeof(input));
    memset(scores, 0, sizeof(scores));
    memset(scales, 0, sizeof(scales));
    input.n = 2u;
    input.token[0] = (Sol5SoftmaxToken){
        .score_q8 = INT16_MAX, .vscale_mant_q15 = 0x8000u,
        .vscale_exp2 = -1000, .flags = SOL5_TOKEN_VALID,
    };
    input.token[1] = (Sol5SoftmaxToken){
        .score_q8 = INT16_MIN, .vscale_mant_q15 = 0xffffu,
        .vscale_exp2 = 1000, .flags = SOL5_TOKEN_VALID,
    };
    for (unsigned i = 0; i < input.n; ++i) {
        scores[i] = (float)input.token[i].score_q8 / 256.0f;
        scales[i] = vscale_to_double(input.token[i].vscale_mant_q15,
                                     input.token[i].vscale_exp2);
    }
    if (check_case("bf-extreme-ratio", &input, scores, scales,
                   maximum_error) != 0) {
        return 1;
    }
    ++*case_count;
    return 0;
}

static int test_eight_head_batch(void)
{
    Sol5SoftmaxInput input[SOL5_QUERY_HEADS];
    Sol5SoftmaxOutput batch[SOL5_QUERY_HEADS];
    Sol5SoftmaxOutput serial[SOL5_QUERY_HEADS];
    memset(input, 0, sizeof(input));
    for (unsigned head = 0; head < SOL5_QUERY_HEADS; ++head) {
        input[head].n = SOL5_MAX_CONTEXT;
        for (unsigned i = 0; i < input[head].n; ++i) {
            float score = (float)((int)(random_u32() % 2049u) - 1024) / 256.0f;
            float scale = ldexpf(0.5f + (float)(random_u32() & 0xffffu) / 131072.0f,
                                 (int)(random_u32() % 33u) - 16);
            if (make_token(&input[head], score, scale, i) != 0) {
                return 1;
            }
        }
    }
    if (sol5_softmax_reference8(input, batch) != SOL5_STATUS_OK) {
        fprintf(stderr, "reference8 returned unexpected aggregate status\n");
        return 1;
    }
    for (unsigned head = 0; head < SOL5_QUERY_HEADS; ++head) {
        (void)sol5_softmax_reference(&input[head], &serial[head]);
        if (memcmp(&batch[head], &serial[head], sizeof(serial[head])) != 0) {
            fprintf(stderr, "batch head %u differs from serial reference\n", head);
            return 1;
        }
    }
    return 0;
}

/* Exercise every Q8.8 fraction around several integer boundaries. The old
 * single-shift exp normalization failed low-mantissa, fraction > log(2) cases. */
static int test_fraction_normalization(double *maximum_error,unsigned *case_count)
{
    for (unsigned base=0;base<8;base++) for(unsigned frac=0;frac<256;frac++) {
        Sol5SoftmaxInput in;memset(&in,0,sizeof(in));in.n=3;
        float scores[128]={0};double scales[128]={0};
        scores[1]=-(float)(base*256+frac)/256.0f;
        scores[2]=-(float)((base+1)*256+frac)/256.0f;
        const float vs[3]={0.00355691f,0.0157579f,0.0216201f};
        for(unsigned i=0;i<3;i++){
            if(make_token(&in,scores[i],vs[i],i))return 1;scales[i]=vs[i];
        }
        if(check_case("fraction-normalization",&in,scores,scales,maximum_error))return 1;
        ++*case_count;
    }
    return 0;
}

int main(void)
{
    double maximum_error = 0.0;
    unsigned case_count = 0u;
    if (test_converters() != 0 || test_empty_and_errors() != 0 ||
        test_fixed_contract_extrema() != 0 ||
        test_random_float_cases(&maximum_error, &case_count) != 0 ||
        test_float_extrema(&maximum_error, &case_count) != 0 ||
        test_fraction_normalization(&maximum_error, &case_count) != 0 ||
        test_eight_head_batch() != 0) {
        return 1;
    }
    printf("SOL5 softmax host reference: %u FP32 comparison cases; "
           "max coefficient L1 relative error %.9g (bound 0.006); "
           "fixed extrema and 8-head batch passed\n",
           case_count, maximum_error);
    return 0;
}
