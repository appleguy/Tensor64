#include "sol5_normq.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static int near_rel(float actual, float expected, float tolerance) {
    const float denominator = fmaxf(fabsf(expected), 1.0e-20f);
    return fabsf(actual - expected) <= tolerance * denominator;
}

static int test_uniform_contract(void) {
    float x[128], gamma[128];
    int16_t act[128];
    int32_t sums[2];
    sol5_normq_scale scale;
    for (unsigned i = 0; i < 128; ++i) x[i] = gamma[i] = 1.0f;

    CHECK(sol5_normq_ref_fixed(x, gamma, 128, act, sums, &scale));
    CHECK(scale.status == SOL5_NORMQ_STATUS_OK);
    CHECK(scale.exponent2 == -13);
    CHECK(scale.mantissa_q31 == 0x80040020u);
    CHECK(sums[0] == 64 * 8191 && sums[1] == 64 * 8191);
    for (unsigned i = 0; i < 128; ++i) CHECK(act[i] == 8191);
    CHECK(near_rel(sol5_normq_scale_to_float(&scale), 1.0f / 8191.0f,
                   2.0e-7f));
    return 0;
}

static int test_signed_and_empty_contract(void) {
    float x[128], gamma[128];
    int16_t act[128];
    int32_t sums[2];
    sol5_normq_scale scale;
    for (unsigned i = 0; i < 128; ++i) {
        x[i] = (i & 1u) ? -1.0f : 1.0f;
        gamma[i] = 1.0f;
    }
    CHECK(sol5_normq_ref_fixed(x, gamma, 128, act, sums, &scale));
    CHECK(sums[0] == 0 && sums[1] == 0);
    for (unsigned i = 0; i < 128; ++i)
        CHECK(act[i] == ((i & 1u) ? -8191 : 8191));

    memset(x, 0, sizeof(x));
    CHECK(sol5_normq_ref_fixed(x, gamma, 128, act, sums, &scale));
    CHECK(scale.status == SOL5_NORMQ_STATUS_EMPTY);
    CHECK(scale.exponent2 == -40 && scale.mantissa_q31 == 0xabd1d5a0u);
    CHECK(near_rel(sol5_normq_scale_to_float(&scale), 1.0e-8f / 8191.0f,
                   2.0e-7f));
    for (unsigned i = 0; i < 128; ++i) CHECK(act[i] == 0);
    CHECK(sums[0] == 0 && sums[1] == 0);
    return 0;
}

static int test_rejection_is_transactional(void) {
    float x[128], gamma[128];
    int16_t act[128];
    int32_t sums[2];
    sol5_normq_scale scale = {0x12345678u, 7, 9};
    for (unsigned i = 0; i < 128; ++i) {
        x[i] = 1.0f;
        gamma[i] = 1.0f;
        act[i] = 123;
    }
    sums[0] = 456;
    sums[1] = 789;
    gamma[41] = 2.0f;
    CHECK(!sol5_normq_ref_fixed(x, gamma, 128, act, sums, &scale));
    CHECK(act[0] == 123 && act[127] == 123);
    CHECK(sums[0] == 456 && sums[1] == 789);
    CHECK(scale.mantissa_q31 == 0x12345678u && scale.exponent2 == 7 &&
          scale.status == 9);
    return 0;
}

static int test_exponent_and_gamma_rejection(void) {
    float x[128], gamma[128];
    int16_t act[128];
    int32_t sums[2];
    sol5_normq_scale scale = {0x12345678u, 7, 9};
    for (unsigned i = 0; i < 128; ++i) {
        x[i] = 1.0f;
        gamma[i] = 1.0f;
        act[i] = -321;
    }
    sums[0] = 111;
    sums[1] = 222;

    for (unsigned i = 0; i < 128; ++i) x[i] = 0x1p-13f;
    CHECK(!sol5_normq_ref_fixed(x, gamma, 128, act, sums, &scale));
    CHECK(act[0] == -321 && act[127] == -321);
    CHECK(sums[0] == 111 && sums[1] == 222);
    CHECK(scale.mantissa_q31 == 0x12345678u && scale.exponent2 == 7 &&
          scale.status == 9);

    for (unsigned i = 0; i < 128; ++i) x[i] = 1.0f;
    x[3] = 0x1p15f;
    CHECK(!sol5_normq_ref_fixed(x, gamma, 128, act, sums, &scale));
    CHECK(act[0] == -321 && act[127] == -321);
    CHECK(sums[0] == 111 && sums[1] == 222);

    x[3] = 1.0f;
    gamma[17] = 2.0f;
    CHECK(!sol5_normq_ref_fixed(x, gamma, 128, act, sums, &scale));
    CHECK(act[0] == -321 && act[127] == -321);
    CHECK(sums[0] == 111 && sums[1] == 222);

    gamma[17] = -1.99993896484375f;
    CHECK(sol5_normq_ref_fixed(x, gamma, 128, act, sums, &scale));
    return 0;
}

enum stress_pattern {
    STRESS_MIN_EXP_EPSILON,
    STRESS_UPPER_EXPONENT,
    STRESS_SIGNED_SPARSE,
    STRESS_PAIRWISE_CANCELLATION,
    STRESS_MIXED_EXPONENTS,
    STRESS_PATTERN_COUNT
};

static const char *stress_pattern_name(enum stress_pattern pattern) {
    static const char *const names[] = {
        "min-exp-epsilon", "upper-exponent", "signed-sparse",
        "pairwise-cancellation", "mixed-exponents"
    };
    return names[pattern];
}

static void make_stress_case(enum stress_pattern pattern, unsigned n,
                             float *x, float *gamma) {
    for (unsigned i = 0; i < n; ++i) {
        const unsigned g = (i * 37u + 11u) % 133u;
        gamma[i] = 0.35f + (float)g * 0.01f;
        switch (pattern) {
        case STRESS_MIN_EXP_EPSILON: {
            const unsigned v = i % 8u;
            const float magnitude = 0x1p-12f *
                                    (1.0f + (float)(v % 4u) * 0.125f);
            x[i] = (v == 0u) ? 0.0f : ((i & 1u) ? -magnitude : magnitude);
            break;
        }
        case STRESS_UPPER_EXPONENT: {
            const float magnitude = 16384.0f + (float)((i * 29u) % 16384u);
            x[i] = (i & 1u) ? -magnitude : magnitude;
            break;
        }
        case STRESS_SIGNED_SPARSE:
            if ((i & 7u) == 0u) {
                const float magnitude = (float)((i % 5u) + 1u) * 0.125f;
                x[i] = ((i / 8u) & 1u) ? -magnitude : magnitude;
            } else {
                x[i] = 0.0f;
            }
            break;
        case STRESS_PAIRWISE_CANCELLATION: {
            const unsigned pair = (i % 64u) / 2u;
            const float magnitude = 0.5f + (float)((pair * 3u) % 16u) *
                                             (1.0f / 16.0f);
            x[i] = (i & 1u) ? -magnitude : magnitude;
            break;
        }
        case STRESS_MIXED_EXPONENTS: {
            const int exponent = (int)((i * 7u) % 27u) - 12;
            const float magnitude = ldexpf(1.0f + (float)(i % 7u) * 0.0625f,
                                           exponent);
            if (i % 11u == 0u) x[i] = 0.0f;
            else x[i] = (i & 1u) ? -magnitude : magnitude;
            break;
        }
        default:
            x[i] = 0.0f;
            break;
        }
    }
}

static int test_stress_float_error_bounds(void) {
    float x[SOL5_NORMQ_MAX], gamma[SOL5_NORMQ_MAX];
    float normalized[SOL5_NORMQ_MAX], float_scale;
    int16_t fixed_codes[SOL5_NORMQ_MAX], float_codes[SOL5_NORMQ_MAX];
    int32_t fixed_sums[SOL5_NORMQ_MAX / SOL5_NORMQ_GROUP];
    int32_t float_sums[SOL5_NORMQ_MAX / SOL5_NORMQ_GROUP];
    sol5_normq_scale fixed_scale;
    float max_global_rel_l1 = 0.0f;
    float max_local_rel_l1 = 0.0f;
    float max_scale_rel_error = 0.0f;
    float max_output_error_steps = 0.0f;
    unsigned max_global_n = 0u, max_scale_n = 0u, max_output_n = 0u;
    unsigned max_local_n = 0u, max_local_group = 0u;
    const char *max_global_pattern = "";
    const char *max_scale_pattern = "";
    const char *max_output_pattern = "";
    const char *max_local_pattern = "";
    unsigned max_code_error = 0u;
    unsigned max_code_n = 0u;
    const char *max_code_pattern = "";
    const unsigned sizes[] = {128u, 256u, 512u};

    for (unsigned si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        const unsigned n = sizes[si];
        for (unsigned pi = 0; pi < STRESS_PATTERN_COUNT; ++pi) {
            const enum stress_pattern pattern = (enum stress_pattern)pi;
            make_stress_case(pattern, n, x, gamma);
            CHECK(sol5_normq_ref_fixed(x, gamma, n, fixed_codes, fixed_sums,
                                       &fixed_scale));
            CHECK(sol5_normq_ref_float(x, gamma, n, float_codes, float_sums,
                                       &float_scale, normalized));
            CHECK(fixed_scale.status == SOL5_NORMQ_STATUS_OK);

            const float fixed_scale_float =
                sol5_normq_scale_to_float(&fixed_scale);
            const float scale_rel_error =
                fabsf(fixed_scale_float - float_scale) / float_scale;
            if (scale_rel_error > max_scale_rel_error) {
                max_scale_rel_error = scale_rel_error;
                max_scale_pattern = stress_pattern_name(pattern);
                max_scale_n = n;
            }

            float total_error_l1 = 0.0f;
            float total_reference_l1 = 0.0f;
            float case_max_output_steps = 0.0f;
            unsigned case_max_code_error = 0u;
            for (unsigned i = 0; i < n; ++i) {
                const unsigned magnitude = (unsigned)abs(
                    (int)fixed_codes[i] - (int)float_codes[i]);
                const float restored = (float)fixed_codes[i] *
                                       fixed_scale_float;
                const float error = fabsf(restored - normalized[i]);
                const float steps = error / float_scale;
                total_error_l1 += error;
                total_reference_l1 += fabsf(normalized[i]);
                if (magnitude > case_max_code_error)
                    case_max_code_error = magnitude;
                if (steps > case_max_output_steps)
                    case_max_output_steps = steps;
            }
            const float global_rel_l1 = total_error_l1 / total_reference_l1;
            if (global_rel_l1 > max_global_rel_l1) {
                max_global_rel_l1 = global_rel_l1;
                max_global_pattern = stress_pattern_name(pattern);
                max_global_n = n;
            }
            if (case_max_output_steps > max_output_error_steps) {
                max_output_error_steps = case_max_output_steps;
                max_output_pattern = stress_pattern_name(pattern);
                max_output_n = n;
            }
            if (case_max_code_error > max_code_error) {
                max_code_error = case_max_code_error;
                max_code_n = n;
                max_code_pattern = stress_pattern_name(pattern);
            }

            for (unsigned group = 0; group < n / SOL5_NORMQ_GROUP; ++group) {
                float group_error_l1 = 0.0f;
                float group_reference_l1 = 0.0f;
                const unsigned begin = group * SOL5_NORMQ_GROUP;
                const unsigned end = begin + SOL5_NORMQ_GROUP;
                for (unsigned i = begin; i < end; ++i) {
                    const float restored = (float)fixed_codes[i] *
                                           fixed_scale_float;
                    group_error_l1 += fabsf(restored - normalized[i]);
                    group_reference_l1 += fabsf(normalized[i]);
                }
                if (group_reference_l1 > 0.0f) {
                    const float local_rel_l1 = group_error_l1 /
                                               group_reference_l1;
                    if (local_rel_l1 > max_local_rel_l1) {
                        max_local_rel_l1 = local_rel_l1;
                        max_local_pattern = stress_pattern_name(pattern);
                        max_local_n = n;
                        max_local_group = group;
                    }
                }
            }
        }
    }

    printf("stress-f32: cases=15, max_global_rel_L1=%.6g (%s,n=%u), "
           "max_local64_rel_L1=%.6g (%s,n=%u,g=%u), "
           "max_scale_rel=%.6g (%s,n=%u), "
           "max_code_delta=%u (%s,n=%u), max_output_error=%.5g steps (%s,n=%u)\n",
           max_global_rel_l1, max_global_pattern, max_global_n,
           max_local_rel_l1, max_local_pattern, max_local_n,
           max_local_group, max_scale_rel_error, max_scale_pattern, max_scale_n,
           max_code_error, max_code_pattern, max_code_n,
           max_output_error_steps, max_output_pattern, max_output_n);

    /* Keep the original numerical limits while widening the input coverage. */
    CHECK(max_global_rel_l1 <= 5.0e-3f);
    CHECK(max_local_rel_l1 <= 5.0e-3f);
    CHECK(max_scale_rel_error <= 1.0e-3f);
    CHECK(max_code_error <= 2u);
    CHECK(max_output_error_steps <= 4.0f);
    return 0;
}

static int test_float_error_bounds(void) {
    float x[512], gamma[512], normalized[512], float_scale;
    int16_t fixed_codes[512], float_codes[512];
    int32_t fixed_sums[8], float_sums[8];
    sol5_normq_scale fixed_scale;
    unsigned max_code_error = 0;
    unsigned code_mismatches = 0;
    int32_t max_sum_error = 0;
    float max_restored_error = 0.0f;
    float max_restored_error_steps = 0.0f;
    float fixed_scale_rel_error;
    for (unsigned i = 0; i < 512; ++i) {
        const int32_t centered = (int32_t)((i * 37u + 19u) % 101u) - 50;
        const unsigned g = (i * 13u + 3u) % 17u;
        x[i] = (float)centered * (1.0f / 37.0f);
        gamma[i] = 0.75f + (float)g * (1.0f / 32.0f);
    }

    CHECK(sol5_normq_ref_fixed(x, gamma, 512, fixed_codes, fixed_sums,
                              &fixed_scale));
    CHECK(sol5_normq_ref_float(x, gamma, 512, float_codes, float_sums,
                              &float_scale, normalized));
    CHECK(fixed_scale.status == SOL5_NORMQ_STATUS_OK);
    fixed_scale_rel_error = fabsf(sol5_normq_scale_to_float(&fixed_scale) -
                                  float_scale) / float_scale;
    CHECK(fixed_scale_rel_error <= 1.0e-3f);

    for (unsigned i = 0; i < 512; ++i) {
        const int error = (int)fixed_codes[i] - (int)float_codes[i];
        const unsigned magnitude = (unsigned)(error < 0 ? -error : error);
        const float restored = (float)fixed_codes[i] *
                               sol5_normq_scale_to_float(&fixed_scale);
        const float restored_error = fabsf(restored - normalized[i]);
        const float error_steps = restored_error / float_scale;
        if (magnitude > max_code_error) max_code_error = magnitude;
        if (magnitude != 0u) ++code_mismatches;
        if (restored_error > max_restored_error)
            max_restored_error = restored_error;
        if (error_steps > max_restored_error_steps)
            max_restored_error_steps = error_steps;
    }
    for (unsigned g = 0; g < 8; ++g) {
        const int32_t error = fixed_sums[g] - float_sums[g];
        const int32_t magnitude = error < 0 ? -error : error;
        if (magnitude > max_sum_error) max_sum_error = magnitude;
    }
    printf("float-reference: scale_rel=%.6g, max_code_delta=%u, "
           "mismatches=%u/512, max_group_sum_delta=%ld, "
           "max_output_error=%.8g (%.5g quant steps)\n",
           fixed_scale_rel_error, max_code_error, code_mismatches,
           (long)max_sum_error,
           max_restored_error, max_restored_error_steps);
    CHECK(max_code_error <= 2u);
    CHECK(max_sum_error <= 64);
    CHECK(max_restored_error_steps <= 4.0f);
    return 0;
}

int main(void) {
    CHECK(test_uniform_contract() == 0);
    CHECK(test_signed_and_empty_contract() == 0);
    CHECK(test_rejection_is_transactional() == 0);
    CHECK(test_exponent_and_gamma_rejection() == 0);
    CHECK(test_float_error_bounds() == 0);
    CHECK(test_stress_float_error_bounds() == 0);
    puts("SOL5 normq fixed-contract host checks PASS");
    return 0;
}
