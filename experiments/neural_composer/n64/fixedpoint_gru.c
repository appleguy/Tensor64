#include "fixedpoint_gru.h"
#include "rsp_i8.h"

#include <string.h>

static int8_t x_tile[NC_RSP_K] __attribute__((aligned(16)));
static int8_t w_tile[NC_RSP_WEIGHTS] __attribute__((aligned(16)));
static int16_t x_packed[NC_RSP_K] __attribute__((aligned(16)));
static int16_t w_packed[NC_RSP_WEIGHTS] __attribute__((aligned(16)));
static uint16_t output_planar[2 * NC_RSP_N] __attribute__((aligned(16)));
uint32_t nc_fixedpoint_rsp_calls;
uint32_t nc_fixedpoint_failed_call;
uint32_t nc_fixedpoint_failure_code;

static bool project_q12(const int8_t *matrix, unsigned rows, unsigned cols,
                        const int8_t *row_exponents, const int8_t *vector,
                        int vector_exponent, int32_t *result)
{
    if (!matrix || !row_exponents || !vector || !result || rows % NC_RSP_N) {
        nc_fixedpoint_failure_code = 2;
        return false;
    }
    for (unsigned row_base = 0; row_base < rows; row_base += NC_RSP_N) {
        int32_t accum[NC_RSP_N] = {0};
        for (unsigned col_base = 0; col_base < cols; col_base += NC_RSP_K) {
            for (unsigned k = 0; k < NC_RSP_K; k++) {
                unsigned col = col_base + k;
                x_tile[k] = col < cols ? vector[col] : 0;
                for (unsigned lane = 0; lane < NC_RSP_N; lane++) {
                    unsigned row = row_base + lane;
                    w_tile[k * NC_RSP_N + lane] = col < cols
                        ? matrix[row * cols + col] : 0;
                }
            }
            nc_rsp_i8_pack(x_tile, w_tile, x_packed, w_packed);
            nc_fixedpoint_rsp_calls++;
            if (!nc_rsp_i8_run(x_packed, w_packed, output_planar)) {
                nc_fixedpoint_failed_call = nc_fixedpoint_rsp_calls;
                nc_fixedpoint_failure_code = 1;
                return false;
            }
            int32_t tile_output[NC_RSP_N];
            nc_rsp_i8_unpack(output_planar, tile_output);
            for (unsigned lane = 0; lane < NC_RSP_N; lane++)
                accum[lane] += tile_output[lane];
        }
        for (unsigned lane = 0; lane < NC_RSP_N; lane++) {
            unsigned row = row_base + lane;
            int shift = (int)row_exponents[row] + vector_exponent + NC_FIXED_Q12;
            result[row] = nc_fixedpoint_sat_i32(
                nc_fixedpoint_round_shift(accum[lane], shift));
        }
    }
    return true;
}

static bool gru_layer_step(const int8_t *weight_ih, const int8_t *exponent_ih,
                           const int32_t *bias_ih, const int8_t *weight_hh,
                           const int8_t *exponent_hh, const int32_t *bias_hh,
                           unsigned input_width, int input_exponent,
                           const int8_t *input, const int8_t *old_hidden,
                           int8_t *new_hidden)
{
    int32_t input_q12[3 * NC_FIXED_HIDDEN];
    int32_t state_q12[3 * NC_FIXED_HIDDEN];
    if (!project_q12(weight_ih, 3 * NC_FIXED_HIDDEN, input_width,
                     exponent_ih, input, input_exponent, input_q12) ||
        !project_q12(weight_hh, 3 * NC_FIXED_HIDDEN, NC_FIXED_HIDDEN,
                     exponent_hh, old_hidden, -7, state_q12))
        return false;

    for (unsigned unit = 0; unit < NC_FIXED_HIDDEN; unit++) {
        unsigned r = unit;
        unsigned z = NC_FIXED_HIDDEN + unit;
        unsigned n = 2 * NC_FIXED_HIDDEN + unit;
        int32_t reset_pre = nc_fixedpoint_sat_i32((int64_t)input_q12[r] + bias_ih[r]
                            + state_q12[r] + bias_hh[r]);
        int32_t update_pre = nc_fixedpoint_sat_i32((int64_t)input_q12[z] + bias_ih[z]
                             + state_q12[z] + bias_hh[z]);
        int32_t reset = nc_fixedpoint_interp_sigmoid_q15(reset_pre);
        int32_t update = nc_fixedpoint_interp_sigmoid_q15(update_pre);
        int64_t state_candidate = (int64_t)state_q12[n] + bias_hh[n];
        int64_t candidate_pre = (int64_t)input_q12[n] + bias_ih[n]
            + nc_fixedpoint_round_shift(state_candidate * reset, -15);
        int32_t candidate_q15 = nc_fixedpoint_interp_tanh_q15(
            nc_fixedpoint_sat_i32(candidate_pre));
        int32_t candidate_q7 = nc_fixedpoint_sat_i32(
            nc_fixedpoint_round_shift(candidate_q15, -8));
        if (candidate_q7 > 127) candidate_q7 = 127;
        int64_t mixed_q22 = (int64_t)update * old_hidden[unit]
            + (int64_t)((1 << 15) - update) * candidate_q7;
        int32_t hidden_q7 = nc_fixedpoint_sat_i32(
            nc_fixedpoint_round_shift(mixed_q22, -15));
        if (hidden_q7 < -128) hidden_q7 = -128;
        if (hidden_q7 > 127) hidden_q7 = 127;
        new_hidden[unit] = (int8_t)hidden_q7;
    }
    return true;
}

static bool head_q12(const int8_t *weights, const int8_t *exponents,
                     const int32_t *bias, unsigned rows,
                     const int8_t *hidden, int32_t *output)
{
    if (rows % NC_RSP_N) {
        /* The change head has four rows; the RSP primitive owns eight lanes. */
        if (rows > NC_RSP_N) return false;
        int8_t padded_weights[NC_RSP_N * NC_FIXED_HIDDEN] = {0};
        int8_t padded_exponents[NC_RSP_N] = {0};
        int32_t padded_output[NC_RSP_N];
        memcpy(padded_weights, weights, rows * NC_FIXED_HIDDEN);
        memcpy(padded_exponents, exponents, rows);
        if (!project_q12(padded_weights, NC_RSP_N, NC_FIXED_HIDDEN,
                         padded_exponents, hidden, -7, padded_output))
            return false;
        for (unsigned row = 0; row < rows; row++)
            output[row] = nc_fixedpoint_sat_i32((int64_t)padded_output[row] + bias[row]);
        return true;
    }
    if (!project_q12(weights, rows, NC_FIXED_HIDDEN, exponents, hidden, -7, output))
        return false;
    for (unsigned row = 0; row < rows; row++)
        output[row] = nc_fixedpoint_sat_i32((int64_t)output[row] + bias[row]);
    return true;
}

bool nc_fixedpoint_gru_step(const uint8_t notes[NC_FIXED_VOICES],
                            const uint8_t runs[NC_FIXED_VOICES],
                            int8_t hidden[2][NC_FIXED_HIDDEN],
                            int32_t change_q12[4], int32_t pitch_q12[4][128])
{
    nc_fixedpoint_failed_call = 0;
    nc_fixedpoint_failure_code = 0;
    if (!notes || !runs || !hidden || !change_q12 || !pitch_q12) {
        nc_fixedpoint_failure_code = 3;
        return false;
    }
    int8_t features[80];
    unsigned cursor = 0;
    for (unsigned voice = 0; voice < NC_FIXED_VOICES; voice++) {
        if (notes[voice] >= 128 || runs[voice] >= 25) {
            nc_fixedpoint_failure_code = 4;
            return false;
        }
        memcpy(features + cursor, nc_pitch_embedding_q[voice][notes[voice]], 16);
        cursor += 16;
        memcpy(features + cursor, nc_run_embedding_q[voice][runs[voice]], 4);
        cursor += 4;
    }
    int8_t new_hidden0[NC_FIXED_HIDDEN];
    int8_t new_hidden1[NC_FIXED_HIDDEN];
    if (!gru_layer_step(&nc_gru_w_ih0[0][0], nc_gru_e_ih0, nc_gru_b_ih0,
                        &nc_gru_w_hh0[0][0], nc_gru_e_hh0, nc_gru_b_hh0,
                        80, nc_embedding_exponent, features, hidden[0], new_hidden0) ||
        !gru_layer_step(&nc_gru_w_ih1[0][0], nc_gru_e_ih1, nc_gru_b_ih1,
                        &nc_gru_w_hh1[0][0], nc_gru_e_hh1, nc_gru_b_hh1,
                        64, -7, new_hidden0, hidden[1], new_hidden1))
        return false;
    if (!head_q12(&nc_change_w[0][0], nc_change_e, nc_change_b, 4,
                  new_hidden1, change_q12))
        return false;
    if (!head_q12(&nc_pitch_w[0][0], nc_pitch_e, nc_pitch_b, 512,
                  new_hidden1, &pitch_q12[0][0]))
        return false;
    memcpy(hidden[0], new_hidden0, sizeof(new_hidden0));
    memcpy(hidden[1], new_hidden1, sizeof(new_hidden1));
    return true;
}
