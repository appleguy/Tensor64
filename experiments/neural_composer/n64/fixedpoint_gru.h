#ifndef T64_NEURAL_COMPOSER_FIXEDPOINT_GRU_H
#define T64_NEURAL_COMPOSER_FIXEDPOINT_GRU_H

#include <stdbool.h>
#include <stdint.h>

enum { NC_FIXED_HIDDEN = 64, NC_FIXED_VOICES = 4, NC_FIXED_Q12 = 12,
       NC_FIXED_LUT_LEN = 1025 };

extern const char nc_model_checkpoint_sha256[65];
extern const char nc_model_export_sha256[65];
extern const int8_t nc_embedding_exponent;
extern const int8_t nc_pitch_embedding_q[4][128][16];
extern const int8_t nc_run_embedding_q[4][25][4];
extern const int8_t nc_gru_w_ih0[192][80];
extern const int8_t nc_gru_e_ih0[192];
extern const int8_t nc_gru_w_hh0[192][64];
extern const int8_t nc_gru_e_hh0[192];
extern const int32_t nc_gru_b_ih0[192];
extern const int32_t nc_gru_b_hh0[192];
extern const int8_t nc_gru_w_ih1[192][64];
extern const int8_t nc_gru_e_ih1[192];
extern const int8_t nc_gru_w_hh1[192][64];
extern const int8_t nc_gru_e_hh1[192];
extern const int32_t nc_gru_b_ih1[192];
extern const int32_t nc_gru_b_hh1[192];
extern const int8_t nc_change_w[4][64];
extern const int8_t nc_change_e[4];
extern const int32_t nc_change_b[4];
extern const int8_t nc_pitch_w[512][64];
extern const int8_t nc_pitch_e[512];
extern const int32_t nc_pitch_b[512];
extern const uint16_t nc_sigmoid_lut_q15[NC_FIXED_LUT_LEN];
extern const int16_t nc_tanh_lut_q15[NC_FIXED_LUT_LEN];
extern uint32_t nc_fixedpoint_rsp_calls;
extern uint32_t nc_fixedpoint_failed_call;
extern uint32_t nc_fixedpoint_failure_code;

/* Uses the verified signed-INT8 8x64 RSP GEMV for all dense projections. */
bool nc_fixedpoint_gru_step(const uint8_t notes[4], const uint8_t runs[4],
                            int8_t hidden[2][64], int32_t change_q12[4],
                            int32_t pitch_q12[4][128]);

int64_t nc_fixedpoint_round_shift(int64_t value, int shift);
int32_t nc_fixedpoint_sat_i32(int64_t value);
int32_t nc_fixedpoint_interp_sigmoid_q15(int32_t value_q12);
int32_t nc_fixedpoint_interp_tanh_q15(int32_t value_q12);

#endif
