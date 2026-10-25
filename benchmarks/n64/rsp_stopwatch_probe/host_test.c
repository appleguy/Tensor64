/* Native HOST cross-check against the production Q6 GEMV C oracle.
 * This does not execute the RSP; emulator exact-output checks are separate. */
#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../kernels/t64_kernels.h"
#include "../probe_rom1a/oracle_contract.h"

#define ROWS 32
#define COLS 64
static uint8_t weight[ROWS * COLS / 2];
static uint8_t scales[ROWS / 8 * 2];
static int16_t activations[COLS];

static void pack(uint8_t *data, unsigned row, unsigned col, unsigned n)
{
    const unsigned off = row / 8 * 256 + col / 4 * 16 + row % 8 * 2;
    uint16_t word = ((uint16_t)data[off] << 8) | data[off + 1];
    word = (uint16_t)((word & ~(15u << (4u * (col % 4))))
                      | (n << (4u * (col % 4))));
    data[off] = word >> 8;
    data[off + 1] = word & 255;
}

int main(void)
{
    unsigned verified = 0;
    const uint16_t tested_scales[] = {1, 512, 32767, 65535};
    for (unsigned seed = 0; seed < 19; ++seed) {
        memset(weight, 0, sizeof(weight));
        for (unsigned c = 0; c < COLS; ++c) {
            int value = (int)((c * (173u + seed * 11u) + 41u) % 4093u) - 2046;
            activations[c] = value;
        }
        for (unsigned row = 0; row < ROWS; ++row)
            for (unsigned col = 0; col < COLS; ++col)
                pack(weight, row, col, ((row * 7u + col * 11u
                    + (row ^ col) * 3u + 5u + seed * 7u) >> 1) & 15u);
        t64_mat m = {.rows=ROWS, .cols=COLS, .codes=weight, .scales=scales};
        t64_quant q = {.act=activations, .cols=COLS};
        int32_t got[ROWS];
        for (unsigned case_id = 0; case_id < sizeof(tested_scales)/sizeof(tested_scales[0]); ++case_id) {
            uint16_t scale = tested_scales[case_id];
            for (unsigned i = 0; i < ROWS / 8; ++i) {
                scales[2*i] = scale >> 8;
                scales[2*i+1] = (uint8_t)scale;
            }
            assert(t64_gemv_i4_q6(&m, &q, got));
            for (unsigned row = 0; row < ROWS; ++row) {
                int32_t w[COLS];
                for (unsigned col = 0; col < COLS; ++col)
                    w[col] = t64_mat_get_code(&m, row, col);
                int32_t expected = t64_probe_grouped_contribution(
                    t64_probe_dot_i32_i16(w, activations, COLS), scale);
                assert(got[row] == expected);
                ++verified;
            }
        }
    }
    printf("HOST_Q6_ORACLE PASS checked=%u rows, seeds=19, scales=1/512/32767/65535\n", verified);
    return 0;
}
