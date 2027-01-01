#include "q8_matvec.h"

#include <math.h>
#include <stdbool.h>
#include <rsp.h>
#include <n64sys.h>
#include <string.h>
#include "q8_scale.h"

enum { LANES = 8, STRIP_GROUPS = 8, BLOCK = 34, CODE_MAX = 2047 };
enum { ACTIVATIONS = 0x800, RESULTS = 0xa00, GROUP_COUNT = 0xc00 };

extern uint8_t rsp_q8_matvec_text_start[], rsp_q8_matvec_text_end[];

static _Alignas(16) uint8_t weight_tile[STRIP_GROUPS][T64_Q8_GROUP_COLUMNS][LANES];
static _Alignas(16) uint16_t dots[STRIP_GROUPS][2][LANES];
static _Alignas(16) uint32_t group_count[4];
static bool loaded;

void t64_q8_prepare(struct t64_q8_input *dst, const float *src, unsigned groups)
{
    for (unsigned g = 0; g < groups; ++g, src += T64_Q8_GROUP_COLUMNS) {
        float peak = 0.0f;
        for (unsigned i = 0; i < T64_Q8_GROUP_COLUMNS; ++i)
            peak = fmaxf(peak, fabsf(src[i]));
        float scale = peak / CODE_MAX;
        dst->scales[g] = scale;
        if (scale == 0.0f) {
            memset(dst->codes[g], 0, sizeof dst->codes[g]);
            continue;
        }
        for (unsigned i = 0; i < T64_Q8_GROUP_COLUMNS; ++i) {
            float units = src[i] / scale;
            int q = (int)(units + (units < 0.0f ? -0.5f : 0.5f));
            if (q < -CODE_MAX)
                q = -CODE_MAX;
            if (q > CODE_MAX)
                q = CODE_MAX;
            dst->codes[g][i] = (int16_t)q;
        }
    }
    data_cache_hit_writeback(dst->codes, groups * sizeof dst->codes[0]);
}

void t64_q8_project(const uint8_t *weights, unsigned rows, unsigned groups,
                    const struct t64_q8_input *input, float *const *out,
                    unsigned positions)
{
    if (!loaded) {
        rsp_init();
        rsp_load_code(rsp_q8_matvec_text_start,
                      rsp_q8_matvec_text_end - rsp_q8_matvec_text_start, 0);
        loaded = true;
    }
    for (unsigned t = 0; t < positions; ++t)
        memset(out[t], 0, rows * sizeof out[t][0]);

    for (unsigned first = 0; first < groups; first += STRIP_GROUPS) {
        unsigned count = groups - first;
        if (count > STRIP_GROUPS)
            count = STRIP_GROUPS;
        group_count[0] = count;
        data_cache_hit_writeback(group_count, sizeof group_count);
        rsp_load_data(group_count, sizeof group_count, GROUP_COUNT);
        for (unsigned base = 0; base < rows; base += LANES) {
            unsigned lanes = rows - base;
            if (lanes > LANES)
                lanes = LANES;
            float scales[STRIP_GROUPS][LANES];
            if (lanes < LANES)
                memset(weight_tile, 0, count * sizeof weight_tile[0]);
            for (unsigned g = 0; g < count; ++g) {
                for (unsigned r = 0; r < lanes; ++r) {
                    const uint8_t *block = weights + ((base + r) * groups + first + g) * BLOCK;
                    scales[g][r] = q8_head_half((uint16_t)(block[0] | block[1] << 8));
                    for (unsigned k = 0; k < T64_Q8_GROUP_COLUMNS; ++k)
                        weight_tile[g][k][r] = block[2 + k];
                }
            }
            size_t bytes = count * sizeof weight_tile[0];
            data_cache_hit_writeback(weight_tile, bytes);
            rsp_load_data(weight_tile, bytes, 0);
            for (unsigned t = 0; t < positions; ++t) {
                rsp_load_data((void *)input[t].codes[first],
                              count * sizeof input[t].codes[0], ACTIVATIONS);
                rsp_run();
                rsp_read_data(dots, count * sizeof dots[0], RESULTS);
                for (unsigned g = 0; g < count; ++g) {
                    for (unsigned r = 0; r < lanes; ++r) {
                        /* HI:MD is the signed accumulator shifted left by 8. */
                        int32_t dot = (int32_t)(int16_t)dots[g][0][r] * 256
                                    + (dots[g][1][r] >> 8);
                        float scale = scales[g][r] * input[t].scales[first + g];
                        out[t][base + r] += (float)dot * scale;
                    }
                }
            }
        }
    }
}
