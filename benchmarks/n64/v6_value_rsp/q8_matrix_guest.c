#include "q8_matrix_guest.h"

#include <libdragon.h>
#include <math.h>
#include <string.h>

#include "matrix.h"
#include "q8_band.h"

enum { MAX_POSITIONS = 32, MAX_BLOCKS = 12, MAX_QUARTETS = 6, MATRIX_CONFIG = 0xfe0 };
extern const uint8_t rsp_q8_matrix_text_start[], rsp_q8_matrix_text_end[];

static _Alignas(16) struct matrix_input activation[MAX_POSITIONS * MAX_QUARTETS];
static _Alignas(16) int32_t result[MAX_POSITIONS * MAX_BLOCKS][T64_Q8_BAND_ROWS];
static bool loaded;
static struct {
    uint64_t prepare, setup, start, wait, convert;
    unsigned launches;
} measure;

int t64_q8_matrix_project(const uint8_t *weights, unsigned rows, unsigned cols,
                          unsigned weight_shift, unsigned alpha_limit, unsigned positions,
                          const float *const *input, float *const *output)
{
    const unsigned blocks = (rows + T64_Q8_BAND_ROWS - 1) / T64_Q8_BAND_ROWS;
    const unsigned quartets = cols / 128;
    if (!blocks || blocks > MAX_BLOCKS || !quartets || quartets > MAX_QUARTETS ||
        cols % 128 || !positions || positions > MAX_POSITIONS || (uintptr_t)weights % 16)
        return -1;

    uint64_t begin = get_ticks();
    float scale[MAX_POSITIONS];
    for (unsigned t = 0; t < positions; ++t) {
        struct t64_q8_band_input q;
        t64_q8_band_prepare(&q, input[t], cols, alpha_limit);
        scale[t] = ldexpf(1.0f, 24 - (int)weight_shift - q.alpha_shift);
        for (unsigned g = 0; g < quartets; ++g) {
            struct matrix_input *dest = &activation[matrix_index(positions, t, quartets, g)];
            memcpy(dest->code, q.quantized.codes + g * 4, sizeof dest->code);
            memcpy(dest->alpha, q.alpha + g * 4, sizeof dest->alpha);
            memset(dest->reserved, 0, sizeof dest->reserved);
        }
    }
    uint64_t setup = get_ticks();
    if (!loaded) {
        rsp_init();
        rsp_load_code((void *)rsp_q8_matrix_text_start,
                      rsp_q8_matrix_text_end - rsp_q8_matrix_text_start, 0);
        loaded = true;
    }
    data_cache_hit_writeback(activation, positions * quartets * sizeof activation[0]);
    data_cache_hit_invalidate(result, positions * blocks * sizeof result[0]);
    _Alignas(16) struct matrix_command command = matrix_command(
        PhysicalAddr(weights), PhysicalAddr(activation), PhysicalAddr(result), rows, cols / 32, positions);
    data_cache_hit_writeback(&command, sizeof command);
    rsp_load_data(&command, sizeof command, MATRIX_CONFIG);
    uint64_t start = get_ticks();
    rsp_run_async();
    uint64_t wait = get_ticks();
    rsp_wait();
    uint64_t convert = get_ticks();

    for (unsigned t = 0; t < positions; ++t) {
        for (unsigned b = 0; b < blocks; ++b) {
            const int32_t *raw = result[matrix_index(positions, t, blocks, b)];
            unsigned base = b * T64_Q8_BAND_ROWS;
            unsigned n = rows - base;
            if (n >= T64_Q8_BAND_ROWS)
                matrix_decode64(output[t] + base, raw, scale[t]);
            else
                for (unsigned r = 0; r < n; ++r)
                    output[t][base + r] = (float)raw[r] * scale[t];
        }
    }
    measure.prepare += setup - begin;
    measure.setup += start - setup;
    measure.start += wait - start;
    measure.wait += convert - wait;
    measure.convert += get_ticks() - convert;
    ++measure.launches;
    return 0;
}

void t64_q8_matrix_report(unsigned token)
{
    debugf("TB_Q8_MATRIX,%u,launches=%u,prepare=%llu,setup=%llu,start=%llu,wait=%llu,convert=%llu\n",
           token, measure.launches, (unsigned long long)measure.prepare,
           (unsigned long long)measure.setup, (unsigned long long)measure.start,
           (unsigned long long)measure.wait, (unsigned long long)measure.convert);
    memset(&measure, 0, sizeof measure);
}

void t64_q8_matrix_forget(void)
{
    loaded = 0;
}
