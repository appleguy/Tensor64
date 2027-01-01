#include "q8_band.h"

#include <libdragon.h>
#include <math.h>
#include <string.h>

enum {
    ALPHA = 0xf90, CONFIG = 0xfc0, CONSTANTS = 0xfe0,
    RESULT_BYTES = T64_Q8_BAND_ROWS * 4 + 16
};

#define Q8_CODE(width) \
    extern const uint8_t rsp_q8_band##width##_text_start[], rsp_q8_band##width##_text_end[]
Q8_CODE(256);
Q8_CODE(384);
Q8_CODE(512);
Q8_CODE(640);
Q8_CODE(768);
#undef Q8_CODE

#define Q8_CODE(width) {rsp_q8_band##width##_text_start, rsp_q8_band##width##_text_end}
static const struct {
    const uint8_t *start, *end;
} kernels[] = { Q8_CODE(256), Q8_CODE(384), Q8_CODE(512), Q8_CODE(640), Q8_CODE(768) };
#undef Q8_CODE

static const _Alignas(16) int16_t constants[8] = {
    0xff, 0x100, -6144, -5120, -4096, -3072, -2048, 0
};
static _Alignas(16) int32_t result[RESULT_BYTES / 4];
static unsigned resident_width;
static struct {
    uint64_t publish, setup, start, wait, convert;
    unsigned launches;
} timers;

void t64_q8_band_prepare(struct t64_q8_band_input *input, const float *src, unsigned cols,
                         unsigned alpha_limit)
{
    const unsigned groups = cols / T64_Q8_GROUP_COLUMNS;
    t64_q8_prepare(&input->quantized, src, groups);
#ifdef TB_MODEL_RSP_Q8_AUDIT
    input->original = src;
#endif
    float peak = 0.0f;
    for (unsigned g = 0; g < groups; ++g)
        peak = fmaxf(peak, input->quantized.scales[g]);
    int exp = 0;
    frexpf(peak, &exp);
    /* The kernel interprets the upper half of alpha * weight scale as
     * signed. Keep the full product below 2^31 for every uint16_t weight scale. */
    if (alpha_limit > INT16_MAX) alpha_limit = INT16_MAX;
    input->alpha_shift = peak ? 15 - exp : 0;
    float units = ldexpf(peak, input->alpha_shift);
    while ((unsigned)(units + 0.5f) > alpha_limit) {
        --input->alpha_shift;
        units *= 0.5f;
    }
    for (unsigned g = 0; g < groups; ++g)
        input->alpha[g] = (uint16_t)(ldexpf(input->quantized.scales[g], input->alpha_shift) + 0.5f);
    memset(input->alpha + groups, 0, (T64_Q8_MAX_GROUPS - groups) * sizeof input->alpha[0]);
}

#ifdef TB_MODEL_RSP_Q8_AUDIT
static struct {
    uint64_t peak, worst;
    double square_error, square_reference;
    unsigned rows, product_overflow, overflow, mismatch;
} audit;

static void audit_bound(int64_t sum)
{
    const uint64_t mag = sum < 0 ? -sum : sum;
    if (mag > audit.peak) audit.peak = mag;
    if (sum < INT32_MIN || sum > INT32_MAX) ++audit.overflow;
}

static void audit_result(const uint8_t *weights, unsigned rows, unsigned cols,
                         unsigned weight_shift, const struct t64_q8_band_input *input)
{
    for (unsigned r = 0; r < rows; ++r) {
        const uint8_t *strip = weights;
        int64_t sum = 0;
        double plain = 0.0;
        unsigned halves = 0;
        const unsigned lane = r % 8;
        for (unsigned start = 0; start < cols; start += 256) {
            const unsigned width = cols - start < 256 ? cols - start : 256;
            const unsigned tile_bytes = width * 8 + width / 32 * 16;
            const uint8_t *tile = strip + r / 8 * tile_bytes;
            const uint8_t *scale = tile + width * 8;
            int64_t half = 0;
            for (unsigned g = 0; g < width / 32; ++g) {
                const unsigned a = start / 32 + g;
                const unsigned ws = scale[g * 16 + lane * 2] << 8 | scale[g * 16 + lane * 2 + 1];
                const int16_t *x = input->quantized.codes[a];
                const float *src = input->original + a * 32;
                int32_t dot = 0;
                double reference = 0.0;
                for (unsigned k = 0; k < 32; ++k) {
                    const int w = (int8_t)tile[(g * 32 + k) * 8 + lane];
                    dot += w * x[k];
                    reference += w * (double)src[k];
                }
                const int64_t product = (int64_t)ws * input->alpha[a];
                if (product > INT32_MAX) ++audit.product_overflow;
                half += ((int64_t)dot * product) >> 8;
                plain += reference * ws;
                if (g % 4 == 3) {
                    audit_bound(half >> 16);
                    sum += half >> 16;
                    audit_bound(sum);
                    half = 0;
                    ++halves;
                }
            }
            strip += 8 * tile_bytes;
        }
        const int64_t delta = sum - result[r];
        const uint64_t error = delta < 0 ? -delta : delta;
        if (error > audit.worst) audit.worst = error;
        if (error > halves) ++audit.mismatch;
        plain = ldexp(plain, -(int)weight_shift);
        const double actual = ldexp((double)result[r], 24 - input->alpha_shift - (int)weight_shift);
        const double diff = actual - plain;
        audit.square_error += diff * diff;
        audit.square_reference += plain * plain;
        ++audit.rows;
    }
}
#endif

int t64_q8_band_project(const uint8_t *weights, unsigned rows, unsigned cols,
                        unsigned weight_shift, const struct t64_q8_band_input *input, float *out)
{
    if (cols < 256 || cols > 768 || (cols & 127) || ((uintptr_t)weights & 7) ||
        !rows || rows > T64_Q8_BAND_ROWS)
        return -1;

    uint64_t now = get_ticks();
    if (resident_width != cols) {
        if (!resident_width) rsp_init();
        unsigned i = cols / 128 - 2;
        rsp_load_code((void *)kernels[i].start, kernels[i].end - kernels[i].start, 0);
        rsp_load_data((void *)constants, sizeof constants, CONSTANTS);
        resident_width = cols;
    }
    _Alignas(16) uint32_t config[4] = {
        PhysicalAddr(weights), PhysicalAddr(input->quantized.codes), PhysicalAddr(result), 0
    };
    data_cache_hit_invalidate(result, sizeof result);
    data_cache_hit_writeback((void *)input->alpha, sizeof input->alpha);
    data_cache_hit_writeback(config, sizeof config);
    rsp_load_data((void *)input->alpha, sizeof input->alpha, ALPHA);
    rsp_load_data(config, sizeof config, CONFIG);
    uint64_t before_start = get_ticks();
    rsp_run_async();
    uint64_t before_wait = get_ticks();
    rsp_wait();
    uint64_t before_convert = get_ticks();

    /* The RSP retains the upper 32 bits after 24 fractional bits. */
    const float scale = ldexpf(1.0f, 24 - input->alpha_shift - (int)weight_shift);
    for (unsigned r = 0; r < rows; ++r)
        out[r] = (float)result[r] * scale;
    timers.setup += before_start - now;
    timers.start += before_wait - before_start;
    timers.wait += before_convert - before_wait;
    timers.convert += get_ticks() - before_convert;
    ++timers.launches;
#ifdef TB_MODEL_RSP_Q8_AUDIT
    audit_result(weights, rows, cols, weight_shift, input);
#endif
    return 0;
}

void t64_q8_band_report(unsigned token)
{
    debugf("TB_Q8_BAND,%u,launches=%u,reorder=0,publish=%llu,setup=%llu,start=%llu,wait=%llu,convert=%llu\n",
           token, timers.launches, (unsigned long long)timers.publish,
           (unsigned long long)timers.setup,
           (unsigned long long)timers.start, (unsigned long long)timers.wait,
           (unsigned long long)timers.convert);
    memset(&timers, 0, sizeof timers);
#ifdef TB_MODEL_RSP_Q8_AUDIT
    debugf("TB_Q8_AUDIT,%u,rows=%u,max_partial=%llu,product_overflow=%u,overflow=%u,delta=%llu,mismatch=%u,rel_rms=%.8g\n",
           token, audit.rows, (unsigned long long)audit.peak, audit.product_overflow, audit.overflow,
           (unsigned long long)audit.worst, audit.mismatch,
           audit.square_reference ? sqrt(audit.square_error / audit.square_reference) : 0.0);
    memset(&audit, 0, sizeof audit);
#endif
}

void t64_q8_band_publish(void *weights, unsigned bytes)
{
    const uint64_t start = get_ticks();
    data_cache_hit_writeback(weights, bytes);
    timers.publish += get_ticks() - start;
}

void t64_q8_band_forget(void)
{
    resident_width = 0;
}
