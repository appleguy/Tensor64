#include <libdragon.h>
#include <malloc.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../hardware_telemetry.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "oracle_contract.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_i4_probe);

enum {
    CMD_SCALED_BATCH = 1,
    CMD_PROBE_RUN = 0,
    CMD_PROBE_PRELOAD = 1,
    CMD_PROBE_COMPUTE = 2,
    CMD_PROBE_STORE = 3,
    K_MAX = 8,
    TILE_ROWS = 8,
    TILE_COLS = 64,
    TILE_WEIGHT_BYTES = 256,
    TILE_INT2_WEIGHT_BYTES = 128,
    TILE_RAW_BYTES = 32,
    GUARD_BYTES = 64,
    SAMPLE_REPETITIONS = 5,
};

enum case_kind { CASE_CONTROL, CASE_ROW_SCALE, CASE_INT2, CASE_BATCH_K };

typedef struct {
    unsigned rows;
    unsigned cols;
    unsigned groups;
    unsigned row_tiles;
    unsigned k_max;
    uint8_t *weights_grouped;
    uint8_t *weights_signed;
    uint8_t *weights_int2;
    int16_t *activations;       /* [group][k][64] */
    int16_t *activation0;       /* current promoted command expects [cols] */
    int32_t *activation_sums;   /* [group][k] */
    int32_t *baseline_sums;     /* current promoted command expects [group] */
    uint16_t *tile_scales;      /* [group][8-row tile], all Q15=512 */
    uint16_t *row_scales;       /* symmetric mode: one Q15 scale per row */
} dataset_t;

typedef struct {
    const char *id;
    enum case_kind kind;
    dataset_t *data;
    unsigned k;
    unsigned sample;
    unsigned order_index;
} case_t;

typedef struct {
    uint32_t dma_start, dma_issue, dma_end;
    uint32_t compute_start, compute_issue, compute_end;
    uint32_t input_crc, output_crc, oracle_crc;
    uint32_t mismatches;
    uint32_t output_guard_ok, dmem_canary_ok;
    uint32_t cpu_epilogue_ticks;
    uint32_t macs, compute_only_macs;
} sample_result_t;

static uint32_t scaled_overlay;
static uint32_t probe_overlay;
static uint32_t rng_state = 0x19a64b2du;

static uint32_t next_random(void)
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

static uint32_t phys24(const void *p)
{
    return PhysicalAddr(p) & 0x00ffffffu;
}

static uint32_t crc32_update(uint32_t crc, const void *data, size_t bytes)
{
    const uint8_t *p = (const uint8_t *)data;
    crc = ~crc;
    for (size_t i = 0; i < bytes; ++i) {
        crc ^= p[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320u & (uint32_t)-(int32_t)(crc & 1u));
    }
    return ~crc;
}

static uint8_t *alloc_guarded(size_t bytes)
{
    uint8_t *base = (uint8_t *)malloc_uncached(bytes + 2u * GUARD_BYTES);
    if (!base)
        return NULL;
    memset(base, 0xa5, bytes + 2u * GUARD_BYTES);
    memset(base + GUARD_BYTES, 0, bytes);
    return base;
}

static bool guarded_ok(const uint8_t *payload, size_t bytes)
{
    const uint8_t *base = payload - GUARD_BYTES;
    for (unsigned i = 0; i < GUARD_BYTES; ++i) {
        if (base[i] != 0xa5 || payload[bytes + i] != 0xa5)
            return false;
    }
    return true;
}

static uint32_t code_at(const uint8_t *weights, unsigned rows,
    unsigned group, unsigned row, unsigned col)
{
    const size_t tile = (size_t)group * (rows / TILE_ROWS) + row / TILE_ROWS;
    const size_t p = tile * TILE_WEIGHT_BYTES + (col / 4u) * 16u +
        (row % TILE_ROWS) * 2u;
    const uint32_t word = ((uint32_t)weights[p] << 8) | weights[p + 1u];
    return (word >> (4u * (col % 4u))) & 15u;
}

static int32_t signed_code_at(const uint8_t *weights, unsigned rows,
    unsigned group, unsigned row, unsigned col)
{
    const uint32_t nibble = code_at(weights, rows, group, row, col);
    return nibble >= 8u ? (int32_t)nibble - 16 : (int32_t)nibble;
}

static void set_nibble(uint8_t *weights, unsigned rows, unsigned group,
    unsigned row, unsigned col, uint32_t value)
{
    const size_t tile = (size_t)group * (rows / TILE_ROWS) + row / TILE_ROWS;
    const size_t p = tile * TILE_WEIGHT_BYTES + (col / 4u) * 16u +
        (row % TILE_ROWS) * 2u;
    uint16_t word = (uint16_t)(((uint16_t)weights[p] << 8) | weights[p + 1u]);
    const unsigned shift = 4u * (col % 4u);
    word = (uint16_t)((word & (uint16_t)~(15u << shift)) | ((value & 15u) << shift));
    weights[p] = (uint8_t)(word >> 8);
    weights[p + 1u] = (uint8_t)word;
}

static void set_int2(uint8_t *weights, unsigned rows, unsigned group,
    unsigned row, unsigned col, uint32_t value)
{
    const size_t tile = (size_t)group * (rows / TILE_ROWS) + row / TILE_ROWS;
    const size_t p = tile * TILE_INT2_WEIGHT_BYTES + (col / 8u) * 16u +
        (row % TILE_ROWS) * 2u;
    uint16_t word = (uint16_t)(((uint16_t)weights[p] << 8) | weights[p + 1u]);
    const unsigned shift = 2u * (col % 8u);
    word = (uint16_t)((word & (uint16_t)~(3u << shift)) | ((value & 3u) << shift));
    weights[p] = (uint8_t)(word >> 8);
    weights[p + 1u] = (uint8_t)word;
}

static int32_t signed_int2_code_at(const uint8_t *weights, unsigned rows,
    unsigned group, unsigned row, unsigned col)
{
    const size_t tile = (size_t)group * (rows / TILE_ROWS) + row / TILE_ROWS;
    const size_t p = tile * TILE_INT2_WEIGHT_BYTES + (col / 8u) * 16u +
        (row % TILE_ROWS) * 2u;
    const unsigned lane = col % 8u;
    const uint8_t packed = weights[p + (lane < 4u ? 1u : 0u)];
    return t64_probe_int2_decode(packed, lane % 4u);
}

static bool dataset_init(dataset_t *d, unsigned rows, unsigned cols)
{
    memset(d, 0, sizeof(*d));
    d->rows = rows;
    d->cols = cols;
    d->groups = cols / TILE_COLS;
    d->row_tiles = rows / TILE_ROWS;
    d->k_max = K_MAX;
    const size_t weight_bytes = (size_t)d->groups * d->row_tiles * TILE_WEIGHT_BYTES;
    const size_t int2_weight_bytes = (size_t)d->groups * d->row_tiles * TILE_INT2_WEIGHT_BYTES;
    d->weights_grouped = (uint8_t *)malloc_uncached(weight_bytes);
    d->weights_signed = (uint8_t *)malloc_uncached(weight_bytes);
    d->weights_int2 = (uint8_t *)malloc_uncached(int2_weight_bytes);
    d->activations = (int16_t *)malloc_uncached((size_t)d->groups * K_MAX * TILE_COLS * sizeof(int16_t));
    d->activation0 = (int16_t *)malloc_uncached((size_t)cols * sizeof(int16_t));
    d->activation_sums = (int32_t *)malloc_uncached((size_t)d->groups * K_MAX * sizeof(int32_t));
    d->baseline_sums = (int32_t *)malloc_uncached((size_t)d->groups * sizeof(int32_t));
    d->tile_scales = (uint16_t *)malloc_uncached((size_t)d->groups * d->row_tiles * sizeof(uint16_t));
    d->row_scales = (uint16_t *)malloc_uncached((size_t)rows * sizeof(uint16_t));
    if (!d->weights_grouped || !d->weights_signed || !d->weights_int2 || !d->activations ||
        !d->activation0 || !d->activation_sums || !d->baseline_sums ||
        !d->tile_scales || !d->row_scales)
        return false;

    memset(d->weights_grouped, 0, weight_bytes);
    memset(d->weights_signed, 0, weight_bytes);
    memset(d->weights_int2, 0, int2_weight_bytes);
    for (unsigned g = 0; g < d->groups; ++g) {
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned col = 0; col < TILE_COLS; ++col) {
                uint32_t code = (next_random() >> 12) & 15u;
                set_nibble(d->weights_grouped, rows, g, row, col, code);
                set_nibble(d->weights_signed, rows, g, row, col, (code - 8u) & 15u);
                set_int2(d->weights_int2, rows, g, row, col, code & 3u);
            }
        }
    }
    for (unsigned g = 0; g < d->groups; ++g) {
        for (unsigned k = 0; k < K_MAX; ++k) {
            int32_t sum = 0;
            for (unsigned col = 0; col < TILE_COLS; ++col) {
                const int32_t x = (int32_t)(next_random() % 16383u) - 8191;
                d->activations[((size_t)g * K_MAX + k) * TILE_COLS + col] = (int16_t)x;
                sum += x;
                if (k == 0)
                    d->activation0[g * TILE_COLS + col] = (int16_t)x;
            }
            d->activation_sums[g * K_MAX + k] = sum;
            if (k == 0)
                d->baseline_sums[g] = sum;
        }
        for (unsigned rt = 0; rt < d->row_tiles; ++rt)
            d->tile_scales[g * d->row_tiles + rt] = 512u;
    }
    for (unsigned r = 0; r < rows; ++r)
        d->row_scales[r] = (uint16_t)(4096u + (r % 5u) * 2048u);
    return true;
}

static void dataset_free(dataset_t *d)
{
    if (d->weights_grouped) free_uncached(d->weights_grouped);
    if (d->weights_signed) free_uncached(d->weights_signed);
    if (d->weights_int2) free_uncached(d->weights_int2);
    if (d->activations) free_uncached(d->activations);
    if (d->activation0) free_uncached(d->activation0);
    if (d->activation_sums) free_uncached(d->activation_sums);
    if (d->baseline_sums) free_uncached(d->baseline_sums);
    if (d->tile_scales) free_uncached(d->tile_scales);
    if (d->row_scales) free_uncached(d->row_scales);
    memset(d, 0, sizeof(*d));
}

static uint32_t input_crc_for(const case_t *c)
{
    dataset_t *d = c->data;
    const uint8_t *weights = c->kind == CASE_ROW_SCALE ? d->weights_signed :
        c->kind == CASE_INT2 ? d->weights_int2 : d->weights_grouped;
    const size_t weight_bytes = (size_t)d->groups * d->row_tiles *
        (c->kind == CASE_INT2 ? TILE_INT2_WEIGHT_BYTES : TILE_WEIGHT_BYTES);
    uint32_t crc = crc32_update(0, weights, weight_bytes);
    for (unsigned g = 0; g < d->groups; ++g)
        crc = crc32_update(crc, d->activations + ((size_t)g * K_MAX * TILE_COLS),
            (size_t)c->k * TILE_COLS * sizeof(int16_t));
    return crc;
}

static void unpack_8_dots(const uint8_t *wire, int32_t out[TILE_ROWS])
{
    const uint16_t *halves = (const uint16_t *)wire;
    for (unsigned r = 0; r < TILE_ROWS; ++r) {
        const uint32_t bits = ((uint32_t)halves[8u + r] << 16) | halves[r];
        memcpy(&out[r], &bits, sizeof(bits));
    }
}

static void oracle_grouped(const dataset_t *d, unsigned k, int32_t *out)
{
    for (unsigned row = 0; row < d->rows; ++row) {
        int64_t accumulated = 0;
        for (unsigned g = 0; g < d->groups; ++g) {
            int32_t centered[TILE_COLS];
            const int16_t *act = d->activations + ((size_t)g * K_MAX + k) * TILE_COLS;
            for (unsigned col = 0; col < TILE_COLS; ++col)
                centered[col] = (int32_t)code_at(d->weights_grouped, d->rows, g, row, col) - 8;
            const int64_t dot = t64_probe_dot_i32_i16(centered, act, TILE_COLS);
            accumulated += t64_probe_grouped_contribution(dot,
                d->tile_scales[g * d->row_tiles + row / TILE_ROWS]);
        }
        out[row] = (int32_t)accumulated;
    }
}

static void oracle_symmetric(const dataset_t *d, int32_t *out)
{
    for (unsigned row = 0; row < d->rows; ++row) {
        int64_t dot = 0;
        for (unsigned g = 0; g < d->groups; ++g) {
            int32_t signed_weights[TILE_COLS];
            const int16_t *act = d->activations + ((size_t)g * K_MAX) * TILE_COLS;
            for (unsigned col = 0; col < TILE_COLS; ++col)
                signed_weights[col] = signed_code_at(d->weights_signed, d->rows, g, row, col);
            dot += t64_probe_dot_i32_i16(signed_weights, act, TILE_COLS);
        }
        out[row] = t64_probe_row_scale_output(dot, d->row_scales[row]);
    }
}

static void oracle_int2(const dataset_t *d, int32_t *out)
{
    for (unsigned row = 0; row < d->rows; ++row) {
        int64_t accumulated = 0;
        for (unsigned g = 0; g < d->groups; ++g) {
            int32_t signed_weights[TILE_COLS];
            const int16_t *act = d->activations + ((size_t)g * K_MAX) * TILE_COLS;
            for (unsigned col = 0; col < TILE_COLS; ++col)
                signed_weights[col] = signed_int2_code_at(d->weights_int2,
                    d->rows, g, row, col);
            const int64_t dot = t64_probe_dot_i32_i16(signed_weights, act, TILE_COLS);
            accumulated += t64_probe_grouped_contribution(dot,
                d->tile_scales[g * d->row_tiles + row / TILE_ROWS]);
        }
        out[row] = (int32_t)accumulated;
    }
}

static uint32_t tile_dot_reference(const case_t *c, unsigned k, int32_t out[TILE_ROWS])
{
    dataset_t *d = c->data;
    const uint8_t *weights = c->kind == CASE_ROW_SCALE ? d->weights_signed :
        c->kind == CASE_INT2 ? d->weights_int2 : d->weights_grouped;
    const unsigned group = 0;
    const unsigned row_base = 0;
    const int16_t *acts = d->activations + ((size_t)group * K_MAX + k) * TILE_COLS;
    int32_t tile_weights[TILE_COLS];
    for (unsigned r = 0; r < TILE_ROWS; ++r) {
        for (unsigned col = 0; col < TILE_COLS; ++col) {
            tile_weights[col] = c->kind == CASE_ROW_SCALE
                ? signed_code_at(weights, d->rows, group, row_base + r, col)
                : c->kind == CASE_INT2
                    ? signed_int2_code_at(weights, d->rows, group, row_base + r, col)
                    : (int32_t)code_at(weights, d->rows, group, row_base + r, col);
        }
        out[r] = (int32_t)t64_probe_dot_i32_i16(tile_weights, acts, TILE_COLS);
    }
    return crc32_update(0, out, TILE_ROWS * sizeof(int32_t));
}

static bool run_probe_compute_control(const case_t *c,
    uint32_t *start, uint32_t *issue, uint32_t *end, uint32_t *dmem_ok)
{
    dataset_t *d = c->data;
    const uint8_t *weights = c->kind == CASE_ROW_SCALE ? d->weights_signed :
        c->kind == CASE_INT2 ? d->weights_int2 : d->weights_grouped;
    const int16_t *acts = d->activations;
    uint8_t *guarded = alloc_guarded((size_t)c->k * TILE_RAW_BYTES + 8u);
    if (!guarded)
        return false;
    const uint32_t mode = c->kind == CASE_ROW_SCALE ? 1u :
        c->kind == CASE_INT2 ? 2u : 0u;

    rspq_write(probe_overlay, CMD_PROBE_PRELOAD, phys24(weights), phys24(acts), c->k, mode);
    rspq_flush();
    rspq_wait();

    *start = TICKS_READ();
    rspq_write(probe_overlay, CMD_PROBE_COMPUTE, c->k, mode);
    rspq_flush();
    *issue = TICKS_READ();
    rspq_wait();
    *end = TICKS_READ();

    rspq_write(probe_overlay, CMD_PROBE_STORE, phys24(guarded + GUARD_BYTES), c->k);
    rspq_flush();
    rspq_wait();

    bool ok = guarded_ok(guarded + GUARD_BYTES, (size_t)c->k * TILE_RAW_BYTES + 8u);
    int32_t ref[TILE_ROWS];
    uint32_t errors = 0;
    for (unsigned k = 0; k < c->k; ++k) {
        int32_t got[TILE_ROWS];
        unpack_8_dots(guarded + GUARD_BYTES + k * TILE_RAW_BYTES, got);
        tile_dot_reference(c, k, ref);
        for (unsigned r = 0; r < TILE_ROWS; ++r)
            errors += got[r] != ref[r];
    }
    const uint32_t *status = (const uint32_t *)(guarded + GUARD_BYTES + c->k * TILE_RAW_BYTES);
    *dmem_ok = status[0] == 0 && status[1] == 0;
    ok &= errors == 0 && *dmem_ok;
    free_uncached(guarded);
    return ok;
}

static bool run_baseline(const case_t *c, sample_result_t *r)
{
    dataset_t *d = c->data;
    const size_t raw_bytes = (size_t)d->rows * sizeof(int32_t);
    uint8_t *raw = alloc_guarded(raw_bytes);
    int32_t *actual = (int32_t *)malloc((size_t)d->rows * sizeof(int32_t));
    int32_t *expected = (int32_t *)malloc((size_t)d->rows * sizeof(int32_t));
    if (!raw || !actual || !expected) {
        if (raw) free_uncached(raw);
        free(actual); free(expected);
        return false;
    }
    r->dma_start = TICKS_READ();
    rspq_write(scaled_overlay, CMD_SCALED_BATCH,
        phys24(d->weights_grouped), phys24(d->activation0), phys24(raw + GUARD_BYTES),
        d->rows, phys24(d->tile_scales), phys24(d->baseline_sums), d->groups, 0);
    rspq_flush();
    r->dma_issue = TICKS_READ();
    rspq_wait();
    r->dma_end = TICKS_READ();
    r->cpu_epilogue_ticks = TICKS_READ();
    for (unsigned row = 0; row < d->rows; ++row) {
        const uint16_t *halves = (const uint16_t *)(raw + GUARD_BYTES);
        const uint16_t *tile = halves + (row / TILE_ROWS) * 16u;
        const uint32_t bits = ((uint32_t)tile[8u + row % TILE_ROWS] << 16) | tile[row % TILE_ROWS];
        memcpy(&actual[row], &bits, sizeof(bits));
    }
    r->cpu_epilogue_ticks = TICKS_READ() - r->cpu_epilogue_ticks;
    oracle_grouped(d, 0, expected);
    r->mismatches = 0;
    for (unsigned row = 0; row < d->rows; ++row)
        r->mismatches += actual[row] != expected[row];
    r->input_crc = input_crc_for(c);
    r->output_crc = crc32_update(0, actual, raw_bytes);
    r->oracle_crc = crc32_update(0, expected, raw_bytes);
    r->output_guard_ok = guarded_ok(raw + GUARD_BYTES, raw_bytes);
    r->macs = d->rows * d->cols;
    free_uncached(raw);
    free(actual); free(expected);
    return r->mismatches == 0 && r->output_guard_ok;
}

static bool run_candidate(const case_t *c, sample_result_t *r)
{
    dataset_t *d = c->data;
    const unsigned k = c->k;
    const uint32_t mode = c->kind == CASE_ROW_SCALE ? 1u :
        c->kind == CASE_INT2 ? 2u : 0u;
    const size_t tile_count = (size_t)d->groups * d->row_tiles;
    const size_t tile_stride = (size_t)k * TILE_RAW_BYTES + 8u;
    const size_t raw_bytes = tile_count * tile_stride;
    uint8_t *raw = alloc_guarded(raw_bytes);
    int32_t *actual = (int32_t *)malloc((size_t)k * d->rows * sizeof(int32_t));
    int32_t *expected = (int32_t *)malloc((size_t)k * d->rows * sizeof(int32_t));
    int64_t *accum = (int64_t *)calloc((size_t)k * d->rows, sizeof(int64_t));
    if (!raw || !actual || !expected || !accum) {
        if (raw) free_uncached(raw);
        free(actual); free(expected); free(accum);
        return false;
    }

    const uint8_t *weights = c->kind == CASE_ROW_SCALE ? d->weights_signed :
        c->kind == CASE_INT2 ? d->weights_int2 : d->weights_grouped;
    r->dma_start = TICKS_READ();
    for (unsigned g = 0; g < d->groups; ++g) {
        const int16_t *act_tile = d->activations + ((size_t)g * K_MAX * TILE_COLS);
        for (unsigned rt = 0; rt < d->row_tiles; ++rt) {
            const size_t tile_index = (size_t)g * d->row_tiles + rt;
            const size_t weight_stride = c->kind == CASE_INT2
                ? TILE_INT2_WEIGHT_BYTES : TILE_WEIGHT_BYTES;
            const uint8_t *w_tile = weights + tile_index * weight_stride;
            uint8_t *out_tile = raw + GUARD_BYTES + tile_index * tile_stride;
            rspq_write(probe_overlay, CMD_PROBE_RUN,
                phys24(w_tile), phys24(act_tile), phys24(out_tile), k,
                mode, 0, 0, 0);
        }
    }
    rspq_flush();
    r->dma_issue = TICKS_READ();
    rspq_wait();
    r->dma_end = TICKS_READ();

    uint32_t dmem_ok = 1;
    r->cpu_epilogue_ticks = TICKS_READ();
    for (unsigned g = 0; g < d->groups; ++g) {
        for (unsigned rt = 0; rt < d->row_tiles; ++rt) {
            const size_t tile_index = (size_t)g * d->row_tiles + rt;
            const uint8_t *tile = raw + GUARD_BYTES + tile_index * tile_stride;
            const uint32_t *status = (const uint32_t *)(tile + (size_t)k * TILE_RAW_BYTES);
            dmem_ok &= status[0] == 0 && status[1] == 0;
            for (unsigned ki = 0; ki < k; ++ki) {
                int32_t dots[TILE_ROWS];
                unpack_8_dots(tile + ki * TILE_RAW_BYTES, dots);
                for (unsigned rr = 0; rr < TILE_ROWS; ++rr) {
                    const unsigned row = rt * TILE_ROWS + rr;
                    int64_t dot = dots[rr];
                    if (c->kind == CASE_BATCH_K) {
                        const int64_t sum = d->activation_sums[g * K_MAX + ki];
                        dot -= 8 * sum;
                        dot = t64_probe_grouped_contribution(dot,
                            d->tile_scales[g * d->row_tiles + rt]);
                    } else if (c->kind == CASE_INT2) {
                        dot = t64_probe_grouped_contribution(dot,
                            d->tile_scales[g * d->row_tiles + rt]);
                    }
                    accum[(size_t)ki * d->rows + row] += dot;
                }
            }
        }
    }
    if (c->kind == CASE_ROW_SCALE) {
        for (unsigned row = 0; row < d->rows; ++row)
            actual[row] = t64_probe_row_scale_output(accum[row], d->row_scales[row]);
    } else {
        for (unsigned ki = 0; ki < k; ++ki)
            for (unsigned row = 0; row < d->rows; ++row)
                actual[(size_t)ki * d->rows + row] = (int32_t)accum[(size_t)ki * d->rows + row];
    }
    r->cpu_epilogue_ticks = (uint32_t)(TICKS_READ() - r->cpu_epilogue_ticks);

    if (c->kind == CASE_ROW_SCALE)
        oracle_symmetric(d, expected);
    else if (c->kind == CASE_INT2)
        oracle_int2(d, expected);
    else
        for (unsigned ki = 0; ki < k; ++ki)
            oracle_grouped(d, ki, expected + (size_t)ki * d->rows);
    const size_t output_count = (size_t)(c->kind == CASE_ROW_SCALE ? 1u : k) * d->rows;
    const size_t output_size = output_count * sizeof(int32_t);
    r->mismatches = 0;
    for (size_t i = 0; i < output_count; ++i)
        r->mismatches += actual[i] != expected[i];
    r->input_crc = input_crc_for(c);
    r->output_crc = crc32_update(0, actual, output_size);
    r->oracle_crc = crc32_update(0, expected, output_size);
    r->output_guard_ok = guarded_ok(raw + GUARD_BYTES, raw_bytes);
    r->dmem_canary_ok = dmem_ok;
    r->macs = d->rows * d->cols * (c->kind == CASE_ROW_SCALE ? 1u : k);
    r->compute_only_macs = TILE_ROWS * TILE_COLS * k;
    free_uncached(raw);
    free(actual); free(expected); free(accum);
    return r->mismatches == 0 && r->output_guard_ok && r->dmem_canary_ok;
}

static bool measure_compute_only(const case_t *c, sample_result_t *r)
{
    uint32_t canary_ok = 0;
    const bool ok = run_probe_compute_control(c, &r->compute_start,
        &r->compute_issue, &r->compute_end, &canary_ok);
    r->dmem_canary_ok &= canary_ok;
    if (!ok)
        ++r->mismatches;
    r->compute_only_macs = TILE_ROWS * TILE_COLS * c->k;
    return ok;
}

static bool run_one(case_t *c, sample_result_t *r)
{
    memset(r, 0, sizeof(*r));
    r->dmem_canary_ok = 1;
    bool ok = c->kind == CASE_CONTROL ? run_baseline(c, r) : run_candidate(c, r);
    if (!measure_compute_only(c, r))
        ok = false;
    return ok;
}

static uint32_t ticks_elapsed(uint32_t start, uint32_t end)
{
    return end - start;
}

static void log_sample(const case_t *c, const sample_result_t *r)
{
    const uint32_t dma_ticks = ticks_elapsed(r->dma_start, r->dma_end);
    const uint32_t compute_ticks = ticks_elapsed(r->compute_start, r->compute_end);
    t64_hwtelemetry_logf(
        "T64BENCH,ROM1A_SAMPLE,case_id=%s,sample=%u,order_index=%u,rows=%u,cols=%u,k=%u,macs=%" PRIu32 ","
        "input_crc=%08" PRIx32 ",output_crc=%08" PRIx32 ",oracle_crc=%08" PRIx32 ",mismatches=%" PRIu32 ","
        "output_guard_ok=%" PRIu32 ",dmem_canary_ok=%" PRIu32 ","
        "dma_raw_start=%" PRIu32 ",dma_raw_issue=%" PRIu32 ",dma_raw_end=%" PRIu32 ",dma_ticks=%" PRIu32 ","
        "compute_raw_start=%" PRIu32 ",compute_raw_issue=%" PRIu32 ",compute_raw_end=%" PRIu32 ","
        "compute_ticks=%" PRIu32 ",compute_only_macs=%" PRIu32 ",cpu_epilogue_ticks=%" PRIu32 "\n",
        c->id, c->sample, c->order_index, c->data->rows, c->data->cols, c->k,
        r->macs, r->input_crc, r->output_crc, r->oracle_crc, r->mismatches,
        r->output_guard_ok, r->dmem_canary_ok,
        r->dma_start, r->dma_issue, r->dma_end, dma_ticks,
        r->compute_start, r->compute_issue, r->compute_end,
        compute_ticks, r->compute_only_macs, r->cpu_epilogue_ticks);
}

static void idle_forever(bool complete)
{
    (void)complete;
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("probe_rom1a", T64_BUILD_SHA);
    debug_init_usblog();
    sc64aux_init(NULL);
    t64_hwtelemetry_init();
    t64_hwtelemetry_logf("META,schema=1,kind=probe_rom1a,probe_revision=2,activation_qmax=8191,"
        "group_contract=q15_per_8row_tile_scale_512,output_contract=q6_floor_div_512,"
        "int2_contract=signed_twos_complement_2bit_q15_per_8row_x64_tile_scale_512,"
        "batchk_contract=per_activation_grouped_int4,physical_run=deferred_to_hil\n");
    t64_hwtelemetry_logf("META,rom_build_id=%s\n", T64_ROM_BUILD_ID);

    rspq_init();
    scaled_overlay = rspq_overlay_register(&rsp_scaled_i4);
    probe_overlay = rspq_overlay_register(&rsp_i4_probe);

    dataset_t small, large;
    bool all_ok = dataset_init(&small, 32, 64) && dataset_init(&large, 512, 512);
    if (!all_ok) {
        t64_hwtelemetry_logf("STATUS,probe_rom1a,allocation_failed\n");
        t64_hwtelemetry_flush(false);
        idle_forever(false);
        return 1;
    }

    case_t cases[12];
    unsigned n = 0;
    dataset_t *datasets[2] = {&small, &large};
    const char *shape_names[2] = {"32x64", "512x512"};
    for (unsigned s = 0; s < 2; ++s) {
        cases[n++] = (case_t){.id = s == 0 ? "control_grouped_32x64" : "control_grouped_512x512",
            .kind = CASE_CONTROL, .data = datasets[s], .k = 1};
        cases[n++] = (case_t){.id = s == 0 ? "row_scale_32x64" : "row_scale_512x512",
            .kind = CASE_ROW_SCALE, .data = datasets[s], .k = 1};
        cases[n++] = (case_t){.id = s == 0 ? "int2_signed_32x64" : "int2_signed_512x512",
            .kind = CASE_INT2, .data = datasets[s], .k = 1};
        cases[n++] = (case_t){.id = s == 0 ? "batchk2_32x64" : "batchk2_512x512",
            .kind = CASE_BATCH_K, .data = datasets[s], .k = 2};
        cases[n++] = (case_t){.id = s == 0 ? "batchk4_32x64" : "batchk4_512x512",
            .kind = CASE_BATCH_K, .data = datasets[s], .k = 4};
        cases[n++] = (case_t){.id = s == 0 ? "batchk8_32x64" : "batchk8_512x512",
            .kind = CASE_BATCH_K, .data = datasets[s], .k = 8};
        (void)shape_names;
    }

    t64_hwtelemetry_logf("META,case_count=12,warmup_per_case=1,repetitions=5,order=ascending_then_descending,"
        "timer=cp0_count,ticks_per_second=%u,compute_only_feature=resident_8x64_tile\n",
        (unsigned)TICKS_PER_SECOND);
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_RSP_PROBE, 0, 12, 0);

    for (unsigned i = 0; i < n; ++i) {
        sample_result_t warm;
        cases[i].sample = 0;
        cases[i].order_index = i;
        debugf("T64BENCH,PROBE_ROM1A,CASE_BEGIN,phase=warmup,case_id=%s,rows=%u,cols=%u,k=%u,order_index=%u\n",
            cases[i].id, cases[i].data->rows, cases[i].data->cols,
            cases[i].k, cases[i].order_index);
        bool warm_ok = run_one(&cases[i], &warm);
        all_ok &= warm_ok;
        debugf("T64BENCH,PROBE_ROM1A,CASE_END,phase=warmup,case_id=%s,status=%s\n",
            cases[i].id, warm_ok ? "passed" : "failed");
    }

    for (unsigned sample = 0; sample < SAMPLE_REPETITIONS; ++sample) {
        for (unsigned pos = 0; pos < n; ++pos) {
            const unsigned index = (sample & 1u) ? n - 1u - pos : pos;
            cases[index].sample = sample;
            cases[index].order_index = pos;
            t64_hwtelemetry_checkpoint(T64_HW_STAGE_RSP_PROBE, sample * n + pos + 1u,
                SAMPLE_REPETITIONS * n, index);
            t64_hwtelemetry_heartbeat();
            sample_result_t result;
            debugf("T64BENCH,PROBE_ROM1A,CASE_BEGIN,phase=sample,case_id=%s,sample=%u,rows=%u,cols=%u,k=%u,order_index=%u\n",
                cases[index].id, sample, cases[index].data->rows,
                cases[index].data->cols, cases[index].k, cases[index].order_index);
            bool ok = run_one(&cases[index], &result);
            all_ok &= ok;
            debugf("T64BENCH,PROBE_ROM1A,CASE_END,phase=sample,case_id=%s,sample=%u,status=%s\n",
                cases[index].id, sample, ok ? "passed" : "failed");
            log_sample(&cases[index], &result);
            sc64aux_poll();
        }
    }

    t64_hwtelemetry_logf("T64BENCH,ROM1A_DONE,1\n");
    t64_hwtelemetry_logf("STATUS,probe_rom1a,%s\n", all_ok ? "passed" : "failed");
    t64_hwtelemetry_flush(all_ok);
    dataset_free(&small);
    dataset_free(&large);
    idle_forever(all_ok);
    return all_ok ? 0 : 1;
}
