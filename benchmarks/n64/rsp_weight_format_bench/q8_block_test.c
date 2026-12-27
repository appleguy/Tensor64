/* Opt-in arithmetic fixture for the signed Q8 RSP weight-format kernel. */
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __mips__
#include <libdragon.h>
#if !defined(Q8_ISSUE) && !defined(Q8_FULL_PACKET)
DEFINE_RSP_UCODE(rsp_wfmt_q8_block);
#endif
#ifdef Q8_PREINTERLEAVED
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
DEFINE_RSP_UCODE(rsp_wfmt_q8_pre);
#ifdef Q8_ISSUE
DEFINE_RSP_UCODE(rsp_wfmt_q8_issue);
#ifdef Q8_PACKET
DEFINE_RSP_UCODE(rsp_wfmt_q8_packet);
#endif
#endif
#if defined(Q8_FULL_PACKET)
#ifndef Q8_PACKET_RETRY
DEFINE_RSP_UCODE(rsp_wfmt_q8_full_slices);
#endif
DEFINE_RSP_UCODE(rsp_wfmt_q8_full_packet);
#elif defined(Q8_PI_PIPE_RESIDENT)
DEFINE_RSP_UCODE(rsp_q8_resident);
#endif
#endif
#define REPORT debugf
#else
#define REPORT printf
#endif

enum {
    LANES = 8, BLOCK = 32, SLAB = 8, ROWS = 128, COLS = 768,
    BLOCKS = COLS / BLOCK, OUT_OFFSET = 2576,
};

typedef struct {
    int16_t active[BLOCK];
    int8_t weight[BLOCK][LANES];
} dmem_block;

typedef struct {
    uint32_t count;
    uint32_t reserved[3];
    dmem_block block[SLAB];
} dmem_input;

typedef struct {
    uint16_t high[LANES];
    uint16_t middle[LANES];
} dmem_sums;

_Static_assert(offsetof(dmem_input, block) == 16, "DMEM header");
_Static_assert(offsetof(dmem_block, weight) == 64, "DMEM LPV base");
_Static_assert(sizeof(dmem_block) == 320, "DMEM block stride");
_Static_assert(sizeof(dmem_input) == OUT_OFFSET, "DMEM output base");
_Static_assert(sizeof(dmem_sums) == 32, "DMEM result stride");
_Static_assert(OUT_OFFSET + SLAB * sizeof(dmem_sums) <= 4096, "DMEM capacity");

#if !defined(Q8_ISSUE) && !defined(Q8_FULL_PACKET)
static _Alignas(16) dmem_input input;
#endif
static _Alignas(16) dmem_sums sums[SLAB];
static int8_t weights[ROWS][COLS];
static int8_t active[COLS];
static float original[COLS];
static float active_scale[BLOCKS], weight_scale[ROWS][BLOCKS];
#if !defined(Q8_ISSUE) && !defined(Q8_FULL_PACKET)
static float q8_logits[ROWS], reference_logits[ROWS], float_logits[ROWS];
#endif
static unsigned mismatches;

#if !defined(Q8_ISSUE) && !defined(Q8_FULL_PACKET)
static void execute(unsigned count)
{
    input.count = count;
#ifdef __mips__
    const size_t input_bytes = offsetof(dmem_input, block) + count * sizeof(dmem_block);
    const size_t output_bytes = count * sizeof(dmem_sums);
    data_cache_hit_writeback(&input, input_bytes);
    rsp_load_data(&input, input_bytes, 0);
    rsp_run();
    rsp_read_data(sums, output_bytes, OUT_OFFSET);
#else
    /* Model the packet and accumulator slices. The oracle uses the original
     * row-major weights and activation codes, independently of this packet. */
    for (unsigned b = 0; b < count; ++b) {
        for (int l = 0; l < LANES; ++l) {
            int64_t accumulator = 0;
            for (int c = 0; c < BLOCK; ++c)
                accumulator += (int64_t)input.block[b].active[c] *
                               input.block[b].weight[c][l] * 16777216;
            uint64_t bits = (uint64_t)accumulator;
            sums[b].high[l] = (uint16_t)(bits >> 32);
            sums[b].middle[l] = (uint16_t)(bits >> 16);
        }
    }
#endif
}

#endif

static int32_t unpack_sum(int block, int lane)
{
    int32_t high = sums[block].high[lane];
    if (high >= 32768)
        high -= 65536;
    uint16_t middle = sums[block].middle[lane];
    return high * 256 + middle / 256;
}

#ifdef Q8_REDUCE
static inline int32_t unpack_live_sum(int block, int lane)
{
    int16_t high;
    memcpy(&high, &sums[block].high[lane], sizeof(high));
    return (int32_t)high * 256 + (sums[block].middle[lane] >> 8);
}
#endif

#if !defined(Q8_ISSUE) && !defined(Q8_FULL_PACKET)
static int32_t signed_sum(int block, int lane)
{
    mismatches += (sums[block].middle[lane] & 255u) != 0;
    return unpack_sum(block, lane);
}

static int32_t oracle(int row, int first)
{
    int32_t result = 0;
    for (int c = first; c < first + BLOCK; ++c)
        result += (int32_t)active[c] * weights[row][c];
    return result;
}

static void pack(int first_row, int first_block, int count)
{
    for (int b = 0; b < count; ++b) {
        for (int c = 0; c < BLOCK; ++c) {
            int column = (first_block + b) * BLOCK + c;
            input.block[b].active[c] = active[column];
            for (int l = 0; l < LANES; ++l)
                input.block[b].weight[c][l] = weights[first_row + l][column];
        }
    }
}

static void signed_block(void)
{
    for (int c = 0; c < BLOCK; ++c) {
        active[c] = -128;
        weights[0][c] = -128;
        weights[1][c] = 127;
        weights[2][c] = c % 2 ? 127 : -128;
        weights[3][c] = 0;
        for (int l = 4; l < LANES; ++l)
            weights[l][c] = (int8_t)((c * 29 + l * 31) % 256 - 128);
    }
    pack(0, 0, 1);
    execute(1);
    for (int l = 0; l < LANES; ++l) {
        int32_t actual = signed_sum(0, l);
        int32_t expected = oracle(l, 0);
        mismatches += actual != expected;
#ifdef Q8_REDUCE
        mismatches += unpack_live_sum(0, l) != expected;
#endif
        REPORT("Q8,BLOCK,lane=%d,sum=%ld,expected=%ld\n",
               l, (long)actual, (long)expected);
    }
    REPORT("Q8,BLOCK_END,calls=1,errors=%u\n", mismatches);
}

#endif

static uint32_t fixture_random(void)
{
    static uint32_t state = 0x50524131u;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void fill_band(void)
{
    static const float scales[] = {1.0f / 128, 1.0f / 256, 1.0f / 512, 1.0f / 1024};
    for (int b = 0; b < BLOCKS; ++b) {
        float max_abs = 0;
        for (int c = b * BLOCK; c < (b + 1) * BLOCK; ++c) {
            original[c] = ((int)(fixture_random() & 2047u) - 1024) / 1024.0f;
            max_abs = fmaxf(max_abs, fabsf(original[c]));
        }
        active_scale[b] = max_abs / 127.0f;
        for (int c = b * BLOCK; c < (b + 1) * BLOCK; ++c) {
            float scaled = original[c] / active_scale[b];
            active[c] = (int8_t)(scaled + (scaled < 0 ? -0.5f : 0.5f));
        }
    }
    for (int r = 0; r < ROWS; ++r) {
        for (int c = 0; c < COLS; ++c)
            weights[r][c] = (int8_t)((int)(fixture_random() >> 24) - 128);
        for (int b = 0; b < BLOCKS; ++b)
            weight_scale[r][b] = scales[(r + b) % 4];
    }
}

#if !defined(Q8_ISSUE) && !defined(Q8_FULL_PACKET)
static void head_band(void)
{
    fill_band();
    unsigned calls = 0;
    unsigned band_errors = mismatches;
    for (int row = 0; row < ROWS; row += LANES) {
        for (int first = 0; first < BLOCKS; first += SLAB) {
            pack(row, first, SLAB);
            execute(SLAB);
            ++calls;
            for (int b = 0; b < SLAB; ++b) {
                int block = first + b;
                for (int l = 0; l < LANES; ++l) {
                    int r = row + l;
                    int32_t actual = signed_sum(b, l);
                    int32_t expected = oracle(r, block * BLOCK);
                    mismatches += actual != expected;
                    float scale = active_scale[block] * weight_scale[r][block];
                    q8_logits[r] += actual * scale;
                    reference_logits[r] += expected * scale;
                    for (int c = block * BLOCK; c < (block + 1) * BLOCK; ++c)
                        float_logits[r] += original[c] * (weights[r][c] * weight_scale[r][block]);
                }
            }
        }
    }

    int integer_winner = 0, float_winner = 0;
    float max_error = 0;
    double squared_error = 0, squared_reference = 0;
    for (int r = 0; r < ROWS; ++r) {
        mismatches += q8_logits[r] != reference_logits[r];
        if (q8_logits[r] > q8_logits[integer_winner])
            integer_winner = r;
        if (float_logits[r] > float_logits[float_winner])
            float_winner = r;
        float error = fabsf(q8_logits[r] - float_logits[r]);
        max_error = fmaxf(max_error, error);
        squared_error += (double)error * error;
        squared_reference += (double)float_logits[r] * float_logits[r];
    }
    REPORT("Q8,BAND,calls=%u,block_sums=%d,logits=%d,errors=%u,"
           "max_float_error=%.9f,relative_rms=%.9f,integer_winner=%d,float_winner=%d\n",
           calls, ROWS * BLOCKS, ROWS, mismatches - band_errors, max_error,
           sqrt(squared_error / squared_reference), integer_winner, float_winner);
}

#endif

#ifdef Q8_PREINTERLEAVED
#ifndef Q8_PI_PIPE
#include "q8_band_generated.h"
#endif

enum {
    TILES = (ROWS / LANES) * (BLOCKS / SLAB),
    TILE_CODES = SLAB * BLOCK * LANES, TILE_SCALES = SLAB * LANES,
    DISK_BLOCK_BYTES = 2 + BLOCK, PRE_WEIGHT_OFFSET = 512,
    PRE_OUT_OFFSET = PRE_WEIGHT_OFFSET + TILE_CODES,
};

static _Alignas(16) int16_t widened[BLOCKS][BLOCK];
#ifndef Q8_PI_PIPE
#ifndef Q8_ISSUE
static _Alignas(16) uint8_t packed_codes[TILE_CODES];
static uint16_t packed_scales[TILE_SCALES];
#endif
static float timed_logits[ROWS];

_Static_assert(sizeof(q8_disk_blocks) == ROWS * BLOCKS * DISK_BLOCK_BYTES, "Q8_0 disk size");
_Static_assert(sizeof(q8_lpv_weights) == TILES * TILE_CODES, "LPV export size");
_Static_assert(sizeof(q8_fp16_scales) == TILES * TILE_SCALES * 2, "scale export size");
#endif
_Static_assert(sizeof(widened[0]) * SLAB == PRE_WEIGHT_OFFSET, "activation DMA size");
_Static_assert(PRE_OUT_OFFSET + sizeof(sums) <= 4096, "split DMEM capacity");

#ifdef Q8_PI_PIPE_RESIDENT
enum { RESIDENT_WEIGHT_OFFSET = sizeof(widened), RESIDENT_OUT_OFFSET = RESIDENT_WEIGHT_OFFSET + TILE_CODES };
_Static_assert(RESIDENT_WEIGHT_OFFSET == 1536 && RESIDENT_OUT_OFFSET == 3584 &&
               RESIDENT_OUT_OFFSET + sizeof(sums) == 3840 && SLAB == 8 && BLOCKS == 24,
               "resident DMEM layout and PC entries");
#ifndef __mips__
static int16_t resident_widened[BLOCKS][BLOCK];
#endif
#endif

#ifndef Q8_PACKET
static float fp16_scale(uint16_t half)
{
    uint32_t exponent = half & 0x7c00u;
    uint32_t bits = (uint32_t)(half & 0x8000u) << 16;
    if (exponent == 0) {
        float magnitude = (half & 1023u) * 0x1p-24f;
        return bits ? -magnitude : magnitude;
    }
    bits |= ((uint32_t)(half & 0x7fffu) << 13) +
            ((exponent == 0x7c00u ? 224u : 112u) << 23);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

#endif

#ifdef Q8_ISSUE
static void quantize_activations(int blocks)
#else
static void quantize_activations(void)
#endif
{
#ifndef Q8_ISSUE
    const int blocks = BLOCKS;
#endif
    for (int b = 0; b < blocks; ++b) {
        const float *block = &original[b * BLOCK];
        float max_abs = 0;
        for (int c = 0; c < BLOCK; ++c)
            max_abs = fmaxf(max_abs, fabsf(block[c]));
        active_scale[b] = max_abs / 127.0f;
        for (int c = 0; c < BLOCK; ++c) {
            float x = max_abs == 0 ? 0 : block[c] / active_scale[b];
            widened[b][c] = (int16_t)(x + (x < 0 ? -0.5f : 0.5f));
        }
    }
}

#if !defined(Q8_PI_PIPE) && !defined(Q8_ISSUE)
static void repack_tile(int row, int first)
{
    for (int b = 0; b < SLAB; ++b) {
        for (int l = 0; l < LANES; ++l) {
            size_t offset = ((row + l) * BLOCKS + first + b) * DISK_BLOCK_BYTES;
            const uint8_t *disk = &q8_disk_blocks[offset];
            packed_scales[b * LANES + l] = disk[0] | (uint16_t)disk[1] << 8;
            for (int c = 0; c < BLOCK; ++c)
                packed_codes[(b * BLOCK + c) * LANES + l] = disk[2 + c];
        }
    }
}
#endif

static void transfer_input(int first, const uint8_t *codes
#ifdef Q8_PI_PIPE_RESIDENT
                           , bool resident
#endif
                           )
{
#ifdef __mips__
#ifdef Q8_PI_PIPE_RESIDENT
    if (resident) {
        rsp_load_data((void *)codes, TILE_CODES, RESIDENT_WEIGHT_OFFSET);
        return;
    }
#endif
    rsp_load_data(widened[first], PRE_WEIGHT_OFFSET, 0);
    rsp_load_data((void *)codes, TILE_CODES, PRE_WEIGHT_OFFSET);
#else
    for (int b = 0; b < SLAB; ++b) {
        for (int l = 0; l < LANES; ++l) {
            int64_t accumulator = 0;
            for (int c = 0; c < BLOCK; ++c) {
                int signed_code = (codes[(b * BLOCK + c) * LANES + l] ^ 128) - 128;
#ifdef Q8_PI_PIPE_RESIDENT
                const int16_t active = resident ? resident_widened[first + b][c] : widened[first + b][c];
#else
                const int16_t active = widened[first + b][c];
#endif
                accumulator += (int64_t)active * signed_code * 16777216;
            }
            sums[b].high[l] = (uint16_t)((uint64_t)accumulator >> 32);
            sums[b].middle[l] = (uint16_t)((uint64_t)accumulator >> 16);
        }
    }
#endif
}

#if defined(__mips__) && defined(Q8_REDUCE_BREAK)
extern void __rsp_run_async(uint32_t status_flags);
static volatile uint32_t break_flag = SP_WSTATUS_SET_INTR_BREAK;

static bool break_status_ok(uint32_t status, bool interrupt_on_break)
{
    const uint32_t complete = SP_STATUS_HALTED | SP_STATUS_BROKE;
    const uint32_t relevant = complete | SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL |
                              SP_STATUS_INTERRUPT_ON_BREAK;
    uint32_t expected = complete | (interrupt_on_break ? SP_STATUS_INTERRUPT_ON_BREAK : 0);
    return (status & relevant) == expected;
}

/* Both timed arms must call the same body and load the flag the same way. */
#ifndef Q8_PI_PIPE_TILE
static __attribute__((noipa)) void run_pre_rsp(void)
{
    __rsp_run_async(break_flag);
    rsp_wait();
}
#endif
#elif !defined(Q8_PI_PIPE_TILE)
static void run_pre_rsp(void)
{
#ifdef __mips__
    rsp_run();
#endif
}
#endif

static void transfer_output(
#ifdef Q8_PI_PIPE_RESIDENT
                            bool resident
#else
                            void
#endif
                            )
{
#ifdef __mips__
#ifdef Q8_PI_PIPE_RESIDENT
    rsp_read_data(sums, sizeof(sums), resident ? RESIDENT_OUT_OFFSET : PRE_OUT_OFFSET);
#else
    rsp_read_data(sums, sizeof(sums), PRE_OUT_OFFSET);
#endif
#elif defined(Q8_PI_PIPE_RESIDENT)
    (void)resident;
#endif
}

static uint32_t count_read(void)
{
#ifdef __mips__
    uint32_t ticks;
#if defined(Q8_REDUCE_PADDED) || defined(Q8_ISSUE)
    uint32_t raw;
    /* VR4300 can expose different values to an immediate use and a later
     * use of the same Count GPR. Copy it once, after the two delay slots. */
    __asm__ volatile(
        ".set push\n\t.set noreorder\n\tmfc0 %[raw],$9\n\tnop\n\tnop\n\t"
        "or %[ticks],%[raw],$0\n\t.set pop"
        : [raw] "=&r"(raw), [ticks] "=r"(ticks) :: "memory");
#else
    __asm__ volatile("mfc0 %0,$9" : "=r"(ticks) :: "memory");
#endif
    return ticks;
#else
    return 0;
#endif
}

#ifndef Q8_PI_PIPE_TILE_LEAN
static uint32_t split_ticks(uint32_t *last)
{
    uint32_t now = count_read();
    uint32_t elapsed = now - *last;
    *last = now;
    return elapsed;
}
#endif

#if defined(Q8_ISSUE)
#include "q8_issue_bench.inc"
#else
#if !defined(Q8_REDUCE)
typedef struct {
    uint32_t quant, setup_cache, repack, sp_in, run_wait, sp_out, reduce, winner, total;
} band_ticks;

static int run_timed_band(bool runtime_pack, band_ticks *ticks)
{
    int best = 0;
    uint32_t start = count_read();
    uint32_t last = start;
    quantize_activations();
    ticks->quant = split_ticks(&last);
    memset(timed_logits, 0, sizeof(timed_logits));
#ifdef __mips__
    data_cache_hit_writeback(widened, sizeof(widened));
#endif
    ticks->setup_cache = split_ticks(&last);
    int tile = 0;
    for (int row = 0; row < ROWS; row += LANES) {
        for (int first = 0; first < BLOCKS; first += SLAB, ++tile) {
            const uint8_t *codes = &q8_lpv_weights[tile * TILE_CODES];
            const uint16_t *scales = &q8_fp16_scales[tile * TILE_SCALES];
            ticks->setup_cache += split_ticks(&last);
            if (runtime_pack) {
                repack_tile(row, first);
#ifdef __mips__
                data_cache_hit_writeback(packed_codes, sizeof(packed_codes));
#endif
                codes = packed_codes;
                scales = packed_scales;
            }
            uint32_t repack = split_ticks(&last);
            if (runtime_pack)
                ticks->repack += repack;
            else
                ticks->setup_cache += repack;
            transfer_input(first, codes);
            ticks->sp_in += split_ticks(&last);
            run_pre_rsp();
            ticks->run_wait += split_ticks(&last);
            transfer_output();
            ticks->sp_out += split_ticks(&last);
            for (int b = 0; b < SLAB; ++b)
                for (int l = 0; l < LANES; ++l) {
                    float scale = active_scale[first + b] * fp16_scale(scales[b * LANES + l]);
                    timed_logits[row + l] += unpack_sum(b, l) * scale;
                }
            ticks->reduce += split_ticks(&last);
        }
    }
    for (int r = 1; r < ROWS; ++r)
        if (timed_logits[r] > timed_logits[best])
            best = r;
    uint32_t finish = count_read();
    ticks->winner = finish - last;
    ticks->total = finish - start;
    return best;
}
#endif

#ifndef Q8_PI_PIPE
static void check_export(void)
{
    unsigned errors = 0, tile = 0;
    quantize_activations();
#ifdef __mips__
    data_cache_hit_writeback(widened, sizeof(widened));
#endif
    for (int row = 0; row < ROWS; row += LANES) {
        for (int first = 0; first < BLOCKS; first += SLAB, ++tile) {
            const uint8_t *codes = &q8_lpv_weights[tile * TILE_CODES];
            const uint16_t *scales = &q8_fp16_scales[tile * TILE_SCALES];
            repack_tile(row, first);
            errors += memcmp(codes, packed_codes, sizeof(packed_codes)) != 0;
            errors += memcmp(scales, packed_scales, sizeof(packed_scales)) != 0;
            transfer_input(first, codes);
            run_pre_rsp();
#if defined(__mips__) && defined(Q8_REDUCE_BREAK)
            errors += !break_status_ok(*SP_STATUS, break_flag == SP_WSTATUS_SET_INTR_BREAK);
#endif
            transfer_output();
            for (int b = 0; b < SLAB; ++b)
                for (int l = 0; l < LANES; ++l) {
                    errors += fp16_scale(scales[b * LANES + l]) != weight_scale[row + l][first + b];
                    int32_t expected = oracle(row + l, (first + b) * BLOCK);
                    errors += unpack_sum(b, l) != expected;
#ifdef Q8_REDUCE
                    errors += unpack_live_sum(b, l) != expected;
#endif
                    errors += (sums[b].middle[l] & 255u) != 0;
                }
        }
    }
    mismatches += errors;
    REPORT("Q8,EXPORT,tiles=%u,disk_bytes=%u,code_bytes=%u,scale_bytes=%u,sums=%d,errors=%u\n",
           tile, (unsigned)sizeof(q8_disk_blocks), (unsigned)sizeof(q8_lpv_weights),
           (unsigned)sizeof(q8_fp16_scales), ROWS * BLOCKS, errors);
}
#endif

#ifdef Q8_REDUCE
#include "q8_reduce_bench.inc"
#else
static void timed_head_band(void)
{
#ifdef __mips__
    rsp_load(&rsp_wfmt_q8_pre);
#endif
    int reference_best = 0;
    for (int r = 1; r < ROWS; ++r)
        if (reference_logits[r] > reference_logits[reference_best])
            reference_best = r;
    for (unsigned pass = 0; pass < 4; ++pass) {
        bool runtime_pack = (pass == 0 || pass == 3);
        const char *arm = runtime_pack ? "runtime_pack" : "preinterleaved";
        band_ticks t = {0};
        int best = run_timed_band(runtime_pack, &t);
        unsigned errors = best != reference_best;
        for (int r = 0; r < ROWS; ++r)
            errors += timed_logits[r] != reference_logits[r];
        mismatches += errors;
        REPORT("Q8,TIMED_CHECK,arm=%s,pass=%u,calls=%d,logits=%d,winner=%d,errors=%u\n",
               arm, pass, TILES, ROWS, best, errors);
#ifdef __mips__
        REPORT("Q8,COUNT,arm=%s,pass=%u,total=%lu,quant=%lu,setup_cache=%lu,repack_and_wb=%lu,"
               "sp_in=%lu,run_wait=%lu,sp_out=%lu,reduce=%lu,winner=%lu\n",
               arm, pass, (unsigned long)t.total, (unsigned long)t.quant,
               (unsigned long)t.setup_cache, (unsigned long)t.repack, (unsigned long)t.sp_in,
               (unsigned long)t.run_wait, (unsigned long)t.sp_out, (unsigned long)t.reduce,
               (unsigned long)t.winner);
#endif
    }
    check_export();
}
#endif
#endif

#endif

int main(void)
{
#ifdef __mips__
#ifdef Q8_PREINTERLEAVED
    t64_crash_recovery_install();
#if defined(Q8_PACKET_SCOPE)
    t64_status_init("q8_packet_scope", T64_BUILD_SHA);
#elif defined(Q8_PACKET_PATH)
    t64_status_init("q8_packet_path", T64_BUILD_SHA);
#elif defined(Q8_PACKET_RETRY)
    t64_status_init("q8_packet_retry", T64_BUILD_SHA);
#elif defined(Q8_PACKET_FIXED)
    t64_status_init("q8_packet_fixed", T64_BUILD_SHA);
#elif defined(Q8_FULL_PACKET)
    t64_status_init("q8_full_packet", T64_BUILD_SHA);
#elif defined(Q8_PI_PIPE_RESIDENT) && defined(Q8_PI_PIPE_FULL_HEAD)
    t64_status_init("q8_pi_full_resident", T64_BUILD_SHA);
#elif defined(Q8_PI_PIPE_RESIDENT)
    t64_status_init("q8_pi_resident", T64_BUILD_SHA);
#elif defined(Q8_PI_PIPE_SD_MIXED)
    t64_status_init("q8_pi_sd_mixed", T64_BUILD_SHA);
#elif defined(Q8_PI_PIPE_FULL_HEAD)
    t64_status_init("q8_pi_full_head", T64_BUILD_SHA);
#elif defined(Q8_PI_PIPE_TILE)
    t64_status_init("q8_pi_tile", T64_BUILD_SHA);
#elif defined(Q8_PI_PIPE_PERIOD)
    t64_status_init("q8_pi_period", T64_BUILD_SHA);
#elif defined(Q8_PI_PIPE_CHECKPOINT)
    t64_status_init("q8_pi_checkpoint", T64_BUILD_SHA);
#elif defined(Q8_PI_PIPE_DENSE)
    t64_status_init("q8_pi_dense_c", T64_BUILD_SHA);
#elif defined(Q8_PI_PIPE_TUNED)
    t64_status_init("q8_pi_pipe_c", T64_BUILD_SHA);
#elif defined(Q8_PI_PIPE)
    t64_status_init("q8_pi_pipe", T64_BUILD_SHA);
#elif defined(Q8_PACKET)
    t64_status_init("q8_packet", T64_BUILD_SHA);
#elif defined(Q8_ISSUE)
    t64_status_init("q8_issue", T64_BUILD_SHA);
#elif defined(Q8_REDUCE)
    t64_status_init("q8_reducer", T64_BUILD_SHA);
#else
    t64_status_init("q8_head_band", T64_BUILD_SHA);
#endif
    debug_init_usblog();
#endif
    debug_init_emulog();
    rsp_init();
#if !defined(Q8_ISSUE) && !defined(Q8_FULL_PACKET)
    rsp_load(&rsp_wfmt_q8_block);
#endif
#endif
#ifdef Q8_FULL_PACKET
    fill_band();
#elif !defined(Q8_ISSUE)
    signed_block();
    head_band();
#endif
#ifdef Q8_PREINTERLEAVED
#ifdef __mips__
    t64_status_update(&(t64_status_data){.phase = "Q8 band"});
#endif
#ifdef Q8_ISSUE
    issue_bench();
#else
    timed_head_band();
#endif
#ifdef __mips__
    t64_status_update(&(t64_status_data){
        .phase = "Done", .verification = mismatches == 0 ? "PASS" : "FAIL",
    });
#endif
#endif
    REPORT("Q8,END,pass=%d,errors=%u\n", mismatches == 0, mismatches);
#ifdef __mips__
    for (;;) {
#ifdef Q8_PREINTERLEAVED
        sc64aux_poll();
#endif
        wait_ms(10);
    }
#else
    return mismatches != 0 ? EXIT_FAILURE : EXIT_SUCCESS;
#endif
}
