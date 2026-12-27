/* Opt-in arithmetic fixture for the signed Q8 RSP weight-format kernel. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __mips__
#include <libdragon.h>
DEFINE_RSP_UCODE(rsp_wfmt_q8_block);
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

static _Alignas(16) dmem_input input;
static _Alignas(16) dmem_sums sums[SLAB];
static int8_t weights[ROWS][COLS];
static int8_t active[COLS];
static float original[COLS];
static float active_scale[BLOCKS], weight_scale[ROWS][BLOCKS];
static float q8_logits[ROWS], reference_logits[ROWS], float_logits[ROWS];
static unsigned mismatches;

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

static int32_t signed_sum(int block, int lane)
{
    int32_t high = sums[block].high[lane];
    if (high >= 32768)
        high -= 65536;
    uint16_t middle = sums[block].middle[lane];
    mismatches += (middle & 255u) != 0;
    return high * 256 + middle / 256;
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
        REPORT("Q8,BLOCK,lane=%d,sum=%ld,expected=%ld\n",
               l, (long)actual, (long)expected);
    }
    REPORT("Q8,BLOCK_END,calls=1,errors=%u\n", mismatches);
}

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

int main(void)
{
#ifdef __mips__
    debug_init_emulog();
    rsp_init();
    rsp_load(&rsp_wfmt_q8_block);
#endif
    signed_block();
    head_band();
    REPORT("Q8,END,pass=%d,errors=%u\n", mismatches == 0, mismatches);
#ifdef __mips__
    for (;;)
        wait_ms(10);
#else
    return mismatches != 0 ? EXIT_FAILURE : EXIT_SUCCESS;
#endif
}
