#include "q8_matrix_guest.h"

#include <libdragon.h>
#include <math.h>
#include <string.h>

#include "matrix.h"
#include "q8_band.h"
#ifdef TB_MODEL_RSP_Q8_PIECES
#include "q8_plain_rsp.h"
#ifdef TB_Q8_PIPELINE
#include "../tinybrain/sd_reader.h"
#ifdef TB_INCREMENTAL_REPLY
extern void tb_reply_draw_during_io(void);
#endif
#endif
#endif

enum { MAX_POSITIONS = 32, MAX_BLOCKS = 12, MAX_QUARTETS = 6, MATRIX_CONFIG = 0xfe0 };
extern const uint8_t rsp_q8_matrix_text_start[], rsp_q8_matrix_text_end[];

static _Alignas(16) struct matrix_input activation[MAX_POSITIONS * MAX_QUARTETS];
static _Alignas(16) int32_t result[MAX_POSITIONS * MAX_BLOCKS][T64_Q8_BAND_ROWS];
static bool loaded;
static struct {
    uint64_t prepare, setup, start, wait, convert;
#ifdef TB_MODEL_RSP_Q8_PIECES
    uint64_t prime, ahead;
#endif
    unsigned launches;
} measure;

#ifdef TB_Q8_PIPELINE
struct matrix_decode_work {
    int32_t (*raw)[T64_Q8_BAND_ROWS];
    float *const *output;
    const float *scale;
    unsigned base, rows, positions;
};

static void convert_block(void *context)
{
    const struct matrix_decode_work *block = context;
    const uint64_t start = get_ticks();
    for (unsigned t = 0; t < block->positions; ++t) {
        const int32_t *raw = block->raw[matrix_index(block->positions, t, 1, 0)];
        float *out = block->output[t] + block->base;
        if (block->rows == T64_Q8_BAND_ROWS)
            matrix_decode64(out, raw, block->scale[t]);
        else
            for (unsigned r = 0; r < block->rows; ++r)
                out[r] = (float)raw[r] * block->scale[t];
    }
    measure.convert += get_ticks() - start;
}
#endif

#ifdef TB_Q8_ICACHE_LAYOUT
/* Put the hot launch loop in index zero, apart from the mapped PI reader
 * and the LIST refill path in the guest's default text. */
__attribute__((section(".text.q8_matrix_hot"), aligned(16384)))
#endif
int t64_q8_matrix_project(const uint8_t *weights, unsigned rows, unsigned cols,
                          unsigned weight_shift, unsigned alpha_limit, unsigned positions,
                          const float *const *input, float *const *output
#ifdef TB_MODEL_Q8_REUSE
                          , const struct t64_q8_band_input *const *prepared
#endif
#ifdef TB_MODEL_RSP_Q8_PIECES
                          , int (*publish)(void *, unsigned
#ifdef TB_Q8_ASYNC_EXTRAS
                                           , bool
#endif
                                           ), void *stream
#endif
#ifdef TB_GATE_UP_PREFETCH
                          , int (*publish_next)(void)
#endif
                          )
{
    const unsigned blocks = (rows + T64_Q8_BAND_ROWS - 1) / T64_Q8_BAND_ROWS;
    const unsigned quartets = cols / 128;
    if (!blocks || blocks > MAX_BLOCKS || !quartets || quartets > MAX_QUARTETS ||
        cols % 128 || !positions || positions > MAX_POSITIONS || (uintptr_t)weights % 16)
        return -1;

    uint64_t begin = get_ticks();
    struct matrix_input *packet = activation;
    bool packed_hit = false;
    float scale[MAX_POSITIONS];
    for (unsigned t = 0; t < positions; ++t) {
        struct t64_q8_band_input scratch;
        const struct t64_q8_band_input *q = &scratch;
#ifdef TB_MODEL_Q8_REUSE
        if (prepared[t])
            q = prepared[t];
        else
#endif
            t64_q8_band_prepare(&scratch, input[t], cols, alpha_limit);
        scale[t] = ldexpf(1.0f, 24 - (int)weight_shift - q->alpha_shift);
        if (packed_hit) continue;
        for (unsigned g = 0; g < quartets; ++g) {
            struct matrix_input *dest = &packet[matrix_index(positions, t, quartets, g)];
            memcpy(dest->code, q->quantized.codes + g * 4, sizeof dest->code);
            memcpy(dest->alpha, q->alpha + g * 4, sizeof dest->alpha);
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
    if (!packed_hit)
        data_cache_hit_writeback(packet, positions * quartets * sizeof packet[0]);
#ifdef TB_MODEL_RSP_Q8_PIECES
    const unsigned block_bytes = quartets * 8704u;
    uint64_t prime = get_ticks();
    if (publish(stream, block_bytes
#ifdef TB_Q8_ASYNC_EXTRAS
                , true
#endif
                )) return -1;
    measure.prime += get_ticks() - prime;
    measure.prepare += setup - begin;
    measure.setup += prime - setup;

#ifdef TB_Q8_PIPELINE
    struct matrix_decode_work previous;
#endif
    for (unsigned b = 0; b < blocks; ++b) {
        const unsigned base = b * T64_Q8_BAND_ROWS;
        const unsigned left = rows - base;
        const unsigned n = left < T64_Q8_BAND_ROWS ? left : T64_Q8_BAND_ROWS;
#ifdef TB_Q8_ASYNC_EXTRAS
        if (b) {
#ifdef TB_Q8_REQUIRED_TIMING
            tb_sd_required_block(true);
#endif
            const int required = publish(stream, (b + 1) * block_bytes, true);
#ifdef TB_Q8_REQUIRED_TIMING
            tb_sd_required_block(false);
#endif
            if (required) return -1;
        }
#endif
        uint64_t command_start = get_ticks();
        int32_t (*raw)[T64_Q8_BAND_ROWS] = result;
#ifdef TB_Q8_PIPELINE
        raw += (b & 1u) * MAX_POSITIONS;
#endif
        data_cache_hit_invalidate(raw, positions * sizeof raw[0]);
        const uint8_t *block_weights = weights + b * block_bytes;
#ifdef TB_Q8_LANDINGS
        if (weights == tb_sd_landing(0))
            block_weights =
#ifdef TB_Q8_CROSS_CHAIN
                tb_sd_matrix_landing(b);
#else
                tb_sd_landing(b);
#endif
#endif
        _Alignas(16) struct matrix_command command = matrix_command(
            PhysicalAddr(block_weights), PhysicalAddr(packet),
            PhysicalAddr(raw), n, cols / 32, positions);
        data_cache_hit_writeback(&command, sizeof command);
        rsp_load_data(&command, sizeof command, MATRIX_CONFIG);
        uint64_t start = get_ticks();
        t64_q8_rsp_start();
        uint64_t ahead = get_ticks();
#ifdef TB_Q8_PIPELINE
        const uint64_t converted = measure.convert;
        if (b)
            tb_sd_set_pi_work(convert_block, &previous);
#ifdef TB_INCREMENTAL_REPLY
        tb_reply_draw_during_io();
#endif
#endif
        /* The callback appends sectors strictly after the landed block.
         * This one-block RSP command cannot prefetch the next block. */
        int io = b + 1 < blocks ? publish(stream, (b + 2) * block_bytes
#ifdef TB_Q8_ASYNC_EXTRAS
                                          , false
#endif
                                          ) : 0;
#ifdef TB_GATE_UP_PREFETCH
        if (b + 1 == blocks && blocks > 1 && publish_next
#ifdef TB_Q8_LANDINGS
            && (weights != tb_sd_landing(0) || b % TB_Q8_LANDINGS != 0)
#endif
            )
            io = publish_next();
#endif
#ifdef TB_Q8_PIPELINE
        tb_sd_run_pi_work();
#endif
#ifdef TB_Q8_SERVICE_RSP
        const bool next_block = b + 1 < blocks;
        const bool next_project = !next_block && publish_next && blocks > 1 &&
                                  (weights != tb_sd_landing(0) || b % TB_Q8_LANDINGS != 0);
        if (!io && (next_block || next_project)) {
            const uint64_t deadline = get_ticks() + TICKS_FROM_MS(250);
            while (!io && !(*SP_STATUS & SP_STATUS_HALTED) && get_ticks() < deadline) {
                /* Give SD time to advance between readiness reads. */
                for (unsigned poll = 0; poll < 32 && !(*SP_STATUS & SP_STATUS_HALTED); ++poll)
                    MEMORY_BARRIER();
                if (!(*SP_STATUS & SP_STATUS_HALTED))
                    io = next_block ? publish(stream, (b + 2) * block_bytes, false) : publish_next();
            }
        }
#endif
        uint64_t wait = get_ticks();
        if (!t64_q8_rsp_wait() || io < 0) return -1;
        uint64_t convert = get_ticks();
#ifdef TB_Q8_PIPELINE
        const uint64_t convert_ahead = measure.convert - converted;
        previous = (struct matrix_decode_work){raw, output, scale, base, n, positions};
        if (b + 1 == blocks)
            convert_block(&previous);
#else
        for (unsigned t = 0; t < positions; ++t) {
            const int32_t *raw = result[matrix_index(positions, t, 1, 0)];
            if (n == T64_Q8_BAND_ROWS)
                matrix_decode64(output[t] + base, raw, scale[t]);
            else
                for (unsigned r = 0; r < n; ++r)
                    output[t][base + r] = (float)raw[r] * scale[t];
        }
        measure.convert += get_ticks() - convert;
#endif
        measure.setup += start - command_start;
        measure.start += ahead - start;
        measure.ahead += wait - ahead;
#ifdef TB_Q8_PIPELINE
        measure.ahead -= convert_ahead;
#endif
        measure.wait += convert - wait;
        ++measure.launches;
    }
#else
    data_cache_hit_invalidate(result, positions * blocks * sizeof result[0]);
    _Alignas(16) struct matrix_command command = matrix_command(
        PhysicalAddr(weights), PhysicalAddr(packet), PhysicalAddr(result), rows, cols / 32, positions);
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
#endif
    return 0;
}

#ifdef TB_MODEL_RSP_Q8_PIECES
uint64_t t64_q8_matrix_prepare_ticks(void)
{
    return measure.prepare;
}
#endif

void t64_q8_matrix_report(unsigned token)
{
    debugf("TB_Q8_MATRIX,%u,launches=%u,prepare=%llu,setup=%llu,start=%llu,wait=%llu,convert=%llu\n",
           token, measure.launches, (unsigned long long)measure.prepare,
           (unsigned long long)measure.setup, (unsigned long long)measure.start,
           (unsigned long long)measure.wait, (unsigned long long)measure.convert);
#ifdef TB_MODEL_RSP_Q8_PIECES
    debugf("TB_Q8_PIECE,%u,prime=%llu,ahead=%llu\n", token,
           (unsigned long long)measure.prime, (unsigned long long)measure.ahead);
#endif
    memset(&measure, 0, sizeof measure);
}

void t64_q8_matrix_forget(void)
{
    loaded = 0;
}
