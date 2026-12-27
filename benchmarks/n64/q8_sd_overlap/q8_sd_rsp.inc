/* 64 output rows, eight rows and eight K blocks per existing LPV tile. */
enum {
    RSP_ROWS = 64, RSP_LANES = 8, RSP_K = 32, RSP_GROUPS = 8,
    RSP_GATE_BLOCKS = 24, RSP_DOWN_BLOCKS = 16,
    RSP_CODE_BYTES = RSP_GROUPS * RSP_K * RSP_LANES, RSP_ACT_BYTES = 512,
    RSP_BLOCK_BYTES = RSP_K + 2,
};
_Static_assert(GATE_BYTES == RSP_ROWS * RSP_GATE_BLOCKS * RSP_BLOCK_BYTES &&
               DOWN_BYTES == RSP_ROWS * RSP_DOWN_BLOCKS * RSP_BLOCK_BYTES,
               "SD band byte layout must exactly cover its LPV codes and scale plane");
_Static_assert(GATE_BYTES % 16 == 0 && DOWN_BYTES % 16 == 0,
               "cache invalidation must stay within a single delivered band");

static _Alignas(16) int16_t rsp_activation[RSP_GATE_BLOCKS][RSP_K];
static float rsp_activation_scale[RSP_GATE_BLOCKS];
#ifdef SDOV_GATED
static const int16_t (*rsp_codes)[RSP_K] = rsp_activation;
static const float *rsp_scales = rsp_activation_scale;
#else
#define rsp_codes rsp_activation
#define rsp_scales rsp_activation_scale
#endif
static _Alignas(16) struct {
    int16_t high[RSP_LANES];
    uint16_t middle[RSP_LANES];
} rsp_sums[RSP_GROUPS];

static unsigned rsp_blocks(unsigned band)
{
    return band < GATE_BANDS ? RSP_GATE_BLOCKS : RSP_DOWN_BLOCKS;
}

#ifdef __mips__
DEFINE_RSP_UCODE(rsp_wfmt_q8_pre);
extern void __rsp_run_async(uint32_t status_flags);
#ifdef SDOV_CHAIN_RESIDENT
DEFINE_RSP_UCODE(rsp_q8_resident);
#endif
#endif

#ifdef SDOV_CHAIN_RESIDENT
enum {
    RSP_CHAIN_BASE_BYTES = 1536, RSP_CHAIN_DOWN_BYTES = 1024,
    RSP_CHAIN_DMEM_CODES = 1536, RSP_CHAIN_DMEM_SUMS = 3584,
};
_Static_assert(sizeof(rsp_activation) == RSP_CHAIN_BASE_BYTES &&
               RSP_DOWN_BLOCKS * sizeof(rsp_activation[0]) == RSP_CHAIN_DOWN_BYTES &&
               RSP_CHAIN_DMEM_CODES + RSP_CODE_BYTES == RSP_CHAIN_DMEM_SUMS &&
               RSP_CHAIN_DMEM_SUMS + sizeof(rsp_sums) == 3840,
               "match the existing resident DMEM contract");
static bool rsp_chain_resident;
#ifndef __mips__
static int16_t rsp_chain_shadow[RSP_GATE_BLOCKS][RSP_K];
#endif

static void rsp_chain_select_kernel(bool resident)
{
    rsp_chain_resident = resident;
#ifdef __mips__
    rsp_load(resident ? &rsp_q8_resident : &rsp_wfmt_q8_pre);
#else
    memset(rsp_chain_shadow, 0, sizeof(rsp_chain_shadow));
#endif
}

static void rsp_chain_preload(unsigned bytes)
{
#ifdef __mips__
    rsp_load_data((void *)rsp_codes, bytes, 0);
#else
    memcpy(rsp_chain_shadow, rsp_codes, bytes);
#endif
}
#endif

static void prepare_rsp_consumer(void)
{
    for (unsigned b = 0; b < RSP_GATE_BLOCKS; ++b) {
        rsp_activation_scale[b] = (73 + b) / 2048.0f;
        for (unsigned k = 0; k < RSP_K; ++k)
            rsp_activation[b][k] = (int)((b * 97 + k * 13 + 181) & 255u) - 128;
    }
#ifdef __mips__
    data_cache_hit_writeback(rsp_activation, sizeof(rsp_activation));
    rsp_init();
#ifndef SDOV_RSP_RESIDENT
    rsp_load(&rsp_wfmt_q8_pre);
#endif
#endif
}

#ifdef __mips__
static inline void rsp_start_tile(unsigned first, const uint8_t *codes)
{
#ifdef SDOV_CHAIN_RESIDENT
    if (rsp_chain_resident) {
        rsp_load_data((void *)codes, RSP_CODE_BYTES, RSP_CHAIN_DMEM_CODES);
        *SP_PC = first;
        MEMORY_BARRIER();
        *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                     SP_WSTATUS_CLEAR_INTR_BREAK;
        return;
    }
#endif
    rsp_load_data((void *)rsp_codes[first], RSP_ACT_BYTES, 0);
    rsp_load_data((void *)codes, RSP_CODE_BYTES, 512);
    __rsp_run_async(SP_WSTATUS_CLEAR_INTR_BREAK);
}

static inline bool rsp_read_tile(void)
{
    rsp_wait();
#ifdef SDOV_CHAIN_RESIDENT
    rsp_read_data(rsp_sums, sizeof(rsp_sums), rsp_chain_resident ? RSP_CHAIN_DMEM_SUMS : 2560);
#else
    rsp_read_data(rsp_sums, sizeof(rsp_sums), 2560);
#endif
    const uint32_t good = SP_STATUS_HALTED | SP_STATUS_BROKE;
    const uint32_t mask = good | SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL |
                          SP_STATUS_INTERRUPT_ON_BREAK;
    return (*SP_STATUS & mask) == good;
}
#endif

static bool rsp_consume_tile(unsigned first, const uint8_t *codes)
{
#ifdef __mips__
    rsp_start_tile(first, codes);
    return rsp_read_tile();
#else
    const int16_t (*active)[RSP_K] = rsp_codes;
#ifdef SDOV_CHAIN_RESIDENT
    if (rsp_chain_resident)
        active = rsp_chain_shadow;
#endif
    for (unsigned b = 0; b < RSP_GROUPS; ++b) {
        for (unsigned l = 0; l < RSP_LANES; ++l) {
            int64_t acc = 0;
            for (unsigned k = 0; k < RSP_K; ++k) {
                int code = (codes[(b * RSP_K + k) * RSP_LANES + l] ^ 128) - 128;
                acc += (int64_t)active[first + b][k] * code * 16777216;
            }
            uint32_t high = (uint64_t)acc >> 32;
            rsp_sums[b].high[l] = (int)(high & 0x7fff) - (int)(high & 0x8000);
            rsp_sums[b].middle[l] = (uint64_t)acc >> 16;
        }
    }
    return true;
#endif
}

#ifdef SDOV_CHAIN_TILE
typedef struct {
    unsigned launches, reads, early, fills, drains;
} rsp_tile_counts;

static bool rsp_tile_overlap;
static rsp_tile_counts rsp_tiles;

#ifdef SDOV_CHAIN_PROBE
enum { CHAIN_PROBE_GATE_TILE = 12, CHAIN_PROBE_DOWN_TILE = 6 };
static bool chain_probe_active;
static unsigned chain_probe_smoke_gate, chain_probe_smoke_down;

static bool chain_probe_checkpoint(unsigned tile);

static bool chain_probe_count_smoke(unsigned tile)
{
    chain_probe_smoke_gate += tile == CHAIN_PROBE_GATE_TILE;
    chain_probe_smoke_down += tile == CHAIN_PROBE_DOWN_TILE;
    return tile == CHAIN_PROBE_GATE_TILE || tile == CHAIN_PROBE_DOWN_TILE;
}

#ifndef __mips__
static bool chain_probe_checkpoint(unsigned tile)
{
    return chain_probe_count_smoke(tile);
}
#endif
#endif

#ifndef __mips__
/* Keep the host's pending inputs separate from the completed sums, like DMEM. */
static unsigned rsp_pending_first;
static const uint8_t *rsp_pending_codes;
#endif

static inline void rsp_tile_launch(unsigned first, const uint8_t *codes)
{
#ifdef __mips__
    rsp_start_tile(first, codes);
#else
    rsp_pending_first = first;
    rsp_pending_codes = codes;
#endif
}

static inline bool rsp_tile_collect(void)
{
#ifdef __mips__
    return rsp_read_tile();
#else
    return rsp_consume_tile(rsp_pending_first, rsp_pending_codes);
#endif
}

static bool rsp_tile_complete(unsigned bands, unsigned calls, bool overlap)
{
    return rsp_tiles.launches == calls && rsp_tiles.reads == calls &&
           rsp_tiles.fills == bands && rsp_tiles.drains == bands &&
           rsp_tiles.early == (overlap ? calls - bands : 0);
}
#endif

#ifdef SDOV_RSP_RESIDENT
#include "q8_sd_rsp_resident.inc"
#endif

static float rsp_mapped_scale(const uint8_t *bytes)
{
    /* Forcing exponent 9 and clearing the sign keeps every scale finite and
     * positive while retaining the ten fraction bits from the source. */
    uint32_t raw = (unsigned)bytes[0] << 8 | bytes[1];
    uint32_t bits = ((0x2400u | (raw & 1023u)) << 13) + 0x38000000u;
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    return scale;
}

static unsigned rsp_winner(const float logits[RSP_ROWS])
{
    unsigned winner = 0;
    for (unsigned row = 1; row < RSP_ROWS; ++row)
        if (logits[row] > logits[winner])
            winner = row;
    return winner;
}

/* One band is delivered by PI before this runs. DMEM uses the same 0/512/2560
 * offsets as the existing polling-only reducer and gets a direct code DMA. */
static __attribute__((noinline)) int rsp_consume(const uint8_t *band, unsigned blocks,
                                                 float logits[RSP_ROWS])
{
    const uint8_t *scales = band + RSP_ROWS * blocks * RSP_K;
    unsigned tile = 0;
    for (unsigned row = 0; row < RSP_ROWS; row += RSP_LANES) {
        float live[RSP_LANES] = {0};
        for (unsigned first = 0; first < blocks; first += RSP_GROUPS, ++tile) {
#ifdef SDOV_RSP_RESIDENT
            if (!rsp_selected_tile(first, band + tile * RSP_CODE_BYTES))
#else
            if (!rsp_consume_tile(first, band + tile * RSP_CODE_BYTES))
#endif
                return -1;
            for (unsigned b = 0; b < RSP_GROUPS; ++b) {
                const uint8_t *weight = scales + 2 * RSP_LANES * (tile * RSP_GROUPS + b);
                float xs = rsp_activation_scale[first + b];
                for (unsigned l = 0; l < RSP_LANES; ++l) {
                    int32_t dot = (int32_t)rsp_sums[b].high[l] * 256 +
                                  (rsp_sums[b].middle[l] >> 8);
                    live[l] += dot * (xs * rsp_mapped_scale(weight + 2 * l));
                }
            }
        }
        memcpy(logits + row, live, sizeof(live));
    }
    return rsp_winner(logits);
}

#ifdef SDOV_RSP_LIVE
#include "q8_sd_rsp_live.inc"

static unsigned rsp_live_check_scales(void)
{
    unsigned bad = 0;
    for (unsigned raw = 0; raw < 65536; ++raw) {
        _Alignas(2) uint8_t bytes[2] = {raw >> 8, raw & 255};
        float got = rsp_live_mapped_scale(bytes);
        float expected = (1024u + raw % 1024u) / 65536.0f;
        bad += memcmp(&got, &expected, sizeof(got)) != 0;
    }
    return bad;
}
#elif defined(SDOV_RSP_CACHE)
#include "q8_sd_rsp_cache.inc"
#endif

#ifdef SDOV_CROSS
typedef struct {
    unsigned dot_zero, dot_pow2, weight_pow2, mul_zero, mul_pow2;
    unsigned term_zero, term_pow2, acc_zero, logit_zero;
} rsp_cross_stats;

static bool rsp_normal_power_two(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits &= 0x7fffffffu;
    return bits >= 0x00800000u && bits < 0x7f800000u && !(bits & 0x007fffffu);
}
#endif

/* Independent round-to-FP32 scalar evaluation in logical row/K order. */
#ifdef SDOV_CROSS
static unsigned rsp_compare_count(const uint8_t *band, unsigned blocks,
                                  const float logits[RSP_ROWS], int winner, bool smoke,
                                  const int16_t input[][RSP_K], const float *input_scales,
                                  rsp_cross_stats *stats)
#else
static unsigned rsp_compare_input(const uint8_t *band, unsigned blocks,
                                  const float logits[RSP_ROWS], int winner, bool smoke,
                                  const int16_t input[][RSP_K], const float *input_scales)
#endif
{
    float expected[RSP_ROWS];
    const uint8_t *scales = band + RSP_ROWS * blocks * RSP_K;
    unsigned bad = 0;
    for (unsigned row = 0; row < RSP_ROWS; ++row) {
        float result = 0;
        for (unsigned block = 0; block < blocks; ++block) {
            unsigned lane = row % RSP_LANES;
            unsigned group = block % RSP_GROUPS;
            unsigned tile = (row / RSP_LANES) * (blocks / RSP_GROUPS) + block / RSP_GROUPS;
            unsigned weight = tile * RSP_CODE_BYTES + group * RSP_K * RSP_LANES + lane;
            int32_t dot = 0;
            for (unsigned k = 0; k < RSP_K; ++k) {
                int code = band[weight + k * RSP_LANES];
                dot += input[block][k] * (code < 128 ? code : code - 256);
            }
            unsigned i = 2 * ((tile * RSP_GROUPS + group) * RSP_LANES + lane);
            float scale = (1024u + 256u * (scales[i] & 3u) + scales[i + 1]) / 65536.0f;
            float mul = input_scales[block] * scale;
            float term = dot * mul;
            result += term;
#ifdef SDOV_CROSS
            if (stats) {
                stats->dot_zero += dot == 0;
                stats->dot_pow2 += rsp_normal_power_two((float)dot);
                stats->weight_pow2 += rsp_normal_power_two(scale);
                stats->mul_zero += mul == 0.0f;
                stats->mul_pow2 += rsp_normal_power_two(mul);
                stats->term_zero += term == 0.0f;
                stats->term_pow2 += rsp_normal_power_two(term);
                stats->acc_zero += result == 0.0f;
            }
#endif
        }
        expected[row] = result;
#ifdef SDOV_CROSS
        if (stats)
            stats->logit_zero += result == 0.0f;
        if (!logits)
            continue;
#endif
        if (memcmp(&result, logits + row, sizeof(result)) != 0) {
#ifdef __mips__
            static unsigned examples;
            if (smoke && examples < 8) {
                uint32_t a, b;
                memcpy(&a, logits + row, sizeof(a));
                memcpy(&b, &result, sizeof(b));
                debugf("SDOV,RSP_DIFF,row=%u,got=0x%08lx,expected=0x%08lx\n",
                       row, (unsigned long)a, (unsigned long)b);
                ++examples;
            }
#else
            (void)smoke;
#endif
            ++bad;
        }
    }
#ifdef SDOV_CROSS
    if (!logits)
        return bad;
#endif
    return bad + (winner != (int)rsp_winner(expected));
}

#ifdef SDOV_CROSS
static unsigned rsp_compare_input(const uint8_t *band, unsigned blocks,
                                  const float logits[RSP_ROWS], int winner, bool smoke,
                                  const int16_t input[][RSP_K], const float *input_scales)
{
    return rsp_compare_count(band, blocks, logits, winner, smoke, input, input_scales, NULL);
}
#endif

static unsigned rsp_compare(const uint8_t *band, unsigned blocks,
                            const float logits[RSP_ROWS], int winner, bool smoke)
{
    return rsp_compare_input(band, blocks, logits, winner, smoke,
                             rsp_activation, rsp_activation_scale);
}

#ifdef SDOV_RSP_CACHE
static unsigned rsp_smoke(int (*reduce)(const uint8_t *, unsigned, float *))
#else
static unsigned rsp_smoke(void)
#endif
{
    static _Alignas(16) uint8_t data[GATE_BYTES + 32];
    uint8_t *band = data + 16;
    float logits[RSP_ROWS];
    uint32_t seed = 0xda67ac51u;
    unsigned errors = 0;
#ifdef SDOV_RSP_LIVE
    unsigned live_errors = rsp_live_check_scales();
#endif
    for (unsigned b = 0; b < BANDS; ++b) {
        unsigned bytes = band_size(b);
        set_guards(band, bytes);
        for (unsigned i = 0; i < bytes; ++i) {
            seed = next_payload(seed);
            band[i] = seed >> 24;
        }
        /* Guaranteed signed extremes and a zero-code tile. */
        band[0] = 0x80;
        band[1] = 0x7f;
        if (b == 0)
            memset(band + RSP_CODE_BYTES, 0, RSP_CODE_BYTES);
#ifdef __mips__
        /* The synthetic producer uses the CPU cache. The measured producer
         * is PI DMA into RDRAM and instead invalidates the CPU alias. */
        data_cache_hit_writeback(band, bytes);
#endif
        unsigned blocks = rsp_blocks(b);
#ifdef SDOV_RSP_CACHE
        int winner = reduce(band, blocks, logits);
#else
        int winner = rsp_consume(band, blocks, logits);
#endif
        errors += (winner < 0 ? 1 : rsp_compare(band, blocks, logits, winner, true)) +
                  guard_errors(band, bytes);
#ifdef SDOV_RSP_LIVE
        float live_logits[RSP_ROWS];
        int live_winner = rsp_consume_live(band, blocks, live_logits);
        if (live_winner < 0) {
            ++live_errors;
        } else {
            live_errors += rsp_compare(band, blocks, live_logits, live_winner, true);
            if (winner >= 0) {
                live_errors += winner != live_winner;
                live_errors += memcmp(logits, live_logits, sizeof(logits)) != 0;
            }
        }
        live_errors += guard_errors(band, bytes);
#endif

#ifdef __mips__
        if (b == 0) {
            unsigned bad = 0;
            for (unsigned tile = 0; tile < 24; ++tile) {
                const uint8_t *codes = band + tile * RSP_CODE_BYTES;
                unsigned first = tile % 3 * RSP_GROUPS;
#ifdef SDOV_RSP_RESIDENT
                if (!rsp_selected_tile(first, codes)) {
#else
                if (!rsp_consume_tile(first, codes)) {
#endif
                    ++bad;
                    break;
                }
                for (unsigned group = 0; group < RSP_GROUPS; ++group) {
                    for (unsigned lane = 0; lane < RSP_LANES; ++lane) {
                        int32_t dot = 0;
                        for (unsigned k = 0; k < RSP_K; ++k) {
                            int code = codes[(group * RSP_K + k) * RSP_LANES + lane];
                            dot += rsp_activation[first + group][k] * (code < 128 ? code : code - 256);
                        }
                        int32_t got = (int32_t)rsp_sums[group].high[lane] * 256 +
                                      (rsp_sums[group].middle[lane] >> 8);
                        bad += dot != got;
                    }
                }
            }
            debugf("SDOV,RSP_RAW,dots=1536,errors=%u\n", bad);
            errors += bad;
        }
#endif
    }
#ifdef SDOV_RSP_LIVE
#ifdef __mips__
    debugf("SDOV,RSP_LIVE_SMOKE,bands=28,logits=1792,scales=65536,errors=%u\n", live_errors);
#else
    printf("SDOV,RSP_LIVE_SMOKE,bands=28,logits=1792,scales=65536,errors=%u\n", live_errors);
#endif
    errors += live_errors;
#endif
    return errors;
}

#ifdef SDOV_RSP_CACHE
static unsigned rsp_cache_suite(void)
{
    unsigned stack = rsp_smoke(rsp_consume);
    unsigned alias = rsp_smoke(rsp_consume_alias);
    unsigned clear = rsp_smoke(rsp_consume_clear);
#ifdef __mips__
    debugf("SDOV,RSP_CACHE_SMOKE,bands=28,logits=1792,stack_bad=%u,alias_bad=%u,clear_bad=%u\n",
           stack, alias, clear);
#else
    printf("SDOV,RSP_CACHE_SMOKE,bands=28,logits=1792,stack_bad=%u,alias_bad=%u,clear_bad=%u\n",
           stack, alias, clear);
#endif
    return stack + alias + clear;
}
#endif

#ifdef SDOV_RSP_RESIDENT
static unsigned rsp_resident_suite(void)
{
    rsp_select_kernel(false);
    unsigned base = rsp_smoke();
    rsp_select_kernel(true);
    rsp_resident_upload();
    unsigned resident = rsp_smoke();
    unsigned reset = rsp_resident_reset_smoke();
#ifdef __mips__
    debugf("SDOV,RSP_RESIDENT_SMOKE,bands=28,logits=1792,calls=576,reset_calls=8,"
           "base_bad=%u,resident_bad=%u,reset_bad=%u\n", base, resident, reset);
#else
    printf("SDOV,RSP_RESIDENT_SMOKE,bands=28,logits=1792,calls=576,reset_calls=8,"
           "base_bad=%u,resident_bad=%u,reset_bad=%u\n", base, resident, reset);
#endif
    return base + resident + reset;
}
#endif
