/* Exact v6 expert activation and the .6 prepared Q8 input convention. */
#include "../tinybrain/q8_head_dot.h"

enum { GATED_ROWS = RSP_DOWN_BLOCKS * RSP_K, GATED_UP_BAND = GATE_BANDS / 2 };
_Static_assert(GATED_ROWS == GATED_UP_BAND * RSP_ROWS, "a complete gated expert");

typedef struct {
    _Alignas(16) int16_t codes[RSP_DOWN_BLOCKS][RSP_K];
    float scales[RSP_DOWN_BLOCKS], intermediate[GATED_ROWS];
} rsp_gated_input;

#if defined(SDOV_PLACE) || defined(SDOV_ORDER) || defined(SDOV_GATED_LOOK)
enum { PLACE_COLOR_BYTES = 8192, PLACE_COLOR_PREFIX = 0x1a0 };
_Static_assert(sizeof(rsp_gated_input) == 0xc40, "match .134 gated input stride");
static _Alignas(PLACE_COLOR_BYTES) struct {
    uint8_t prefix[PLACE_COLOR_PREFIX];
    rsp_gated_input slots[DUO_BUNDLES];
} rsp_place_storage;
#define rsp_down rsp_place_storage.slots
#else
static rsp_gated_input rsp_down[DUO_BUNDLES];
#endif

#if defined(SDOV_FACTOR) || (defined(SDOV_GATED_LOOK) && defined(__mips__))
typedef struct {
    unsigned gate_nonzero, up_nonzero, cutoff_negative, gated_nonzero;
    unsigned code_nonzero, scale_nonzero, cutoff_with_up;
} gated_upstream;

static gated_upstream rsp_gated_upstream(unsigned expert, const float logits[BANDS][RSP_ROWS])
{
    gated_upstream stats = {0};
    const rsp_gated_input *input = &rsp_down[expert];
    for (unsigned i = 0; i < GATED_ROWS; ++i) {
        unsigned band = i / RSP_ROWS, row = i % RSP_ROWS;
        float gate = logits[band][row], up = logits[band + GATED_UP_BAND][row];
        stats.gate_nonzero += gate != 0.0f;
        stats.up_nonzero += up != 0.0f;
        stats.cutoff_negative += gate < -80.0f;
        stats.gated_nonzero += input->intermediate[i] != 0.0f;
        stats.code_nonzero += input->codes[i / RSP_K][i % RSP_K] != 0;
        stats.cutoff_with_up += gate < -80.0f && up != 0.0f;
    }
    for (unsigned block = 0; block < RSP_DOWN_BLOCKS; ++block)
        stats.scale_nonzero += input->scales[block] != 0.0f;
    return stats;
}
#endif

static void rsp_select_base_input(void)
{
    rsp_codes = rsp_activation;
    rsp_scales = rsp_activation_scale;
}

static __attribute__((noinline)) void rsp_gated_prepare(unsigned expert,
                                                        const float logits[BANDS][RSP_ROWS])
{
    rsp_gated_input *down = &rsp_down[expert];
    /* Keep the operator order used by tinybrain.c:expert(). */
    for (unsigned b = 0; b < GATED_UP_BAND; ++b) {
        for (unsigned row = 0; row < RSP_ROWS; ++row) {
            float a = logits[b][row];
            float t = fabsf(a) > 80.0f ? 0.0f : expf(-fabsf(a));
            float sigmoid = (a >= 0.0f ? 1.0f : t) / (1.0f + t);
            down->intermediate[b * RSP_ROWS + row] = logits[b + GATED_UP_BAND][row] * (a * sigmoid);
        }
    }
    for (unsigned block = 0; block < RSP_DOWN_BLOCKS; ++block) {
        const float *v = down->intermediate + block * RSP_K;
        float maximum = 0;
        for (unsigned k = 0; k < RSP_K; ++k)
            maximum = fmaxf(maximum, fabsf(v[k]));
        float scale = maximum / 127.0f;
        down->scales[block] = scale;
        for (unsigned k = 0; k < RSP_K; ++k) {
            float x = scale == 0.0f ? 0.0f : v[k] / scale;
            down->codes[block][k] = (int16_t)(x + (x < 0.0f ? -0.5f : 0.5f));
        }
    }
#ifdef __mips__
    data_cache_hit_writeback(down->codes, sizeof(down->codes));
#endif
    rsp_codes = down->codes;
    rsp_scales = down->scales;
}

typedef struct {
    int16_t codes[RSP_DOWN_BLOCKS][RSP_K];
    float scales[RSP_DOWN_BLOCKS];
} rsp_gated_reference;

#ifdef SDOV_FACTOR
static void rsp_gated_mix(rsp_gated_reference *mixed, const rsp_gated_reference *codes,
                          const rsp_gated_reference *scales)
{
    memcpy(mixed->codes, codes->codes, sizeof(mixed->codes));
    memcpy(mixed->scales, scales->scales, sizeof(mixed->scales));
}
#endif

#ifdef SDOV_PLACE
static void rsp_place_upload(unsigned slot, const rsp_gated_reference *input)
{
    memcpy(rsp_down[slot].codes, input->codes, sizeof(input->codes));
    memcpy(rsp_down[slot].scales, input->scales, sizeof(input->scales));
#ifdef __mips__
    data_cache_hit_writeback(rsp_down[slot].codes, sizeof(input->codes));
#endif
}

static unsigned rsp_place_check(unsigned slot, const rsp_gated_reference *input)
{
    return (memcmp(rsp_down[slot].codes, input->codes, sizeof(input->codes)) != 0) +
           (memcmp(rsp_down[slot].scales, input->scales, sizeof(input->scales)) != 0);
}

static void rsp_place_select(unsigned slot)
{
    rsp_codes = rsp_down[slot].codes;
    rsp_scales = rsp_down[slot].scales;
}
#endif

static unsigned rsp_gated_check(unsigned expert, const float logits[BANDS][RSP_ROWS],
                                rsp_gated_reference *reference)
{
    /* The independently prepared head computes the same .6 quantization.
     * Padding to its native 768 columns appends eight all-zero blocks. */
    float values[Q8_HEAD_COLUMNS] = {0}, scales[Q8_HEAD_BLOCK_COUNT];
    int8_t packed[Q8_HEAD_COLUMNS];
    const rsp_gated_input *got = &rsp_down[expert];
    unsigned bad = 0;
    for (unsigned i = 0; i < GATED_ROWS; ++i) {
        unsigned b = i / RSP_ROWS, row = i % RSP_ROWS;
        float a = logits[b][row];
        bool negative = a < 0.0f;
        float e = a < -80.0f || a > 80.0f ? 0.0f : expf(negative ? a : -a);
        float s = (negative ? e : 1.0f) / (1.0f + e);
        values[i] = logits[b + GATED_UP_BAND][row] * (a * s);
        bad += memcmp(values + i, got->intermediate + i, sizeof(float)) != 0;
    }
    q8_head_prepare(values, packed, scales);
    for (unsigned block = 0; block < RSP_DOWN_BLOCKS; ++block) {
        reference->scales[block] = scales[block];
        bad += memcmp(scales + block, got->scales + block, sizeof(float)) != 0;
        for (unsigned k = 0; k < RSP_K; ++k) {
            reference->codes[block][k] = packed[block * RSP_K + k];
            bad += reference->codes[block][k] != got->codes[block][k];
        }
    }
    return bad;
}

static unsigned rsp_gated_smoke(void)
{
    static _Alignas(16) uint8_t data[GATE_BYTES + 32];
    float logits[BANDS][RSP_ROWS] = {{0}};
    rsp_gated_reference reference;
    uint8_t *band = data + 16;
    unsigned bad = 0;
    uint32_t seed = 0xb746cb39u;

    /* Use signed values straddling the cutoff and leave a full zero block. */
    logits[0][32] = -81.0f;
    logits[0][33] = -80.0f;
    logits[0][34] = 80.0f;
    logits[0][35] = 81.0f;
    logits[0][36] = -0.0f;
    for (unsigned i = 32; i < 37; ++i)
        logits[GATED_UP_BAND][i] = 3.25f;
    rsp_gated_prepare(0, logits);
    unsigned edge_bad = rsp_gated_check(0, logits, &reference);

    /* Exercise the native prepared row oracle with the same second block. */
    uint8_t q8_row[Q8_HEAD_ROW_BYTES] = {0};
    int8_t q8_codes[Q8_HEAD_COLUMNS] = {0};
    float q8_scales[Q8_HEAD_BLOCK_COUNT] = {0};
    q8_row[Q8_HEAD_BLOCK_BYTES + 1] = 0x3c;
    q8_row[Q8_HEAD_BLOCK_BYTES + 2 + 3] = 0xfd;
    q8_codes[RSP_K + 3] = reference.codes[1][3];
    q8_scales[1] = reference.scales[1];
    edge_bad += q8_head_dot(q8_row, q8_codes, q8_scales) !=
                (-3 * q8_codes[RSP_K + 3]) * q8_scales[1];
#ifdef SDOV_CROSS
    rsp_cross_stats stats = {0};
    const unsigned terms = RSP_ROWS * RSP_DOWN_BLOCKS;
    memset(band, 0, DOWN_BYTES);
    edge_bad += rsp_compare_count(band, RSP_DOWN_BLOCKS, NULL, -1, false,
                                  reference.codes, reference.scales, &stats);
    edge_bad += stats.dot_zero != terms || stats.weight_pow2 != terms ||
                stats.term_zero != terms || stats.acc_zero != terms ||
                stats.logit_zero != RSP_ROWS || stats.dot_pow2 || stats.term_pow2;
#endif
    bad += edge_bad;

#if defined(SDOV_ORDER) || defined(SDOV_GATED_LOOK)
    uint8_t winners[DUO_BUNDLES][BANDS];
    unsigned repeat_bad = 0;
    const unsigned experts = 2 * DUO_BUNDLES;
#else
    const unsigned experts = DUO_BUNDLES;
#endif
    for (unsigned i = 0; i < experts; ++i) {
        unsigned expert = i % DUO_BUNDLES;
#if defined(SDOV_ORDER) || defined(SDOV_GATED_LOOK)
        unsigned reverse = i / DUO_BUNDLES;
#ifdef SDOV_ORDER
        unsigned source = duo_order_source(expert, reverse);
#else
    unsigned source = expert;
#endif
        seed = 0xb746cb39u + 0x9e3779b9u * source;
#endif
        rsp_select_base_input();
#ifdef SDOV_CHAIN_RESIDENT
        if (rsp_chain_resident)
            rsp_chain_preload(RSP_CHAIN_BASE_BYTES);
#endif
        for (unsigned b = 0; b < BANDS; ++b) {
            unsigned bytes = band_size(b), blocks = rsp_blocks(b);
            set_guards(band, bytes);
            for (unsigned i = 0; i < bytes; ++i) {
                seed = next_payload(seed);
                band[i] = seed >> 24;
            }
#ifdef __mips__
            data_cache_hit_writeback(band, bytes);
#endif
            if (b == GATE_BANDS) {
                rsp_gated_prepare(expert, logits);
#ifdef SDOV_CHAIN_RESIDENT
                if (rsp_chain_resident)
                    rsp_chain_preload(RSP_CHAIN_DOWN_BYTES);
#endif
                bad += rsp_gated_check(expert, logits, &reference);
            }
            int winner = rsp_consume_clear(band, blocks, logits[b]);
#if defined(SDOV_ORDER) || defined(SDOV_GATED_LOOK)
            if (!reverse)
                winners[source][b] = winner;
            else
                repeat_bad += winners[source][b] != (uint8_t)winner;
#endif
            if (winner < 0)
                ++bad;
            else if (b < GATE_BANDS)
                bad += rsp_compare(band, blocks, logits[b], winner, true);
            else
                bad += rsp_compare_input(band, blocks, logits[b], winner, true,
                                         reference.codes, reference.scales);
            bad += guard_errors(band, bytes);
        }
    }
#if defined(SDOV_ORDER) || defined(SDOV_GATED_LOOK)
    bad += repeat_bad;
#ifdef SDOV_GATED_LOOK
    const char *smoke_name = "LOOK_SMOKE";
#else
    const char *smoke_name = "ORDER_SMOKE";
#endif
#ifdef __mips__
    debugf("SDOV,%s,experts=%u,repeat_winners=%u,repeat_bad=%u,errors=%u\n",
           smoke_name, experts, DUO_BUNDLES * BANDS, repeat_bad, bad);
#else
    printf("SDOV,%s,experts=%u,repeat_winners=%u,repeat_bad=%u,errors=%u\n",
           smoke_name, experts, DUO_BUNDLES * BANDS, repeat_bad, bad);
#endif
#endif
#ifdef SDOV_PLACE
    /* Republishing identical data at the other address must move both planes. */
    rsp_gated_reference saved[DUO_BUNDLES];
    for (unsigned i = 0; i < DUO_BUNDLES; ++i) {
        memcpy(saved[i].codes, rsp_down[i].codes, sizeof(saved[i].codes));
        memcpy(saved[i].scales, rsp_down[i].scales, sizeof(saved[i].scales));
    }
    for (unsigned i = 0; i < DUO_BUNDLES; ++i) {
        unsigned slot = i ^ 1;
        rsp_place_upload(slot, &saved[i]);
        rsp_place_select(slot);
        bad += rsp_codes != rsp_down[slot].codes || rsp_scales != rsp_down[slot].scales;
        bad += rsp_place_check(slot, &saved[i]);
    }
    bad += memcmp(&saved[0], &saved[1], sizeof(saved[0])) == 0;
#ifdef SDOV_FACTOR
    /* The final smoke band uses down geometry. Check both mixed planes on it. */
    for (unsigned i = 0; i < DUO_BUNDLES; ++i) {
        rsp_gated_reference mixed;
        unsigned other = i ^ 1;
        rsp_gated_mix(&mixed, &saved[i], &saved[other]);
        rsp_place_upload(i, &mixed);
        rsp_place_select(i);
        int winner = rsp_consume_clear(band, RSP_DOWN_BLOCKS, logits[BANDS - 1]);
        bad += winner < 0 || rsp_compare_input(band, RSP_DOWN_BLOCKS, logits[BANDS - 1],
                                                winner, true, saved[i].codes, saved[other].scales);
    }
#endif
#endif
    rsp_select_base_input();
#ifdef __mips__
    debugf("SDOV,GATE_SMOKE,experts=%u,pairs=%u,codes=%u,scales=%u,logits=%u,edge_bad=%u,errors=%u\n",
           experts, experts * GATED_ROWS, experts * GATED_ROWS, experts * RSP_DOWN_BLOCKS,
           experts * BANDS * RSP_ROWS, edge_bad, bad);
#else
    printf("SDOV,GATE_SMOKE,experts=%u,pairs=%u,codes=%u,scales=%u,logits=%u,edge_bad=%u,errors=%u\n",
           experts, experts * GATED_ROWS, experts * GATED_ROWS, experts * RSP_DOWN_BLOCKS,
           experts * BANDS * RSP_ROWS, edge_bad, bad);
#endif
    return bad;
}

#ifdef SDOV_CHAIN_TILE
static unsigned rsp_chain_tile_smoke(void)
{
    unsigned errors = 0;
    for (unsigned arm = 0; arm < 2; ++arm) {
#ifdef SDOV_CHAIN_RESIDENT
        rsp_tile_overlap = true;
        rsp_chain_select_kernel(arm != 0);
#else
        rsp_tile_overlap = arm != 0;
        errors += rsp_smoke(rsp_consume_clear);
#endif
        rsp_tiles = (rsp_tile_counts){0};
#ifdef SDOV_CHAIN_PROBE
        chain_probe_smoke_gate = chain_probe_smoke_down = 0;
        chain_probe_active = rsp_tile_overlap;
#endif
        unsigned bad = rsp_gated_smoke();
        const unsigned experts = 2 * DUO_BUNDLES;
        bad += !rsp_tile_complete(experts * BANDS, experts * 576, rsp_tile_overlap);
#ifdef SDOV_CHAIN_PROBE
        chain_probe_active = false;
        bad += chain_probe_smoke_gate != (rsp_tile_overlap ? experts * GATE_BANDS : 0);
        bad += chain_probe_smoke_down != (rsp_tile_overlap ? experts * (BANDS - GATE_BANDS) : 0);
#ifdef __mips__
        debugf(
#else
        printf(
#endif
            "SDOV,CHAIN_PROBE_SMOKE,mode=%s,gate=%u,down=%u,errors=%u\n",
            arm ? "tile" : "serial", chain_probe_smoke_gate, chain_probe_smoke_down, bad);
#endif
#ifdef __mips__
        debugf(
#else
        printf(
#endif
            "SDOV,CHAIN_TILE_SMOKE,mode=%s,launches=%u,reads=%u,early=%u,fills=%u,drains=%u,errors=%u\n",
#ifdef SDOV_CHAIN_RESIDENT
            arm ? "resident" : "tile",
#else
            arm ? "tile" : "serial",
#endif
            rsp_tiles.launches, rsp_tiles.reads, rsp_tiles.early,
            rsp_tiles.fills, rsp_tiles.drains, bad);
        errors += bad;
    }
    rsp_tile_overlap = false;
#ifdef SDOV_CHAIN_RESIDENT
    rsp_chain_select_kernel(false);
    rsp_select_base_input();
#endif
    return errors;
}
#endif
