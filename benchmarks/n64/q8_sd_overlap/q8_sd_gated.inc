/* Exact v6 expert activation and the .6 prepared Q8 input convention. */
#include "../tinybrain/q8_head_dot.h"

enum { GATED_ROWS = RSP_DOWN_BLOCKS * RSP_K, GATED_UP_BAND = GATE_BANDS / 2 };
_Static_assert(GATED_ROWS == GATED_UP_BAND * RSP_ROWS, "a complete gated expert");

typedef struct {
    _Alignas(16) int16_t codes[RSP_DOWN_BLOCKS][RSP_K];
    float scales[RSP_DOWN_BLOCKS], intermediate[GATED_ROWS];
} rsp_gated_input;

static rsp_gated_input rsp_down[DUO_BUNDLES];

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
    bad += edge_bad;

    for (unsigned expert = 0; expert < DUO_BUNDLES; ++expert) {
        rsp_select_base_input();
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
                bad += rsp_gated_check(expert, logits, &reference);
            }
            int winner = rsp_consume_clear(band, blocks, logits[b]);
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
    rsp_select_base_input();
#ifdef __mips__
    debugf("SDOV,GATE_SMOKE,experts=2,pairs=1024,codes=1024,scales=32,logits=3584,edge_bad=%u,errors=%u\n",
           edge_bad, bad);
#else
    printf("SDOV,GATE_SMOKE,experts=2,pairs=1024,codes=1024,scales=32,logits=3584,edge_bad=%u,errors=%u\n",
           edge_bad, bad);
#endif
    return bad;
}
