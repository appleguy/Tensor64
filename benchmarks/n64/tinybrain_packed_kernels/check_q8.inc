/* Included by the offline packed-kernel test. The producer is the original
 * V6R pack_band(), streamed from its pinned source by run.py. */
#include "../tinybrain/q8_head_dot.h"
enum { GROUP = 32, BLOCK = 34, COLS = 768, ROWS = 64, STRIDE = 816, PAYLOAD = 52224 };
#define LANES V6R_LANES
#include "v6r_fixture.inc"
#undef LANES

static _Alignas(16) struct {
    uint32_t before[4];
    packet tile[STRIPS][TILES];
    uint32_t after[4];
} value_band;
static float value_vector[COLS];
static int32_t native_dot[24][ROWS];
static int16_t native_code[COLS];
static float native_scale[24];
_Static_assert(sizeof(value_band.tile) == PAYLOAD && sizeof(packet) == TB_PK_Q8_TILE,
               "measured Q8_0 producer");

void tb_pk_audit_q8(const uint16_t *words, unsigned tile)
{
    raw_errors += tile != audit_tiles++;
    for (unsigned g = 0; g < 8; ++g, words += 16)
        for (unsigned lane = 0; lane < 8; ++lane) {
            int32_t dot = native_dot[tile / 8 * 8 + g][tile % 8 * 8 + lane];
            /* Check both slices, including the low eight zero bits. */
            const uint32_t slices = (uint32_t)words[lane] << 16 | words[8 + lane];
            raw_errors += slices != (uint32_t)(dot * 256);
        }
}

static void value_rows(unsigned band)
{
    static const uint16_t scales[] = {
        0x8000, 0x3c00, 0xbc00, 0x8001, 0x03ff, 0x0400, 0x8123, 0x2712, 0x0000, 0x993a
    };
    for (unsigned r = 0; r < ROWS; ++r)
        for (unsigned g = 0; g < 24; ++g) {
            uint8_t *block = native + r * STRIDE + g * BLOCK;
            uint16_t h = scales[(r + g + 7 * band) % (sizeof scales / sizeof *scales)];
            block[0] = h & 255;
            block[1] = h >> 8;
            int32_t dot = 0;
            for (unsigned c = 0; c < GROUP; ++c) {
                int w = (int)((r * 51 + g * 97 + c * 11 + band * 13) & 255) - 128;
                if (r < 2 && (g == 1 || g == 2))
                    w = r == 0 ? -128 : 127;
                block[c + 2] = (uint8_t)w;
                dot += w * native_code[g * GROUP + c];
            }
            native_dot[g][r] = dot;
        }
}

static unsigned check_q8(enum tb_pk_format format)
{
    unsigned bad = 0;
    const int limit = format == TB_PK_Q8_A12 ? 2047 : 127;
    int8_t a8[COLS];
    bad += tb_pk_band_bytes(format, COLS, ROWS) != PAYLOAD;
    bad += tb_pk_band_bytes(format, 512, ROWS) != 0;
    bad += tb_pk_band_bytes(format, COLS, ROWS - 8) != 0;
    bad += tb_pk_prepare(&prepared, format, value_vector, 512);
    const uint32_t invalid[] = {0x7f800000, 0x7fc00001, 1, 0x00800000};
    for (unsigned i = 0; i < sizeof invalid / sizeof *invalid; ++i) {
        memset(value_vector, 0, sizeof value_vector);
        value_vector[767] = from_bits(invalid[i]);
        bad += tb_pk_prepare(&prepared, format, value_vector, COLS) || prepared.cols != 0;
    }
    for (unsigned i = 0; i < COLS; ++i)
        value_vector[i] = i < 32 ? (i & 1 ? -0.f : 0.f) : i < 64 ? -1.f : i < 96 ? 1.f :
            (float)((int)((i * 73) % 501) - 250) / 37.f;
    value_vector[96] = (float)limit;
    value_vector[97] = -0.5f;
    value_vector[98] = 0.5f;
    if (format == TB_PK_Q8_A8) {
        q8_head_prepare(value_vector, a8, native_scale);
        for (unsigned i = 0; i < COLS; ++i)
            native_code[i] = a8[i];
    } else {
        for (unsigned g = 0; g < 24; ++g) {
            float peak = 0.f;
            for (unsigned c = 0; c < 32; ++c)
                peak = fmaxf(peak, fabsf(value_vector[32 * g + c]));
            volatile float scale = peak / 2047.f;
            native_scale[g] = scale;
            for (unsigned i = 32 * g; i < 32 * g + 32; ++i) {
                volatile float units = scale == 0.f ? 0.f : fabsf(value_vector[i]) / scale;
                int code = (int)(units + 0.5f);
                if (code > 2047)
                    code = 2047;
                native_code[i] = value_vector[i] < 0.f ? -code : code;
            }
        }
    }
    if (!tb_pk_prepare(&prepared, format, value_vector, COLS))
        return bad + 1;
    bad += native_code[97] != -1 || native_code[98] != 1;
    for (unsigned i = 0; i < COLS; ++i)
        bad += prepared.act.q8.code[i / 256][i % 256] != native_code[i];
    for (unsigned g = 0; g < 24; ++g)
        bad += bits(prepared.act.q8.scale[g]) != bits(native_scale[g]);

    /* Reuse one preparation with two independently populated bands. */
    for (unsigned b = 0; b < 2; ++b) {
        value_rows(b);
        bad += native_dot[1][0] != limit * 4096 || native_dot[2][0] != -limit * 4096;
        for (unsigned r = 0; r < ROWS; ++r) {
            const uint8_t *row = native + r * STRIDE;
            float sum = 0.f;
            for (unsigned g = 0; g < 24; ++g) {
                const float factor = native_scale[g] * half_reference(read16(row + g * BLOCK));
                sum += (float)native_dot[g][r] * factor;
            }
            expected[r] = sum;
            if (format == TB_PK_Q8_A8)
                bad += bits(sum) != bits(q8_head_dot(row, a8, native_scale));
        }
        for (unsigned j = 0; j < 4; ++j)
            value_band.before[j] = value_band.after[j] = result.low[j] = result.high[j] = poison_word;
        for (unsigned j = 0; j < TB_PK_MAX_ROWS; ++j)
            result.output[j] = from_bits(poison_word);
        pack_band(native, value_band.tile);
        const uint8_t *base = (const uint8_t *)value_band.tile;
#ifdef TB_PK_N64_CHECK
        data_cache_hit_writeback(base, PAYLOAD);
#endif
        audit_tiles = raw_errors = 0;
        bad += tb_pk_project(&sp, &prepared, base, PAYLOAD - 1, ROWS, result.output);
        bad += tb_pk_project(&sp, &prepared, base + 1, PAYLOAD, ROWS, result.output);
        bad += tb_pk_project(&sp, &prepared, base, PAYLOAD, ROWS + 8, result.output);
        bad += audit_tiles || sp.failed || bits(result.output[0]) != poison_word;
        if (!tb_pk_project(&sp, &prepared, base, PAYLOAD, ROWS, result.output))
            return bad + 1;
        bad += raw_errors + (audit_tiles != 24);
        bad += pack_errors(native, value_band.tile);
        for (unsigned r = 0; r < TB_PK_MAX_ROWS; ++r)
            bad += bits(result.output[r]) != (r < ROWS ? bits(expected[r]) : poison_word);
        for (unsigned j = 0; j < 4; ++j)
            bad += result.low[j] != poison_word || result.high[j] != poison_word ||
                   value_band.before[j] != poison_word || value_band.after[j] != poison_word;
    }
#ifdef TB_PK_N64_CHECK
    debugf("TBPK,Q8,a=%u,bands=2,bad=%u\n", limit == 2047 ? 12u : 8u, bad);
#else
    printf("TBPK,Q8,a=%u,bands=2,bad=%u\n", limit == 2047 ? 12u : 8u, bad);
#endif
    return bad;
}
