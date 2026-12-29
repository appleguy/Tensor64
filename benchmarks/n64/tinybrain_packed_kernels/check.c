#include "packed_kernels.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* Offline runner inserts the shared V6C synthetic fixture and packed-lane
 * model from its pinned source. The oracle below never reads packed bytes. */
#include "v6c_fixture.inc"

#ifdef TB_PK_N64_CHECK
#include <libdragon.h>
#endif

static _Alignas(16) struct {
    uint32_t low[4];
    float output[TB_PK_MAX_ROWS];
    uint32_t high[4];
} result;
static struct tb_pk_input prepared;
static struct tb_pk_sp sp;
static shape current;
static unsigned audit_tiles, raw_errors;
static const uint32_t poison_word = UINT32_C(0xa55aa55a);

static void write_be(uint8_t *ptr, uint16_t word)
{
    ptr[0] = word >> 8;
    ptr[1] = word & 255;
}

static const uint16_t signed_scales[] = {
    0x0000, 0x0001, 0x8001, 0x03ff, 0x87ff, 0x17fe,
    0x9800, 0x000b, 0x0400, 0x8400, 0x17ff, 0x97ff,
};

static float half_reference(uint16_t word)
{
    int exp = (word >> 10) & 31;
    int magnitude = (word & 1023) + (exp ? 1024 : 0);
    float exact = ldexpf((float)magnitude, exp ? exp - 25 : -24);
    return (word & 0x8000) ? -exact : exact;
}

static const uint8_t *trailers(shape p, enum tb_pk_format format)
{
    const unsigned first = (p.q6 ? Q6_DMA : Q4_DMA) / 2;
    for (unsigned i = 0; i < tile_count(p); ++i) {
        if (p.q6) {
            for (unsigned lane = 0; lane < LANES; ++lane) {
                const unsigned row = (i % tile_rows(p)) * LANES + lane;
                const unsigned slab = i / tile_rows(p);
                unsigned idx = (row + 5 * slab) % (sizeof signed_scales / sizeof signed_scales[0]);
                uint16_t word = signed_scales[idx];
                if (format == TB_PK_Q6_HALF && idx == 7)
                    word = 0x8000;
                if (format == TB_PK_Q6_HALF && idx == 8)
                    word = 0xbc00;
                uint8_t *block = native + (row * p.slabs + slab) * 210;
                block[208] = word & 255;
                block[209] = word >> 8;
                if (format == TB_PK_Q6_FIXED)
                    word = (uint16_t)(int16_t)ldexpf(half_reference(word), 24);
                write_be(packed.q6[i].bytes + 2 * (first + lane), word);
            }
        } else {
            for (unsigned lane = 0; lane < 2 * LANES; ++lane) {
                const uint16_t word = packed.q4[i].halves[first + lane];
                write_be(packed.q4[i].bytes + 2 * (first + lane), word);
            }
        }
    }
    return p.q6 ? packed.q6[0].bytes : packed.q4[0].bytes;
}

void tb_pk_audit_tile(const uint16_t *raw, bool q4)
{
    unsigned i = audit_tiles++;
    for (unsigned plane = 0; plane < (q4 ? 2u : 1u); ++plane) {
        for (unsigned lane = 0; lane < LANES; ++lane) {
            int32_t measured = 65536 * (int32_t)(int16_t)raw[16 * plane + lane] +
                               raw[16 * plane + 8 + lane];
            raw_errors += measured != oracle[i][plane][lane];
        }
    }
}

#ifndef TB_PK_N64_CHECK
void tb_pk_test_tile(const struct tb_pk_input *input, unsigned slab,
                     const uint8_t *data, uint16_t *raw)
{
    const unsigned i = audit_tiles;
    const bool q4 = input->format == TB_PK_Q4;
    const uint8_t *expected_data = q4 ? packed.q4[i].bytes : packed.q6[i].bytes;
    raw_errors += data != expected_data || slab != i / tile_rows(current);
    if (q4)
        memcpy(&acts4[slab], input->act.q4[slab], sizeof acts4[slab]);
    else
        memcpy(&acts6[slab], &input->act.q6[slab], sizeof acts6[slab]);
    model_tile(current, i);
    memcpy(raw, returned[i].words, q4 ? 64 : 32);
}
#endif

typedef bool (*project_fn)(struct tb_pk_sp *, const struct tb_pk_input *,
                           const void *, size_t, unsigned, float *);

static unsigned run_case(shape p, enum tb_pk_format format, project_fn project)
{
    current = p;
    make_fixture(p);
    repack(p);
    reference(p);
    const uint8_t *packet = trailers(p, format);
    if (p.q6) {
        for (unsigned row = 0; row < p.rows; ++row) {
            float sum = 0.0f;
            for (unsigned slab = 0; slab < p.slabs; ++slab) {
                const uint8_t *block = native + (row * p.slabs + slab) * 210;
                const unsigned tile = slab * tile_rows(p) + row / LANES;
                const float alpha = slab == 1 ? 1.0f / 127.0f : 1.0f / -127.0f;
                const float scale = half_reference(read16(block + 208));
                sum += (float)oracle[tile][0][row % LANES] * (alpha * scale);
            }
            expected[row] = sum;
        }
    }
    for (unsigned j = 0; j < 4; ++j)
        result.low[j] = result.high[j] = poison_word;
    for (unsigned j = 0; j < TB_PK_MAX_ROWS; ++j)
        result.output[j] = from_bits(poison_word);
    audit_tiles = raw_errors = 0;
    const unsigned rows = p.rows * p.matrices;
    const size_t bytes = tb_pk_band_bytes(format, 256 * p.slabs, rows);
#ifdef TB_PK_N64_CHECK
    data_cache_hit_writeback(packet, bytes);
#endif
    unsigned bad = !tb_pk_prepare(&prepared, format, inputs[0], 256 * p.slabs) ||
        !project(&sp, &prepared, packet, bytes, rows, result.output);
    bad += raw_errors + (audit_tiles != tile_count(p));
    for (unsigned row = 0; row < TB_PK_MAX_ROWS; ++row)
        bad += bits(result.output[row]) != (row < rows ? bits(expected[row]) : poison_word);
    for (unsigned j = 0; j < 4; ++j)
        bad += result.low[j] != poison_word || result.high[j] != poison_word;
    return bad;
}

int main(void)
{
#ifdef TB_PK_N64_CHECK
    debug_init_isviewer();
#endif
    unsigned errors = 0;
    for (unsigned i = 0; i < sizeof shapes / sizeof shapes[0]; ++i) {
        const shape p = shapes[i];
        errors += run_case(p, p.q6 ? TB_PK_Q6_HALF : TB_PK_Q4, tb_pk_project);
        if (p.q6)
            errors += run_case(p, TB_PK_Q6_FIXED, tb_pk_project);
    }
    const shape head104 = {"head104", 104, 3, 1, true};
    const shape tail72 = {"tail72", 72, 3, 1, true};
    errors += run_case(head104, TB_PK_Q6_FIXED, tb_pk_project);
    errors += run_case(tail72, TB_PK_Q6_HALF, tb_pk_project);
#ifdef TB_PK_ENABLE_STRIP
    errors += run_case(head104, TB_PK_Q6_FIXED, tb_pk_project_q6_strip);
    errors += run_case(tail72, TB_PK_Q6_HALF, tb_pk_project_q6_strip);
    errors += run_case(head104, TB_PK_Q6_HALF, tb_pk_project);
#endif
    errors += !tb_pk_drain(&sp);
    errors += tb_pk_band_bytes(TB_PK_Q6_HALF, 768, 104) != 65520;
    errors += tb_pk_band_bytes(TB_PK_Q6_HALF, 768, 72) != 45360;
    errors += tb_pk_band_bytes(TB_PK_Q6_HALF, 768, 73) != 0;
#ifdef TB_PK_N64_CHECK
    debugf("TBPK,END,cases=11,bad=%u\n", errors);
    for (;;)
        wait_ms(10);
#else
    printf("TBPK,END,cases=8,bad=%u\n", errors);
#endif
    return errors != 0;
}
