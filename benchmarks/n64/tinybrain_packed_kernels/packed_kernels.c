#include "packed_kernels.h"

#include <string.h>

#include "../common/t64_q6_scale.h"

static uint16_t read_be(const uint8_t *bytes)
{
    return (uint16_t)((unsigned)bytes[0] << 8 | bytes[1]);
}

static int signed_half(uint16_t bits)
{
    return (int)(bits ^ 0x8000u) - 0x8000;
}

static float half_float(unsigned half)
{
    unsigned exp = (half >> 10) & 31u, fraction = half & 1023u;
    uint32_t bits = (half & 0x8000u) << 16;
    if (exp == 31) {
        bits |= UINT32_C(0x7f800000) | (fraction << 13);
    } else if (exp) {
        bits |= ((exp + 112) << 23) | (fraction << 13);
    } else if (fraction) {
        exp = 113;
        while (fraction < 1024) {
            fraction <<= 1;
            --exp;
        }
        bits |= (exp << 23) | ((fraction & 1023u) << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static inline float scale_of(const uint8_t *bytes)
{
    return half_float((unsigned)bytes[1] << 8 | bytes[0]);
}

#include "../tinybrain/v8_affine.h"

size_t tb_pk_band_bytes(enum tb_pk_format format, unsigned cols, unsigned rows)
{
    if ((cols != 512 && cols != 768) || !rows || rows > TB_PK_MAX_ROWS ||
        rows % TB_PK_LANES ||
        (format != TB_PK_Q4 && format != TB_PK_Q6_HALF && format != TB_PK_Q6_FIXED))
        return 0;
    return (size_t)(cols / 256) * (rows / TB_PK_LANES) *
           (format == TB_PK_Q4 ? TB_PK_Q4_TILE : TB_PK_Q6_TILE);
}

bool tb_pk_prepare(struct tb_pk_input *prepared, enum tb_pk_format format,
                   const float *vector, unsigned cols)
{
    if (!prepared)
        return false;
    prepared->cols = 0;
    if (!vector || !tb_pk_band_bytes(format, cols, TB_PK_LANES))
        return false;
    for (unsigned slab = 0; slab < cols / 256; ++slab) {
        uint32_t peak = 0;
        for (unsigned j = 0; j < 256; ++j) {
            uint32_t bits;
            memcpy(&bits, &vector[256 * slab + j], sizeof bits);
            bits &= UINT32_C(0x7fffffff);
            if (bits >= UINT32_C(0x7f800000) || (bits && bits < UINT32_C(0x00800000)))
                return false;
            if (bits > peak)
                peak = bits;
        }
        if (peak && peak < UINT32_C(0x04000000)) /* 2^-119 */
            return false;
    }
    tb_v8_input quant;
    tb_v8_prepare(vector, (int)cols, &quant);
    for (unsigned slab = 0; slab < cols / 256; ++slab) {
        const int8_t *codes = quant.qs[slab];
        prepared->alpha[slab] = quant.d[slab];
        prepared->fixed[slab] = format == TB_PK_Q6_FIXED &&
            t64_q6_scale_prepare_vr4300(quant.d[slab], &prepared->adjusted[slab]);
        if (format == TB_PK_Q4) {
            int16_t *act = prepared->act.q4[slab];
            for (unsigned j = 0; j < 256; j += 2) {
                unsigned lane = 16 * (j / 16) + (j / 2) % 8;
                act[lane] = codes[j + 1];
                act[lane + 8] = 16 * codes[j] - codes[j + 1];
            }
            memcpy(act + 256, quant.sums[slab], sizeof quant.sums[slab]);
        } else {
            memcpy(prepared->act.q6[slab].code, codes, 256);
            int16_t *correction = prepared->act.q6[slab].correction;
            memset(correction, 0, sizeof prepared->act.q6[slab].correction);
            for (unsigned j = 0; j < 256; ++j)
                correction[j / 16] -= 4 * codes[j];
        }
    }
    prepared->format = format;
    prepared->cols = cols;
    return true;
}

static int32_t raw_word(const uint16_t *raw, unsigned lane)
{
    return 65536 * (int32_t)signed_half(raw[lane]) + raw[8 + lane];
}

static void reduce(const struct tb_pk_input *input, unsigned slab,
                   const uint8_t *meta, const uint16_t *raw, float *out)
{
    float alpha = input->alpha[slab];
    if (input->format == TB_PK_Q4) {
        for (unsigned lane = 0; lane < TB_PK_LANES; ++lane) {
            float pos = half_float(read_be(meta + 2 * lane)) * (float)raw_word(raw, lane);
            float neg = half_float(read_be(meta + 16 + 2 * lane)) * (float)raw_word(raw + 16, lane);
            out[lane] += alpha * (pos - neg);
        }
    } else {
        for (unsigned lane = 0; lane < TB_PK_LANES; ++lane) {
            const uint16_t bits = read_be(meta + 2 * lane);
            const int32_t dot = raw_word(raw, lane);
            if (input->fixed[slab]) {
                out[lane] = t64_q6_scale_add(out[lane], dot, signed_half(bits), input->adjusted[slab]);
            } else {
                float weight = input->format == TB_PK_Q6_HALF
                    ? half_float(bits) : (float)signed_half(bits) * 0x1p-24f;
                const float coefficient = alpha * weight;
                out[lane] += (float)dot * coefficient;
            }
        }
    }
}

#ifdef TB_PK_AUDIT
extern void tb_pk_audit_tile(const uint16_t *raw, bool q4);
#endif

#ifdef TB_PK_HOST_TEST
extern void tb_pk_test_tile(const struct tb_pk_input *input, unsigned slab,
                            const uint8_t *packet, uint16_t *raw);
#else
#include <libdragon.h>
#include <rsp.h>

extern const uint8_t tb_pk_q4_start[], tb_pk_q4_end[];
extern const uint8_t tb_pk_q6_start[], tb_pk_q6_end[];
static const _Alignas(16) uint16_t q4_constants[8] = {0x0f00, 16, 256, 1};
static const _Alignas(16) uint16_t q6_constants[16] = {
    0x0f00, 0xf000, 0x0300, 0x0c00, 0x3000, 0xc000, 0, 0,
    256, 1024, 4096, 16384, 16, 0x8000, 1, 0,
};

enum { CONFIG = 0xfc0, DMA_MASK = SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL };

static uint32_t pk_count(void)
{
    uint32_t value;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                      : "=r"(value) :: "memory");
    return value;
}

static bool wait_sp(unsigned mask, unsigned target)
{
    const uint32_t start = pk_count();
    while ((*SP_STATUS & mask) != target) {
        if (pk_count() - start > TICKS_FROM_MS(250))
            return false;
    }
    return true;
}

static bool transfer(unsigned address, const void *ram, unsigned bytes, bool receive)
{
    if (!wait_sp(DMA_MASK | SP_STATUS_HALTED, SP_STATUS_HALTED))
        return false;
    *SP_DMA_SPADDR = address;
    *SP_DMA_RAMADDR = PhysicalAddr(ram);
    if (receive)
        *SP_DMA_WRLEN = bytes - 1;
    else
        *SP_DMA_RDLEN = bytes - 1;
    return wait_sp(DMA_MASK, 0);
}

static bool upload_code(struct tb_pk_sp *sp, unsigned id, bool q4,
                        const uint8_t *start, const uint8_t *end)
{
    if (sp->loaded == id)
        return true;
    size_t bytes = (uintptr_t)end - (uintptr_t)start;
    if (!bytes || bytes > 4096 || (bytes & 7) ||
        !transfer(0x1000, start, bytes, false) ||
        !transfer(0xfa0, q4 ? q4_constants : q6_constants,
                  q4 ? sizeof q4_constants : sizeof q6_constants, false))
        return false;
    sp->loaded = id;
    return true;
}

static bool launch_tile(bool q4, const uint8_t *packet, unsigned bytes)
{
    unsigned weight = q4 ? 0x640 : 0x240;
    if (!transfer(weight, packet, bytes, false))
        return false;
    SP_DMEM[CONFIG / 4] = 0;
    SP_DMEM[CONFIG / 4 + 1] = weight;
    SP_DMEM[CONFIG / 4 + 2] = q4 ? 0xe00 : 0xf60;
    SP_DMEM[CONFIG / 4 + 3] = q4 ? 8 : 16;
    *SP_PC = q4 ? 0 : 0x20;
    MEMORY_BARRIER();
    *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                 SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR;
    return true;
}

/* Exclusive owner writes back and invalidates this area before its first
 * SP return. Static storage survives a timeout with DMA still in flight. */
static _Alignas(16) uint16_t raw[32];
#endif

bool tb_pk_project(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                   const void *packet, size_t bytes, unsigned rows, float *out)
{
    if (!sp || !input || !packet || !out || sp->failed ||
        ((uintptr_t)packet & 15) || !bytes ||
        bytes != tb_pk_band_bytes(input->format, input->cols, rows))
        return false;

    const bool q4 = input->format == TB_PK_Q4;
    const unsigned tile = q4 ? TB_PK_Q4_TILE : TB_PK_Q6_TILE;
    const unsigned payload = q4 ? 1152 : 1664;
    const uint8_t *source = packet, *previous = NULL;
    unsigned previous_slab = 0;
    float *previous_out = NULL;
#ifdef TB_PK_HOST_TEST
    uint16_t raw[32];
#else
    if (!upload_code(sp, q4 ? 1 : 2, q4, q4 ? tb_pk_q4_start : tb_pk_q6_start,
                     q4 ? tb_pk_q4_end : tb_pk_q6_end))
        goto fault;
    data_cache_hit_writeback_invalidate(raw, sizeof raw);
#endif
    memset(out, 0, rows * sizeof *out);
    for (unsigned slab = 0; slab < input->cols / 256; ++slab) {
#ifndef TB_PK_HOST_TEST
        const void *act = q4 ? (const void *)input->act.q4[slab]
                             : (const void *)&input->act.q6[slab];
        const unsigned length = q4 ? TB_PK_Q4_ACT : TB_PK_Q6_ACT;
        data_cache_hit_writeback(act, length);
        if (!transfer(0, act, length, false))
            goto fault;
#endif
        for (unsigned lane = 0; lane < rows; lane += TB_PK_LANES, source += tile) {
#ifndef TB_PK_HOST_TEST
            if (!launch_tile(q4, source, payload))
                goto fault;
#endif
            if (previous)
                reduce(input, previous_slab, previous, raw, previous_out);
#ifdef TB_PK_HOST_TEST
            tb_pk_test_tile(input, slab, source, raw);
#else
            const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
            unsigned raw_bytes = q4 ? 64 : 32;
            if (!wait_sp(done, done) || !transfer(q4 ? 0xe00 : 0xf60, raw, raw_bytes, true))
                goto fault;
            data_cache_hit_invalidate(raw, raw_bytes);
#endif
#ifdef TB_PK_AUDIT
            tb_pk_audit_tile(raw, q4);
#endif
            previous = source + payload;
            previous_out = out + lane;
            previous_slab = slab;
        }
    }
    reduce(input, previous_slab, previous, raw, previous_out);
    return true;
#ifndef TB_PK_HOST_TEST
fault:
    sp->failed = true;
    return false;
#endif
}

bool tb_pk_drain(struct tb_pk_sp *sp)
{
    if (!sp)
        return false;
#ifndef TB_PK_HOST_TEST
    if (!wait_sp(DMA_MASK | SP_STATUS_HALTED, SP_STATUS_HALTED))
        return false;
#endif
    sp->loaded = 0;
    return true;
}

#if defined(TB_PK_ENABLE_STRIP) && !defined(TB_PK_HOST_TEST)
extern const uint8_t tb_pk_strip_start[], tb_pk_strip_end[];

enum { STRIP_TILES = 13, STRIP_RAW_BYTES = 32, STRIP_RAW_STRIDE = 96 };
struct strip_slot {
    uint16_t words[STRIP_RAW_BYTES / 2];
    uint8_t gap[STRIP_RAW_STRIDE - STRIP_RAW_BYTES];
};
_Static_assert(sizeof(struct strip_slot) == STRIP_RAW_STRIDE, "V6HS return stride");
static _Alignas(16) struct strip_slot strip_raw[2][STRIP_TILES];

static void fold_strip(const struct tb_pk_input *input, unsigned slab, unsigned tiles,
                       const uint8_t *packet, float *out)
{
    for (unsigned tile = 0; tile < tiles; ++tile) {
        unsigned index = slab * tiles + tile;
        uint16_t *words = strip_raw[slab & 1][tile].words;
        data_cache_hit_invalidate(words, STRIP_RAW_BYTES);
#ifdef TB_PK_AUDIT
        tb_pk_audit_tile(words, false);
#endif
        reduce(input, slab, packet + index * TB_PK_Q6_TILE + 1664,
               words, out + tile * TB_PK_LANES);
    }
}

bool tb_pk_project_q6_strip(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                            const void *packet, size_t bytes, unsigned rows, float *out)
{
    if (!sp || !input || !packet || !out || sp->failed ||
        ((uintptr_t)packet & 15) || input->cols != 768 ||
        (input->format != TB_PK_Q6_HALF && input->format != TB_PK_Q6_FIXED) ||
        (rows != 104 && rows != 72) || bytes != tb_pk_band_bytes(input->format, 768, rows))
        return false;
    const unsigned tiles = rows / TB_PK_LANES;
    const uint8_t *source = packet;
    if (!upload_code(sp, 3, false, tb_pk_strip_start, tb_pk_strip_end))
        goto fault;
    data_cache_hit_writeback_invalidate(strip_raw, sizeof strip_raw);
    memset(out, 0, rows * sizeof *out);
    for (unsigned slab = 0; slab < 3; ++slab) {
        const void *act = &input->act.q6[slab];
        data_cache_hit_writeback(act, TB_PK_Q6_ACT);
        if (!transfer(0, act, TB_PK_Q6_ACT, false) || !transfer(0x240, source, 1664, false))
            goto fault;
        SP_DMEM[CONFIG / 4] = PhysicalAddr(source);
        SP_DMEM[CONFIG / 4 + 1] = PhysicalAddr(strip_raw[slab & 1][0].words);
        SP_DMEM[CONFIG / 4 + 2] = tiles;
        SP_DMEM[CONFIG / 4 + 3] = 0;
        *SP_PC = 0;
        MEMORY_BARRIER();
        *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                     SP_WSTATUS_CLEAR_INTR_BREAK | SP_WSTATUS_CLEAR_INTR |
                     SP_WSTATUS_CLEAR_SIG0 | SP_WSTATUS_CLEAR_SIG1;
        if (slab)
            fold_strip(input, slab - 1, tiles, packet, out);
        const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
        /* Wait for the final joined return for both sizes. The V6HS SIG0
         * and SIG1 thresholds are positioned for the 13-tile strip only. */
        if (!wait_sp(done | DMA_MASK, done))
            goto fault;
        source += tiles * TB_PK_Q6_TILE;
    }
    fold_strip(input, 2, tiles, packet, out);
    return true;

fault:
    sp->failed = true;
    return false;
}
#endif
