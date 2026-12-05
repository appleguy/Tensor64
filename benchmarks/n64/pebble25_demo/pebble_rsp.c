/* Pebble-25M demo RSP path: the large matrix products on the RSP tile GEMV v2.
 *
 * Streams the same T64PBL01 rows the CPU path streams, repacks each
 * 8-row x 64-column group slice into a T64TIL03 block (byte planes + FP16
 * scales) and runs the validated v2 kernel (benchmarks/n64/pebble25_rsp_v2):
 * ONE RSPQ command per 7-block x up-to-16-group slice, 56 rows at a time
 * (7 blocks is the 6-bit DMEM staging limit of the validated wrapper).
 *
 * Fixed-point contract (pebble_v2_tile.c, Ares-validated 3/3 on the fixture
 * ROM): dot = sum((u - bias) * x_q5), out = (dot * scale_q15) >> 20 with
 * scale_q15 = (1024+m) << (e-10), which is the fp16 scale times 2^15, and
 * the kernel's 16-bit dot caps x_q5 at Q5 ([-16,16]). One Q5 pass per
 * product leaves a max|x|/32 activation error, which flips argmax, so the
 * activation of each slice is decomposed into four Q5 planes at the slice's
 * own scale S = 16/max|x over that slice's columns:
 *
 *   q1 = round(S*x),                r1 = x - q1/S
 *   q2 = round(32*S*r1),            r2 = r1 - q2/(32*S)
 *   q3 = round(1024*S*r2),          r3 = r2 - q3/(1024*S)
 *   q4 = round(32768*S*r3)
 *   x ~= (q1 + q2/32 + q3/1024 + q4/32768)/S (error <= max|slice|/2^20)
 *
 * The weight blocks are packed once per slice; the kernel runs once per
 * plane (the dot is linear in x) and each plane's out is already
 * dot*fp16/32 in fixed point, so the planes recombine as
 * y += (out1 + out2/32 + out3/1024 + out4/32768) / (32*S) — the CPU
 * decode multiplies the fp16 scale by 1/1024, so this reconstructs the
 * same quantity the CPU path computes, up to the fixed-point rounding and
 * the residual quantization. The clamp guard stays on every plane (it
 * cannot fire by construction).
 *
 * Guest: real RSPQ overlay. Host: the identical CPU reference, so both
 * evidence paths share this file. */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>

#include "pebble_rsp.h"

#include "pebble_internal.h"

#if PEBBLE_RSP
#include <malloc.h>
#ifdef T64_GUEST
#include "pebble_v2_wrap.h"
#endif
#include "pebble_v2_tile.h"
#endif

#if PEBBLE_RSP
#define PB_RSP_BLOCKS  7u    /* 6-bit DMEM staging limit of the v2 wrapper */
#define PB_RSP_GROUPS  16u   /* PEBBLE_V2_MAX_GROUPS */
#define PB_RSP_ROWS    (PB_RSP_BLOCKS * 8u)
#define PB_RSP_BB      400u  /* worst-case block bytes (6-bit) */
#define PB_RSP_GCOLS   64u   /* PEBBLE_V2_GROUP_COLS */
#define PB_RSP_RAW_OFF (PB_RSP_ROWS * 2304u) /* scale section offset in s_raw */

static uint8_t *s_blk;   /* PB_RSP_GROUPS*PB_RSP_BLOCKS*PB_RSP_BB, 16-aligned */
static uint8_t *s_raw;   /* PB_RSP_ROWS rows of codes (<=2304 B) + scales */
static int32_t *s_out;   /* PB_RSP_GROUPS*PB_RSP_BLOCKS*8 */
static int8_t  *s_xq;    /* 4 planes x PB_MAX_COLS quantized activations */
static uint8_t *s_k;     /* per (block,row,group) scale-up exponent k, 0..10 */
static bool     s_ready;
#endif
static uint32_t s_commands, s_ticks;

#if PEBBLE_RSP
static void *rsp_zalloc(size_t n)
{
    void *p;
#ifdef T64_GUEST
    p = memalign(16, (n + 15u) & ~(size_t)15u);
#else
    if (posix_memalign(&p, 16u, n ? n : 1u) != 0)
        return NULL;
#endif
    if (p)
        memset(p, 0, n);
    return p;
}

/* T64TIL03 plane byte b from the 64 unsigned codes of one group
 * (byte_fields layout, pebble_v2_tile.c / scripts/pebble_gemv_v2.py). The
 * pack's own row packing (4-per-3 bytes for 6-bit, 8-per-5 for 5-bit,
 * 2-per-byte for 4-bit) is different, so the codes are decoded and
 * re-encoded, not copied. */
static uint8_t rsp_plane_byte(int bits, const uint8_t *u, uint32_t b)
{
    if (bits == 6)
        return (uint8_t)(u[b]
                         | ((u[48u + (b & 15u)] >> (2u * (b >> 4))) & 3u) << 6);
    if (bits == 5) {
        if (b < 24u)
            return (uint8_t)(u[b] | ((u[40u + b] & 0x7u) << 5));
        const uint32_t i = b - 24u;
        return (uint8_t)(u[b]
                         | (((u[56u + (i & 7u)] >> (i >> 3)) & 1u) << 5)
                         | ((u[40u + i] & 3u) << 6));
    }
    return (uint8_t)(u[b] | (u[32u + b] << 4));
}
#endif

void pb_rsp_init(void)
{
#if PEBBLE_RSP
    if (s_ready)
        return;
    s_blk = rsp_zalloc(PB_RSP_GROUPS * PB_RSP_BLOCKS * PB_RSP_BB);
    s_raw = rsp_zalloc(PB_RSP_RAW_OFF + PB_RSP_ROWS * 76u);
    s_out = rsp_zalloc(PB_RSP_GROUPS * PB_RSP_BLOCKS * 8u * sizeof(int32_t));
    s_xq  = rsp_zalloc(4u * PB_MAX_COLS);
    s_k   = rsp_zalloc(PB_RSP_ROWS * PB_RSP_GROUPS);
    s_ready = (s_blk && s_raw && s_out && s_xq && s_k);
#ifdef T64_GUEST
    if (s_ready)
        pebble_v2_init();
#endif
#endif
}

uint32_t pb_rsp_commands(void) { return s_commands; }
uint32_t pb_rsp_ticks(void) { return s_ticks; }

bool pb_rsp_matvec(pb_model *m, const pb_entry *e, const float *x, float *y)
{
#if PEBBLE_RSP
    const uint32_t rows = e->rows, cols = e->cols, pad = e->cols_padded;
    const uint32_t groups = pad / PB_RSP_GCOLS;
    const uint32_t row_codes = (pad * e->bits + 7u) / 8u;
    const uint32_t row_scales = groups * 2u;
    const uint32_t nb_bytes = (uint32_t)pebble_v2_nbytes((int)e->bits);
    const uint32_t bb = (uint32_t)pebble_v2_block_bytes((int)e->bits);

    if (!s_ready)
        pb_rsp_init();
    if (!s_ready || m->h.group != PB_RSP_GCOLS || groups * PB_RSP_GCOLS != pad)
        return false;

    for (uint32_t i = 0; i < rows; i++)
        y[i] = 0.0f;

    for (uint32_t g0 = 0; g0 < groups; g0 += PB_RSP_GROUPS) {
        const uint32_t gn = groups - g0 < PB_RSP_GROUPS ? groups - g0
                                                       : PB_RSP_GROUPS;
        for (uint32_t r0 = 0; r0 < rows; r0 += PB_RSP_ROWS) {
            uint32_t n = rows - r0;
            if (n > PB_RSP_ROWS) n = PB_RSP_ROWS;
            const uint32_t nb = (n + 7u) / 8u;

            if (!m->read(m->io, m->h.data_off + e->code_off + r0 * row_codes,
                         s_raw, n * row_codes))
                return false;
            if (!m->read(m->io,
                         m->h.data_off + e->scale_off + r0 * row_scales,
                         s_raw + PB_RSP_RAW_OFF, n * row_scales))
                return false;
            m->bytes_read += (uint64_t)n * (row_codes + row_scales);

            /* T64TIL03 block: byte planes (plane b = byte b of rows 0..7)
             * then eight big-endian FP16 scales. The pack row packing differs
             * from the plane packing, so each row's 64 codes are decoded with
             * the same pb_code_at the CPU path uses and re-encoded. Rows past
             * `rows` stay zero: zero scale makes their outputs zero and they
             * are discarded. */
            const int bias = pebble_v2_bias((int)e->bits);
            for (uint32_t b = 0; b < nb; b++) {
                for (uint32_t g = 0; g < gn; g++) {
                    uint8_t *dst = s_blk + ((size_t)g * nb + b) * bb;
                    memset(dst, 0, bb);
                    for (int r = 0; r < 8; r++) {
                        const uint32_t src = r0 + 8u * b + (uint32_t)r;
                        if (src >= rows)
                            continue;
                        const uint8_t *cr = s_raw + (size_t)(src - r0) * row_codes
                                            + (size_t)(g0 + g) * nb_bytes;
                        const uint8_t *sr = s_raw + PB_RSP_RAW_OFF
                                            + (size_t)(src - r0) * row_scales
                                            + 2u * (g0 + g);
                        uint8_t u[64];
                        for (uint32_t c = 0; c < 64u; c++)
                            u[c] = (uint8_t)(pb_code_at(cr, e->bits, c)
                                             + bias);
                        for (uint32_t j = 0; j < nb_bytes; j++)
                            dst[(size_t)j * 8u + (size_t)r] =
                                rsp_plane_byte((int)e->bits, u, j);
                        /* Encode the row's FP16 scale x2^k (k = min(10,
                         * 30-e)): the kernel's (dot*M')>>20 truncation then
                         * lands 2^k times finer in y (divided back out per
                         * row in the recombine). k varies with e because the
                         * fp16 exponent must stay <= 30. */
                        const uint16_t sv =
                            (uint16_t)((uint16_t)(sr[0] << 8) | sr[1]);
                        if ((sv >> 15u) != 0u || ((sv >> 10u) & 31u) < 14u)
                            return false; /* CPU fallback */
                        uint32_t k = 30u - ((sv >> 10u) & 31u);
                        if (k > 10u)
                            k = 10u;
                        s_k[((size_t)(b * PB_RSP_GROUPS + g) * 8u + (uint32_t)r)] =
                            (uint8_t)k;
                        const uint16_t sv2 =
                            (uint16_t)((((sv >> 10u) & 31u) + k) << 10u)
                            | (sv & 1023u);
                        dst[8u * nb_bytes + 2u * (uint32_t)r] =
                            (uint8_t)(sv2 >> 8u);
                        dst[8u * nb_bytes + 2u * (uint32_t)r + 1u] =
                            (uint8_t)(sv2 & 0xffu);
                    }
                }
            }

            /* Four-plane Q5 decomposition of this slice's activations (see
             * the contract note at the top). S is the slice's own scale so
             * one large element does not coarsen the rest; each plane
             * re-quantizes the residual left by the previous ones, refining
             * the step by 32. Padding columns (col >= cols) are exactly
             * zero in every plane. */
            float max_abs = 0.0f;
            for (uint32_t c = 0; c < gn * PB_RSP_GCOLS; c++) {
                const uint32_t col = (size_t)g0 * PB_RSP_GCOLS + c;
                if (col >= cols)
                    continue;
                const float a = fabsf(x[col]);
                if (a > max_abs)
                    max_abs = a;
            }
            const float s = max_abs > 0.0f ? 16.0f / max_abs : 16.0f;
            for (uint32_t c = 0; c < gn * PB_RSP_GCOLS; c++) {
                const uint32_t col = (size_t)g0 * PB_RSP_GCOLS + c;
                float r = col < cols ? x[col] : 0.0f;
                float step = s;
                for (int k = 0; k < 4; k++) {
                    int q = (int)lrintf(r * step);
                    if (q > 16) q = 16;
                    else if (q < -16) q = -16;
                    s_xq[(size_t)k * PB_MAX_COLS + c] = (int8_t)q;
                    r -= (float)q / step;
                    step *= 32.0f;
                }
            }

            /* Run the four planes over the same blocks (the dot is linear
             * in x); plane p recombines with 1/(32^(p+1) * S * 2^k_row) —
             * the 2^k_row compensates the per-row scale encoding above,
             * which makes the kernel's (dot*M')>>20 truncation 2^k finer
             * in y. */
            float factor = 1.0f / (32.0f * s);
            for (int p = 0; p < 4; p++) {
                const uint32_t t0 = TICKS_READ();
                const int8_t *xk = s_xq + (size_t)p * PB_MAX_COLS;
#ifdef T64_GUEST
                if (pebble_v2_run((int)e->bits, s_blk, nb, gn,
                                  xk, s_out) != 0) {
                    s_ticks += TICKS_READ() - t0;
                    return false;
                }
#else
                for (uint32_t g = 0; g < gn; g++)
                    for (uint32_t b = 0; b < nb; b++)
                        pebble_v2_ref_block((int)e->bits,
                                            s_blk + ((size_t)g * nb + b) * bb,
                                            xk + PB_RSP_GCOLS * g,
                                            s_out + ((size_t)g * nb + b) * 8u);
#endif
                s_ticks += TICKS_READ() - t0;
                s_commands++;

                /* Combine: each (row,group) result carries its own 2^k
                 * scale-up encoding, undone per group here. */
                for (uint32_t b = 0; b < nb; b++) {
                    for (int r = 0; r < 8; r++) {
                        const uint32_t row = r0 + 8u * b + (uint32_t)r;
                        if (row >= rows)
                            break;
                        float acc = 0.0f;
                        for (uint32_t g = 0; g < gn; g++)
                            acc += (float)s_out[((size_t)g * nb + b) * 8u
                                                + (uint32_t)r]
                                   * ldexpf(1.0f,
                                            -(int)s_k[((size_t)(b * PB_RSP_GROUPS
                                                                  + g) * 8u
                                                         + (uint32_t)r)])
                                   * factor;
                        y[row] += acc;
                    }
                }
                factor /= 32.0f;
            }
        }
    }
    return true;
#else
    (void)m; (void)e; (void)x; (void)y;
    return false;
#endif
}
