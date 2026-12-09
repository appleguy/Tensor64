/* Pebble-25M demo RSP path: the large matrix products on the RSP tile GEMV v3.
 *
 * The pack is a T64TIL03 variant (header flag bit 3): every 8-row x 64-column
 * block is a 416-byte record, 384 B of six-bit byte planes (lane = row) and
 * 32 B of per-row big-endian FP32 scales, laid out group-major:
 *
 *     record(g, b) at code_off + (g * nblocks + b) * 416, scales at +384
 *
 * PEBBLE_TIL04=1 selects the T64TIL04 layout (header flag bit 4): the same
 * 384 B of planes, but the tail is 16 B of big-endian FP16 scales and the
 * record stride is 400.  The CPU expands each half to the exact FP32 the
 * TIL03 pack held (the converter guarantees the round trip).
 *
 * so the guest streams one monotonic address range per token: no per-slice
 * decode/re-encode (the old v2 path spent ~40 s/token doing exactly that).
 * One RSPQ command runs one group: the overlay stages six code blocks at a time
 * (pitch 416), runs the v3 kernel on three wider digits and fuses them to
 * one signed 32-bit dot per row. The default also relays the scale tails
 * with the dots, keeping the weight ring DMA-only. PEBBLE_WIDE=0 retains
 * the four-plane int16 path for A/B.
 *
 * The wide path preserves N = round(2^15*S*x) using
 * N = h*8192 + m*64 + l, with h,m in [-64,64] and l in [-32,31].
 * The FP32 scale and accumulation order are unchanged. The wide dot also
 * handles the pathological +32768 legacy plane-dot wrap without truncation.
 *
 * Two stages are kept when memory allows: the next group is read from the cart
 * and quantized while the RSP still runs the previous one, and the command for
 * the next group is queued before the previous group is recombined.  The RSP is
 * then hidden under the CPU's own work instead of adding to it (PEBBLE_RSP_
 * OVERLAP=0 restores the strictly sequential pass for A/B timing).
 *
 * Legacy four-plane fixed-point contract:
 * with S = 16/max|x| over the group's 64 columns,
 *
 *   q1 = round(S*x),                r1 = x - q1/S
 *   q2 = round(32*S*r1),            r2 = r1 - q2/(32*S)
 *   q3 = round(1024*S*r2),          r3 = r2 - q3/(1024*S)
 *   q4 = round(32768*S*r3)
 *   x ~= (q1 + q2/32 + q3/1024 + q4/32768) / S   (error <= max|x| / 2^20)
 *
 * The dot is linear in x, so for one row and group
 *
 *   sum_c (u_c - 32) * x_c ~= (d1 + d2/32 + d3/1024 + d4/32768) / S
 *
 * with d_p the kernel's int16 dot for plane p, and the CPU adds
 * dot * scale / 1024 — the same quantity the CPU path computes, up to the
 * fixed-point rounding and the residual quantization.
 *
 * Guest: the real RSPQ overlay. Host: the identical plane decode + dot on the
 * CPU, so `make rsp` still builds and host parity compares token ids. */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>

#include "pebble_rsp.h"
#include "pebble_internal.h"

#ifndef PEBBLE_RSP_OVERLAP
#define PEBBLE_RSP_OVERLAP 1
#endif
#ifndef PEBBLE_RSP_AHEAD
#define PEBBLE_RSP_AHEAD 1
#endif
#ifndef PEBBLE_TIMELINE
#define PEBBLE_TIMELINE 0
#endif

#if PEBBLE_RSP
#include <malloc.h>
#ifdef T64_GUEST
#include "pebble_v3_wrap.h"
#endif

#define PB3_GROUP   64u    /* group columns (pack group) */
#if PEBBLE_W5
#define PB3_REC     PB_TIL05_REC  /* 320 B five-bit planes, scales resident */
#define PB3_CODE    320u   /* code bytes the RSP stages per record */
#elif PEBBLE_TIL04
#define PB3_REC     PB_TIL04_REC  /* 384 B planes + 8 FP16 scales */
#define PB3_CODE    384u
#else
#define PB3_REC     PB_TIL03_REC  /* 384 B planes + 8 FP32 scales */
#define PB3_CODE    384u
#endif
#if PEBBLE_W5 && !PEBBLE_SCALES_RESIDENT
#error PEBBLE_W5 packs preload the scales (set PEBBLE_SCALES_RESIDENT=1)
#endif
#if PEBBLE_WIDE
#define PB3_X16     384u   /* 3 x 64 BE i16 */
#else
#define PB3_X16     512u   /* 4 planes x 64 big-endian int16 */
#endif
#ifndef PEBBLE_RECOMB_SKIP
#define PEBBLE_RECOMB_SKIP 0
#endif

#if PEBBLE_WIDE && (!PEBBLE_SCALE_DMA || PEBBLE_SCALES_RESIDENT)
#define PB3_OUT_REC 32u    /* signed high vector, unsigned low vector */
#else
#define PB3_OUT_REC 64u    /* legacy dots, or wide dots + 32-byte scale tail */
#endif
#if PEBBLE_EXACT_FIT && !PEBBLE_TIL04
#error PEBBLE_EXACT_FIT requires the T64TIL04 record layout
#endif
#if PEBBLE_SCALE_DMA && !PEBBLE_WIDE
#error Scale relay needs the wide output ABI
#endif
/* Per-layer mixed activation digits: with PEBBLE_D2=1 a tensor selected in
 * PEBBLE_D2_MASK runs the wide GEMV on two digits, N = h*8192 + m*64 (the low
 * digit is dropped), and the RSP command skips the final pass.  The mask bit
 * order is pb3_d2_names below; a pack reorder cannot move the cut. */
#ifndef PEBBLE_D2
#define PEBBLE_D2 0
#endif
#ifndef PEBBLE_D2_MASK
#define PEBBLE_D2_MASK 0u
#endif
#define PB3_D2_TENSORS 21u
#define PB3_SLOTS   3u     /* read ahead, on the RSP, recombining; 1 = sequential */
#define PB3_PF_BOUNDARY 1u /* groups of the next tensor queued at a matvec end */

static uint8_t *s_grp[PB3_SLOTS];  /* one group's records, largest tensor */
static const uint8_t *s_src[PB3_SLOTS]; /* group bytes submitted: s_grp or a resident tensor */
static const pb_entry *s_succ[96]; /* execution-order successor per tensor id */
static const pb_model *s_chain_model;
static const pb_entry *s_pf_e;     /* tensor whose group 0..n-1 are queued   */
static uint32_t s_pf_n;
static uint8_t *s_out[PB3_SLOTS];  /* one group's dots: nblocks * 64 B */
static uint8_t *s_x16[PB3_SLOTS];  /* activation packet, big-endian */
static float    s_inv_s[PB3_SLOTS];/* per-group activation scale, for recombine */
static int      s_ring[PB3_SLOTS]; /* read-ahead ring slot feeding this stage */
static uint32_t s_slots;           /* slots actually allocated */
static bool     s_ready;

/* Mask bit i selects pb3_d2_names[i]: 12 Mamba in/out projections (blocks
 * 0,1,2,4,5,6), 8 attention matvecs (blocks 3,7), then the tied wte/lm_head. */
static const char *const pb3_d2_names[PB3_D2_TENSORS] = {
    "blocks.0.mixer.in_proj.weight",  "blocks.0.mixer.out_proj.weight",
    "blocks.1.mixer.in_proj.weight",  "blocks.1.mixer.out_proj.weight",
    "blocks.2.mixer.in_proj.weight",  "blocks.2.mixer.out_proj.weight",
    "blocks.3.fc1.weight", "blocks.3.fc2.weight",
    "blocks.3.wqkv.weight", "blocks.3.wo.weight",
    "blocks.4.mixer.in_proj.weight",  "blocks.4.mixer.out_proj.weight",
    "blocks.5.mixer.in_proj.weight",  "blocks.5.mixer.out_proj.weight",
    "blocks.6.mixer.in_proj.weight",  "blocks.6.mixer.out_proj.weight",
    "blocks.7.fc1.weight", "blocks.7.fc2.weight",
    "blocks.7.wqkv.weight", "blocks.7.wo.weight",
    "wte.weight",
};

static uint32_t pb3_d2_mask(void)
{
#if PEBBLE_D2 && !defined(T64_GUEST)
    /* Host search: PB_D2_MASK lets one binary cover every candidate mask. */
    static uint32_t cached;
    static bool read_env;
    if (!read_env) {
        const char *s = getenv("PB_D2_MASK");
        cached = s ? (uint32_t)strtoul(s, NULL, 16) : (uint32_t)PEBBLE_D2_MASK;
        read_env = true;
    }
    return cached;
#else
    return (uint32_t)PEBBLE_D2_MASK;
#endif
}

static bool pb3_two_digits(const pb_entry *e)
{
    uint32_t mask;
    if (!PEBBLE_D2)
        return false;
    mask = pb3_d2_mask();
    if (mask == 0u)
        return false;
    for (uint32_t i = 0; i < PB3_D2_TENSORS; i++)
        if ((mask & (1u << i)) != 0u && strcmp(e->name, pb3_d2_names[i]) == 0)
            return true;
    return false;
}

#if !(PEBBLE_RSP && PEBBLE_STREAM)
#define pb_stream_take(m, e, g, b, r) \
    ((void)(m), (void)(e), (void)(g), (void)(b), *(r) = -1, (const uint8_t *)NULL)
#define pb_stream_release(r) ((void)(r))
#define pb_stream_tensor_done(m, e) ((void)(m), (void)(e))
#endif
#endif
static uint32_t s_commands, s_ticks;
static uint64_t s_stage_ticks, s_recomb_ticks, s_submit_ticks;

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

#ifndef T64_GUEST
static uint16_t rd_be16(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

#endif

static inline void wr_be16(uint8_t *p, int v)
{
#ifdef T64_GUEST
    /* Every packet and lane is aligned. Avoid guest byte stores. */
    *(int16_t *)p = (int16_t)v;
#else
    p[0] = (uint8_t)((uint16_t)v >> 8);
    p[1] = (uint8_t)((uint16_t)v & 0xFFu);
#endif
}

/* The RSP returns big-endian int16 dots; the scale tails are big-endian FP32.
 * The guest is big-endian, so native halfword and float loads are exact and
 * one instruction each; the little-endian host keeps the byte readers. */
#ifdef T64_GUEST
#define PB3_LD16(p)  (*(const int16_t *)(p))
#define PB3_LDF32(p) (*(const float *)(p))
#else
#define PB3_LD16(p)  ((int16_t)rd_be16(p))
#define PB3_LDF32(p) pb_f32_from_be(pb_be32(p))
#endif

/* Round to nearest (ties to even) in one FP convert.  The guest's libm
 * lrintf is an out-of-line call; cvt.w.s uses the FPU's default rounding. */
static inline int32_t pb3_round(float v)
{
#ifdef T64_GUEST
    float t;
    int32_t n;
    __asm__("cvt.w.s %0,%1" : "=f"(t) : "f"(v));
    __asm__("mfc1 %0,%1" : "=r"(n) : "f"(t));
    return n;
#else
    return (int32_t)lrintf(v);
#endif
}

/* The matvec order is fixed for a token, so every tensor has one successor:
 * per layer, either wqkv -> wo -> fc1 -> fc2 (attention) or in -> out (mamba),
 * then the next layer, after the last layer the lm head, and the lm head wraps
 * to the first matrix of the next token.  Used to read the next tensor's first
 * groups while the CPU does the work between two matvecs. */
static void pb3_chain(pb_model *m)
{
    static const uint8_t attn[] = { PB_SLOT_WQKV, PB_SLOT_WO, PB_SLOT_FC1, PB_SLOT_FC2 };
    static const uint8_t mamba[] = { PB_SLOT_IN, PB_SLOT_OUT };
    const uint8_t *order;
    uint32_t n;
    int32_t prev = -1, first = -1;

    memset(s_succ, 0, sizeof s_succ);
    s_chain_model = m;
    for (uint32_t l = 0; l < m->h.n_layers; l++) {
        if (pb_layer_is_attn(&m->h, l)) {
            order = attn;
            n = sizeof attn / sizeof attn[0];
        } else {
            order = mamba;
            n = sizeof mamba / sizeof mamba[0];
        }
        for (uint32_t k = 0; k < n; k++) {
            int32_t id = m->idx[l][order[k]];
            if (id < 0 || (uint32_t)id >= m->h.tensor_count)
                continue;
            if (first < 0)
                first = id;
            if (prev >= 0)
                s_succ[prev] = &m->tensors[id];
            prev = id;
        }
    }
    if (prev >= 0 && m->idx_wte >= 0 && (uint32_t)m->idx_wte < m->h.tensor_count) {
        s_succ[prev] = &m->tensors[m->idx_wte];
        s_succ[m->idx_wte] = first >= 0 ? &m->tensors[first]
                                        : &m->tensors[m->idx_wte];
    }
}

const pb_entry *pb_rsp_successor(const pb_entry *e)
{
    if (!s_chain_model || !e || e < s_chain_model->tensors ||
        e >= s_chain_model->tensors + s_chain_model->h.tensor_count)
        return NULL;
    return s_succ[e - s_chain_model->tensors];
}

/* The first matvec of a token: the first layer's input projection. */
const pb_entry *pb_rsp_first(const pb_model *m)
{
    for (uint32_t l = 0; l < m->h.n_layers; l++) {
        int32_t id;
        if (pb_layer_is_attn(&m->h, l))
            id = m->idx[l][PB_SLOT_WQKV];
        else
            id = m->idx[l][PB_SLOT_IN];
        if (id >= 0 && (uint32_t)id < m->h.tensor_count)
            return &m->tensors[id];
    }
    return NULL;
}

/* One slot holds one group of the largest quantized tensor of this model:
 * in_proj is 2707 rows, so 339 records = 141,024 B and 21,696 B of dots.
 * The stream ring reads groups in place, so only slot 0's staging copy is
 * allocated up front; the fallback path allocates 1..2 on first use, which
 * leaves their group bytes to the PI ring. */
static uint32_t s_grp_rec;

static uint8_t *pb3_grp(uint32_t slot)
{
    if (!s_grp[slot] && s_grp_rec != 0u)
        s_grp[slot] = rsp_zalloc(s_grp_rec);
    return s_grp[slot];
}

static bool pb3_alloc_slot(uint32_t slot, uint32_t rec, uint32_t out)
{
    s_grp_rec = rec;
    s_grp[slot] = NULL;
    s_out[slot] = rsp_zalloc(out);
    s_x16[slot] = rsp_zalloc(PB3_X16);
    if (s_out[slot] && s_x16[slot]) {
        /* RSP DMA owns these bytes until each fence. Discard the allocator's
         * initial zero-fill before it could be evicted over a DMA result. */
        data_cache_hit_writeback_invalidate(s_out[slot], out);
        return true;
    }
    free(s_grp[slot]);
    free(s_out[slot]);
    free(s_x16[slot]);
    s_grp[slot] = s_out[slot] = s_x16[slot] = NULL;
    return false;
}

static bool pb3_alloc(pb_model *m)
{
    uint32_t max_rec = 0, max_out = 0, want;
    for (uint32_t i = 0; i < m->h.tensor_count; i++) {
        const pb_entry *e = &m->tensors[i];
        uint32_t nb, rec, out;
        if (e->kind != 0u)
            continue;
        nb = (e->rows + 7u) / 8u;
        rec = nb * pb_rec_bytes(e, false);
        out = nb * PB3_OUT_REC;
        if (rec > max_rec) max_rec = rec;
        if (out > max_out) max_out = out;
    }
    if (max_rec == 0u)
        return false;
    if (s_slots != 0u)
        return true;

    want = PEBBLE_RSP_OVERLAP ? PB3_SLOTS : 1u;
    s_slots = 0;
    for (uint32_t slot = 0; slot < want; slot++)
        if (pb3_alloc_slot(slot, max_rec, max_out))
            s_slots = slot + 1u;
        else
            break;             /* keep the slots that fit, sequential if 1 */
    if (s_slots != 0u)
        pb3_chain(m);
    for (uint32_t i = 0; i < PB3_SLOTS; i++)
        s_ring[i] = -1;
    return s_slots != 0u;
}

#ifndef T64_GUEST
/* Host reference: exactly the dots the overlay produces, from the same
 * records and the same x16 planes (plane byte layout: 48 byte planes, lane =
 * row; byte b = u[b] | 2 bits of u[48 + (b & 15)] at bit 2*(b >> 4)). */
static void pb3_ref(const uint8_t *grp, uint32_t nblocks, const uint8_t *x16,
                    uint8_t *out, bool tail, bool two, uint32_t bits)
{
    const uint32_t rec = bits == 4u
        ? (tail ? 128u : 256u) : (tail ? PB_TIL04_TAIL_REC : PB3_REC);
    const uint32_t code_off = tail ? PB_TIL04_TAIL_CODE : PB3_CODE;
    const int bias = bits == 4u ? 8 : PB_REC_BIAS;
    for (uint32_t b = 0; b < nblocks; b++) {
        const uint8_t *blk = grp + (size_t)b * rec;
        uint8_t u[8][64];
        memset(u, 0, sizeof u);
#if PEBBLE_TIL06
        if (bits == 4u) {
            /* 32 planes (16 in the tail): low nibble column p, high nibble
             * p+32 (tail: p+16), stored u = code + 8. */
            const uint32_t planes = tail ? 16u : 32u;
            for (uint32_t q = 0; q < planes; q++)
                for (uint32_t r = 0; r < 8u; r++) {
                    const uint8_t v = blk[8u * q + r];
                    u[r][q] = v & 0x0Fu;
                    u[r][q + planes] = v >> 4;
                }
        } else
#endif
#if PEBBLE_W5
        if (tail) {
            /* 24 planes: columns 0..23 in the low five bits; column 24+j as
             * d0 in plane j bits 5..7 and d1 in plane 8+j bits 5..6
             * (u = d0 + 8*d1). */
            for (uint32_t q = 0; q < 24u; q++)
                for (uint32_t r = 0; r < 8u; r++)
                    u[r][q] = blk[8u * q + r] & 0x1Fu;
            for (uint32_t q = 0; q < 8u; q++)
                for (uint32_t r = 0; r < 8u; r++)
                    u[r][24u + q] =
                        (uint8_t)((blk[8u * q + r] >> 5) & 7u) |
                        (uint8_t)(((blk[8u * (8u + q) + r] >> 5) & 3u) << 3);
        } else {
            /* 40 planes: columns 0..39 in the low five bits; columns 40..63
             * as d0 (planes 0..23 bits 5..7) + 8*d1 (planes 24..39 bits 5..6,
             * with the columns 56..63 d1 bits in bit 7 of planes 24..39). */
            for (uint32_t q = 0; q < 40u; q++)
                for (uint32_t r = 0; r < 8u; r++)
                    u[r][q] = blk[8u * q + r] & 0x1Fu;
            for (uint32_t j = 0; j < 24u; j++) {
                for (uint32_t r = 0; r < 8u; r++) {
                    const uint8_t d0 = (blk[8u * j + r] >> 5) & 7u;
                    uint8_t d1;
                    if (j < 8u)
                        d1 = (blk[8u * (24u + j) + r] >> 5) & 3u;
                    else if (j < 16u)
                        d1 = (blk[8u * (32u + j - 8u) + r] >> 5) & 3u;
                    else
                        d1 = (uint8_t)((blk[8u * (24u + j - 16u) + r] >> 7) & 1u)
                           | (uint8_t)(((blk[8u * (32u + j - 16u) + r] >> 7) & 1u) << 1);
                    u[r][40u + j] = (uint8_t)(d0 | (d1 << 3));
                }
            }
        }
#else
        if (tail) {
            /* 24 planes: columns 0..23 in the low six bits; columns 24..31
             * as the three 2-bit fields of the same planes. */
            for (uint32_t q = 0; q < 24u; q++)
                for (uint32_t r = 0; r < 8u; r++) {
                    uint8_t v = blk[8u * q + r];
                    u[r][q] = v & 0x3Fu;
                    u[r][24u + (q & 7u)] |=
                        (uint8_t)(((v >> 6) & 3u) << (2u * (q >> 3)));
                }
        } else {
            for (uint32_t q = 0; q < 48u; q++)
                for (uint32_t r = 0; r < 8u; r++) {
                    uint8_t v = blk[8u * q + r];
                    u[r][q] = v & 0x3Fu;
                    u[r][48u + (q & 15u)] |=
                        (uint8_t)(((v >> 6) & 3u) << (2u * (q >> 4)));
                }
        }
#endif
#if PEBBLE_WIDE
        /* Independent oracle: reconstruct N before multiplying centered
         * codes. Deliberately do not model the RSP's MAC/limb arithmetic. */
        int32_t n[64];
        for (uint32_t c = 0; c < 64u; c++)
            n[c] = (int32_t)(int16_t)rd_be16(x16 + 2u * c) * 8192
                 + (int32_t)(int16_t)rd_be16(x16 + 128u + 2u * c) * 64
                 + (two ? 0
                        : (int32_t)(int16_t)rd_be16(x16 + 256u + 2u * c));
        for (uint32_t r = 0; r < 8u; r++) {
            int32_t acc = 0;
            for (uint32_t c = 0; c < 64u; c++)
                acc += ((int32_t)u[r][c] - bias) * n[c];
            wr_be16(out + PB3_OUT_REC * b + 2u * r, acc >> 16);
            wr_be16(out + PB3_OUT_REC * b + 16u + 2u * r,
                    (int32_t)((uint32_t)acc & 0xFFFFu));
        }
#if PEBBLE_SCALE_DMA && !PEBBLE_SCALES_RESIDENT
        memcpy(out + PB3_OUT_REC * b + 32u, blk + code_off,
               PB_REC_SCALE_BYTES);
#endif
#else
        for (uint32_t p = 0; p < 4u; p++) {
            const uint8_t *xp = x16 + 128u * p;
            for (uint32_t r = 0; r < 8u; r++) {
                int32_t acc = 0;
                for (uint32_t c = 0; c < 64u; c++)
                    acc += ((int32_t)u[r][c] - bias) *
                           (int32_t)(int16_t)rd_be16(xp + 2u * c);
                wr_be16(out + 64u * b + 16u * p + 2u * r, (int)acc);
            }
        }
#endif
    }
}

/* Host "RSP": the reference runs in pb3_wait, so the driver's overlap order is
 * the same code on both sides and host parity exercises it. */
static const uint8_t *h_grp;
static const uint8_t *h_x16;
static uint8_t *h_out;
static uint32_t h_nblocks;
static bool h_tail;
static bool h_two;
static uint32_t h_bits;
static bool h_pending;
#endif

static int pb3_submit(const uint8_t *grp, uint32_t nblocks, const uint8_t *x16,
                      uint8_t *out, bool tail, bool two, uint32_t bits)
{
#ifdef T64_GUEST
    if (tail)
        return two ? pebble_v3_submit_tail_2d(grp, nblocks, x16, out, bits)
                   : pebble_v3_submit_tail(grp, nblocks, x16, out, bits);
    return two ? pebble_v3_submit_2d(grp, nblocks, x16, out, bits)
               : pebble_v3_submit(grp, nblocks, x16, out, bits);
#else
    h_grp = grp;
    h_x16 = x16;
    h_out = out;
    h_nblocks = nblocks;
    h_tail = tail;
    h_two = two;
    h_bits = bits;
    h_pending = true;
    return 0;
#endif
}

static void pb3_wait(void)
{
#ifdef T64_GUEST
    pebble_v3_wait();
#else
    if (h_pending) {
        pb3_ref(h_grp, h_nblocks, h_x16, h_out, h_tail, h_two, h_bits);
        h_pending = false;
    }
#endif
}

static const uint8_t *pb3_fallback(pb_model *m, const pb_entry *e,
                                   uint32_t g, uint8_t *grp, uint32_t grp_bytes)
{
    const uint32_t full = ((e->rows + 7u) / 8u) * pb_rec_bytes(e, false);
    const uint32_t off = m->h.data_off + e->code_off + g * full;
    if (!grp || !m->read(m->io, off, grp, grp_bytes))
        return NULL;
    m->bytes_read += grp_bytes;
    /* With three slots the next buffer holds a finished group. The
     * read-ahead ring schedules this itself when configured. */
    if (m->prefetch && s_slots == PB3_SLOTS &&
        g + 1u < e->cols_padded / PB3_GROUP &&
        !(e == s_pf_e && g + 1u < s_pf_n) &&
        !(PEBBLE_RSP && PEBBLE_STREAM)) {
        uint8_t *nx_grp = pb3_grp((g + 1u) % PB3_SLOTS);
        if (nx_grp)
            m->prefetch(m->io, off + grp_bytes, nx_grp, grp_bytes);
    }
    return grp;
}

static const uint8_t *pb3_weights(pb_model *m, const pb_entry *e, uint32_t g,
                                  uint8_t *grp, uint32_t grp_bytes, int *ring)
{
    *ring = -1;
    if (m->map) {
        uint32_t whole = 0;
        const uint8_t *base = m->map(m->io, e, &whole);
        const uint32_t rel = g * (((e->rows + 7u) / 8u) * pb_rec_bytes(e, false));
        if (base && (uint64_t)rel + grp_bytes <= whole)
            return base + (size_t)rel;
    }
    const uint8_t *stage = pb_stream_take(m, e, g, grp_bytes, ring);
    return stage ? stage : pb3_fallback(m, e, g, grp, grp_bytes);
}

/* Build the selected activation packet. S is local to the 64 columns;
 * padding columns are exactly zero in every plane. */
static float pb3_pack_x(const pb_entry *e, const float *x, uint32_t g,
                        uint8_t *x16, bool two)
{
#if PEBBLE_CPU_WORK_SKIP
    /* Calibration probe: keep the ring pump cadence, drop the float work. */
    (void)e; (void)g; (void)x16; (void)two;
    for (uint32_t c = 0; c < PB3_GROUP; c += 16u)
        pb_stream_pump();
    return 1.0f;
#else
    const uint32_t cols = e->cols;
    const uint32_t base_col = g * PB3_GROUP;
    float max_abs = 0.0f;
    float s;

    for (uint32_t c = 0; c < PB3_GROUP; c++) {
        const uint32_t col = base_col + c;
        const float a = col < cols ? fabsf(x[col]) : 0.0f;
        if (a > max_abs)
            max_abs = a;
        if ((c & 15u) == 15u)
            pb_stream_pump();
    }
    s = max_abs > 0.0f ? 16.0f / max_abs : 16.0f;
    {
        const float gs = s * 32768.0f;
        for (uint32_t c = 0; c < PB3_GROUP; c++) {
            const uint32_t col = base_col + c;
            const float xv = col < cols ? x[col] : 0.0f;
            /* Preserve the legacy N and convert once in either mode. */
            const int32_t N = pb3_round(xv * gs);
#if PEBBLE_WIDE
            const int32_t hi = (N + 4096) >> 13;
            const int32_t rem = N - hi * 8192;
            const int32_t mid = (rem + 32) >> 6;
            wr_be16(x16 + 2u * c, hi);
            wr_be16(x16 + 128u + 2u * c, mid);
            if (!two)
                wr_be16(x16 + 256u + 2u * c, rem - mid * 64);
#else
            const int32_t q1 = (N + 16384) >> 15;
            int32_t rem = N - q1 * 32768;
            const int32_t q2 = (rem + 512) >> 10;
            rem -= q2 * 1024;
            const int32_t q3 = (rem + 16) >> 5;
            const int32_t q4 = rem - q3 * 32;
            wr_be16(x16 + 2u * c, q1);
            wr_be16(x16 + 128u + 2u * c, q2);
            wr_be16(x16 + 256u + 2u * c, q3);
            wr_be16(x16 + 384u + 2u * c, q4);
#endif
            if ((c & 15u) == 15u)
                pb_stream_pump();
        }
    }

    data_cache_hit_writeback(x16, PB3_X16);
    return 1.0f / s;
#endif /* PEBBLE_CPU_WORK_SKIP */
}

static bool pb3_stage(pb_model *m, const pb_entry *e, const float *x,
                      uint32_t g, uint8_t *grp, uint8_t *x16, float *inv_s,
                      const uint8_t **src, int *ring, bool two)
{
    const bool tail = pb_exact_tail_group(m, e, g);
    const uint32_t grp_bytes = ((e->rows + 7u) / 8u) * pb_rec_bytes(e, tail);
#if PEBBLE_SCALE_DMA
    *inv_s = pb3_pack_x(e, x, g, x16, two);
#endif
    const uint8_t *stage = pb3_weights(m, e, g, grp, grp_bytes, ring);
    if (!stage)
        return false;
#if PEBBLE_SCALE_DMA
    /* Only DMA touches the ring, but fallback and resident buffers may be
     * backed by cached CPU writes from arbitrary callbacks. */
    if (*ring < 0)
#else
    *inv_s = pb3_pack_x(e, x, g, x16, two);
#endif
        data_cache_hit_writeback((void *)stage, grp_bytes);
    *src = stage;
    return true;
}

#if PEBBLE_RSP_AHEAD && !(PEBBLE_RSP && PEBBLE_STREAM)
/* Queue the successor's first groups into the slots that just went idle.  The
 * cart then streams through the CPU work before the next matvec (norm, conv,
 * scan, sampler) instead of idling until the next stage asks for group 0. */
static void pb3_prefetch_next(pb_model *m, const pb_entry *e)
{
    const pb_entry *nx;
    uint32_t id, nblocks, grp_bytes, groups, issued = 0;

    s_pf_e = NULL;
    s_pf_n = 0;
    if (!m->prefetch || e < m->tensors || e >= m->tensors + m->h.tensor_count)
        return;
    id = (uint32_t)(e - m->tensors);
    nx = s_succ[id];
    if (!nx || nx->kind != 0u || !pb_rec_width_ok(nx))
        return;
    if (m->map) {
        uint32_t whole = 0;
        if (m->map(m->io, nx, &whole))
            return;                 /* resident: the bytes are already in RDRAM */
    }
    nblocks = (nx->rows + 7u) / 8u;
    grp_bytes = nblocks * pb_rec_bytes(nx, false);
    groups = nx->cols_padded / PB3_GROUP;
    /* Only the group the next matvec needs first.  cart_read()'s hit path
     * waits for the whole PI queue, so filling all three slots here would
     * hold the RSP idle until the last one lands; the in-matvec prefetch
     * fills the rest while the RSP works. */
    const uint32_t want = s_slots < PB3_PF_BOUNDARY ? s_slots : PB3_PF_BOUNDARY;
    for (uint32_t g = 0; g < want && g < groups; g++) {
        const uint32_t bytes = nblocks *
            pb_rec_bytes(nx, pb_exact_tail_group(m, nx, g));
        if (!m->prefetch(m->io, m->h.data_off + nx->code_off +
                         g * grp_bytes, pb3_grp(g), bytes))
            break;              /* queue full or unaligned: the rest waits */
        issued++;
    }
    if (issued != 0u) {
        s_pf_e = nx;
        s_pf_n = issued;
    }
}
#endif

/* Recombine: each row carries its own FP32 scale (the CPU path's fp16
 * scale / 1024, written exactly as fp32 here).  The four returned planes are
 * the digits of one fixed-point value: I = d1*2^15 + d2*2^10 + d3*2^5 + d4,
 * (or pre-fused on the RSP in wide mode). I * 2^-25 * scale * inv_s
 * is the row's contribution. */
#if PEBBLE_WIDE
#define PB3_INT_DOT(q) ((int32_t)PB3_LD16(q) * 65536 \
                       + (int32_t)(uint16_t)PB3_LD16((q) + 16u))
#else
#define PB3_INT_DOT(q) ((int32_t)PB3_LD16(q) * 32768 \
                       + (int32_t)PB3_LD16((q) + 16u) * 1024 \
                       + (int32_t)PB3_LD16((q) + 32u) * 32 \
                       + (int32_t)PB3_LD16((q) + 48u))
#endif
#ifndef PEBBLE_PACK_PROBE
#define PEBBLE_PACK_PROBE 0
#endif
#ifndef PEBBLE_RECOMB_NOSCALE
#define PEBBLE_RECOMB_NOSCALE 0
#endif
#if PEBBLE_RECOMB_NOSCALE
/* Timing probe only: drop the per-row scale load/convert so the run shows how
 * much of recombine is FP-scale math versus out/scales/y memory traffic.
 * Numerics are wrong by design; use the timings only. */
#define PB3_SCALE_AT(sc, r) 1.0f
#elif defined(PEBBLE_RECOMB_FASTSCALE) && PEBBLE_RECOMB_FASTSCALE
/* Branchless IEEE binary16 -> float for normal halves (1 <= exp <= 30).
 * Every real row scale in the current packs is in exp 14..25, so the
 * subnormal/zero/inf branches of pb_half_from_be never fire; dropping them
 * removes the per-row branch chain from the recombine inner loop.  Bit
 * identical to pb_half_from_be for every input this pack uses. */
static inline float pb_half_fast_be(uint16_t h)
{
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)(h & 0x8000u) << 16)
        | (((((uint32_t)h >> 10) & 0x1Fu) + 112u) << 23)
        | (((uint32_t)h & 0x3FFu) << 13);
    return v.f;
}
#define PB3_SCALE_AT(sc, r) pb_half_fast_be(pb_be16((sc) + 2u * (r)))
#elif defined(PEBBLE_RECOMB_NATIVE) && PEBBLE_RECOMB_NATIVE
/* One halfword load plus the branchless convert: the guest is big-endian, so
 * the scale word is already the FP16 payload.  Bit-identical to
 * pb_half_from_be for exp 1..30, and every row scale in the packs is exp
 * 14..25. */
static inline float pb_half_fast16(uint16_t h)
{
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)(h & 0x8000u) << 16)
        | (((((uint32_t)h >> 10) & 0x1Fu) + 112u) << 23)
        | (((uint32_t)h & 0x3FFu) << 13);
    return v.f;
}
#ifdef T64_GUEST
#define PB3_HALF_AT(p) (*(const uint16_t *)(p))
#else
#define PB3_HALF_AT(p) pb_be16(p)
#endif
#define PB3_SCALE_AT(sc, r) pb_half_fast16(PB3_HALF_AT((sc) + 2u * (r)))
#elif PEBBLE_TIL04
#define PB3_SCALE_AT(sc, r) pb_half_from_be(pb_be16((sc) + 2u * (r)))
#else
#define PB3_SCALE_AT(sc, r) PB3_LDF32((sc) + 4u * (r))
#endif
#define PB3_RECOMB_ROW(r, row) do { \
    const int32_t I_ = PB3_INT_DOT(dp + 2u * (r)); \
    y[(row)] += (float)I_ * c * PB3_SCALE_AT(scales, r); \
} while (0)

#ifndef PEBBLE_RECOMB_FIXED
#define PEBBLE_RECOMB_FIXED 0
#endif
#if PEBBLE_RECOMB_FIXED
/* Exact fixed-point recombine.  The FP16 record scale becomes Q28 with
 * integer shifts only ((1024+mantissa) << (exp+3)), which carries the
 * scale's full 11-bit mantissa, so the conversion is exact for every normal
 * half.  The dots then accumulate in int64 across the tensor's groups
 * (exact: both factors are integers) and the single float multiply per row
 * happens when the last group is recombined.  No FPU op runs per row inside
 * the group loop; the NOSCALE probe measured that path at ~38% of recombine,
 * and the remaining float multiply per row is hoisted out of the loop. */
#define PB_RECOMB_MAX_ROWS 2816u
static int64_t s_yi[PB_RECOMB_MAX_ROWS];

static inline int64_t pb_scale_q28(uint16_t h)
{
    /* h = sign | exp(5) | mant(10).  scale * 2^28 is an exact integer for
     * every normal half ((1024+mant) << (exp+3), exp <= 30 => <= 2^44) and
     * for subnormals (mant << 4).  exp 31 is inf/nan; no used row of the
     * current packs contains it, so map it to 0 rather than trap. */
    const uint32_t e = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t m = (uint32_t)h & 0x3FFu;
    int64_t q;
    if (e == 31u)
        return 0;
    q = (int64_t)(e == 0u ? m : m + 1024u);
    q <<= (e == 0u ? 4u : e + 3u);
    return (h & 0x8000u) ? -q : q;
}
#define PB3_RECOMB_ROW_FIXED(r, row) do { \
    const int32_t I_ = PB3_INT_DOT(dp + 2u * (r)); \
    s_yi[(row)] += (int64_t)I_ * pb_scale_q28(pb_be16(scales + 2u * (r))); \
} while (0)
#endif

static void pb3_recombine(pb_model *m, const pb_entry *e, uint32_t g,
                          const uint8_t *grp, const uint8_t *out, float inv_s,
                          float *y, bool tail)
{
#if !defined(T64_GUEST)
    {
        static int gt = -1;
        if (gt < 0) gt = getenv("PEBBLE_GRPTRACE") != NULL;
        if (gt && strcmp(e->name, "blocks.0.mixer.in_proj.weight") == 0 &&
            g < 12u)
            debugf("T64GRP,g=%u,tail=%d,inv_s=%.9f,b0=%.6f,b1=%.6f\n",
                   g, (int)tail, (double)inv_s, (double)y[0], (double)y[1]);
    }
#endif
    const int phase0 = pb_pi_phase_get();
    pb_pi_phase_set(1);
    const uint32_t rows = e->rows;
    const uint32_t nblocks = (rows + 7u) / 8u;
    const float c = inv_s * (1.0f / 33554432.0f);   /* 2^-25 */
#if PEBBLE_SCALES_RESIDENT || PEBBLE_SCALE_DMA
    (void)grp;
    (void)tail;
#endif
#if PEBBLE_RECOMB_FIXED
    if (rows > PB_RECOMB_MAX_ROWS)
        return;
    if (g == 0u)
        memset(s_yi, 0, (size_t)rows * sizeof s_yi[0]);
#endif

    for (uint32_t b = 0; b < nblocks; b++) {
        const uint8_t *dp = out + PB3_OUT_REC * b;
#if PEBBLE_RECOMB_SKIP || PEBBLE_CPU_WORK_SKIP
        /* Timing probe: keep the ring pump cadence, drop the integer work. */
        if ((b & 15u) == 0u)
            pb_stream_pump();
        continue;
#endif
#if PEBBLE_SCALES_RESIDENT
        /* Preloaded array: 16 B (8 FP16 words) per record, group-major. */
        const uint8_t *scales = m->scale_res +
            (size_t)(e->scale_off - m->scale_res_base) +
            ((size_t)g * nblocks + b) * 16u;
#elif PEBBLE_SCALE_DMA
        const uint8_t *scales = dp + 32u;
#else
        const uint8_t *scales = grp +
            (size_t)b * pb_rec_bytes(e, tail) +
            (tail ? PB_TIL04_TAIL_CODE : PB3_CODE);
#endif
        const uint32_t row = 8u * b;
        if ((b & 15u) == 0u)
            pb_stream_pump();
#if PEBBLE_RECOMB_FIXED
        if (row + 8u <= rows) {
            PB3_RECOMB_ROW_FIXED(0u, row + 0u);
            PB3_RECOMB_ROW_FIXED(1u, row + 1u);
            PB3_RECOMB_ROW_FIXED(2u, row + 2u);
            PB3_RECOMB_ROW_FIXED(3u, row + 3u);
            PB3_RECOMB_ROW_FIXED(4u, row + 4u);
            PB3_RECOMB_ROW_FIXED(5u, row + 5u);
            PB3_RECOMB_ROW_FIXED(6u, row + 6u);
            PB3_RECOMB_ROW_FIXED(7u, row + 7u);
        } else {
            for (uint32_t r = 0; row + r < rows; r++)
                PB3_RECOMB_ROW_FIXED(r, row + r);
        }
#else
        if (row + 8u <= rows) {
            PB3_RECOMB_ROW(0u, row + 0u);
            PB3_RECOMB_ROW(1u, row + 1u);
            PB3_RECOMB_ROW(2u, row + 2u);
            PB3_RECOMB_ROW(3u, row + 3u);
            PB3_RECOMB_ROW(4u, row + 4u);
            PB3_RECOMB_ROW(5u, row + 5u);
            PB3_RECOMB_ROW(6u, row + 6u);
            PB3_RECOMB_ROW(7u, row + 7u);
        } else {
            for (uint32_t r = 0; row + r < rows; r++)
                PB3_RECOMB_ROW(r, row + r);
        }
#endif
    }
#if PEBBLE_RECOMB_FIXED
    if (g + 1u == e->cols_padded / PB3_GROUP) {
        const float cq = c * (1.0f / 268435456.0f);   /* undo Q28 */
        for (uint32_t r = 0; r < rows; r++) {
            const int64_t v = s_yi[r];
            /* Split to hi/lo 32-bit words so the int64 -> float conversion
             * stays hardware cvt.s.w instead of a libgcc softcall. */
            const int32_t hi = (int32_t)(v >> 32);
            const int32_t lo = (int32_t)v;
            const float f = (float)hi * 4294967296.0f + (float)lo;
            y[r] += f * cq;
        }
    }
#endif
    pb_pi_phase_set(phase0);
}

#if PEBBLE_STREAM && PEBBLE_PIPELINE
#if !PEBBLE_SCALE_DMA
#error The cooperative pipeline requires scale relay
#endif
static uint32_t s_early_jobs;
static uint64_t s_early_ticks;

uint32_t pb_rsp_early_jobs(void) { return s_early_jobs; }
uint64_t pb_rsp_early_ticks(void) { return s_early_ticks; }

#if PEBBLE_TIMELINE
/* Per-group tick timeline.  Every submit opens an RSP fence window [sub,
 * ready]; every recombine opens a CPU window [rs, re].  When a fence is
 * waited on at R, its window closes and whatever part of the recombine
 * window that ran inside it is overlap: the recombine hid under the RSP. */
static uint64_t s_tl_rsp_busy;   /* SUM(ready_k - submit_k)             */
static uint64_t s_tl_recomb_in_rsp; /* SUM overlap(fence k, recomb k-1) */
static uint64_t s_tl_submits;
static uint32_t s_tl_sub;        /* tick of the newest submit          */
static uint32_t s_tl_rs, s_tl_re; /* the newest recombine window        */
static int s_tl_open;

static void pb3_tl_close(uint32_t r)
{
    s_tl_rsp_busy += r - s_tl_sub;
    if (s_tl_open) {
        uint32_t a = s_tl_sub > s_tl_rs ? s_tl_sub : s_tl_rs;
        uint32_t b = r < s_tl_re ? r : s_tl_re;
        if (b > a)
            s_tl_recomb_in_rsp += b - a;
        s_tl_open = 0;
    }
}

uint64_t pb_tl_rsp_busy(void) { return s_tl_rsp_busy; }
uint64_t pb_tl_recomb_in_rsp(void) { return s_tl_recomb_in_rsp; }
uint64_t pb_tl_submits(void) { return s_tl_submits; }
#else
uint64_t pb_tl_rsp_busy(void) { return 0; }
uint64_t pb_tl_recomb_in_rsp(void) { return 0; }
uint64_t pb_tl_submits(void) { return 0; }
#endif

static int pb3_pipe_submit(uint32_t slot, uint32_t nblocks, bool tail,
                           bool two, uint32_t bits)
{
    uint32_t t0 = TICKS_READ();
#ifdef T64_GUEST
    int id;
    if (tail)
        id = two ? pebble_v3_submit_fenced_tail_2d(s_src[slot], nblocks,
                                                   s_x16[slot], s_out[slot],
                                                   bits)
                 : pebble_v3_submit_fenced_tail(s_src[slot], nblocks,
                                                s_x16[slot], s_out[slot],
                                                bits);
    else
        id = two ? pebble_v3_submit_fenced_2d(s_src[slot], nblocks,
                                              s_x16[slot], s_out[slot],
                                              bits)
                 : pebble_v3_submit_fenced(s_src[slot], nblocks,
                                           s_x16[slot], s_out[slot],
                                           bits);
#else
    /* The host oracle defers the dots to pb3_wait().  Hold only one pending
     * job per submit: with a deeper fence FIFO a later submit would overwrite
     * the pending pointers before they ran.  Running it here keeps the
     * numerics identical to the one-at-a-time wait. */
    int id = pb3_submit(s_src[slot], nblocks, s_x16[slot], s_out[slot],
                        tail, two, bits) == 0 ? 1 : -1;
    pb3_wait();
#endif
    s_submit_ticks += TICKS_READ() - t0;
    if (id > 0) {
        s_commands++;
#if PEBBLE_TIMELINE
        s_tl_sub = TICKS_READ();
        s_tl_submits++;
#endif
    }
    return id;
}

static bool pb3_pipe_ready(int fence)
{
#ifdef T64_GUEST
    return pebble_v3_ready(fence);
#else
    (void)fence;
    return true;
#endif
}

static void pb3_pipe_wait(int fence)
{
#ifdef T64_GUEST
    /* Same one syncpoint per group as rspq_wait(), but PI does not need to
     * wait for the CPU to return. Retain libdragon's watchdog on a long wait. */
    for (uint32_t polls = 0; !pb3_pipe_ready(fence); ++polls) {
        pb_stream_pump();
        if (polls == (1u << 17)) {
            pebble_v3_wait_fence(fence);
            break;
        }
    }
#else
    (void)fence;
    pb3_wait();  /* materialize the synchronous CPU oracle's pending result */
#endif
#if PEBBLE_TIMELINE
    pb3_tl_close(TICKS_READ());
#endif
}

static void pb3_pipe_release(uint32_t slot)
{
    pb_stream_release(s_ring[slot]);
    s_ring[slot] = -1;
}

static void pb3_pipe_recombine(pb_model *m, const pb_entry *e, uint32_t g,
                                uint32_t slot, uint32_t out_bytes, float *y,
                                bool tail)
{
    data_cache_hit_invalidate(s_out[slot], out_bytes);
    const uint32_t t0 = TICKS_READ();
    pb3_recombine(m, e, g, NULL, s_out[slot], s_inv_s[slot], y, tail);
    s_recomb_ticks += TICKS_READ() - t0;
#if PEBBLE_TIMELINE
    s_tl_rs = t0;
    s_tl_re = TICKS_READ();
    s_tl_open = 1;
#endif
}

#ifndef PEBBLE_PIPE_DEPTH
#define PEBBLE_PIPE_DEPTH 1
#endif
#if PEBBLE_PIPE_DEPTH < 1 || PEBBLE_PIPE_DEPTH > (PB3_SLOTS - 1)
#error PEBBLE_PIPE_DEPTH must leave one staging slot for the group being recombined
#endif

static bool pb3_pipelined(pb_model *m, const pb_entry *e, const float *x,
                          float *y, uint32_t groups, uint32_t nblocks)
{
    const uint32_t full_bytes = nblocks * pb_rec_bytes(e, false);
    const uint32_t out_bytes = nblocks * PB3_OUT_REC;
    const bool two = pb3_two_digits(e);
    /* Fence FIFO.  Depth 1 is the historical schedule (wait for g-1, submit
     * g, recombine g-1).  Depth 2 keeps the RSP a group further ahead: the
     * CPU recombines g-2 while g-1 and g run, so the per-group fence wait
     * disappears whenever recombine is the shorter side.  Three staging slots
     * are enough because g and g-2 never share one. */
    int pfence[PEBBLE_PIPE_DEPTH] = {0};
    uint32_t pslot[PEBBLE_PIPE_DEPTH] = {0};
    uint32_t pgrp[PEBBLE_PIPE_DEPTH] = {0};
    uint32_t npend = 0u;
    int fence = 0;
    for (uint32_t g = 0; g < groups; g++) {
        const uint32_t slot = g % s_slots;
        const bool tail = pb_exact_tail_group(m, e, g);
        const uint32_t grp_bytes = nblocks * pb_rec_bytes(e, tail);
        uint32_t t0 = TICKS_READ();
#if PEBBLE_PACK_PROBE
        /* Timing probe only: pack the first s_slots groups, then reuse the
         * planes.  Wrong numerics after the first slots; measures how much of
         * the per-group x pack is exposed outside the stream/RSP overlap. */
        if (g < s_slots)
#endif
        s_inv_s[slot] = pb3_pack_x(e, x, g, s_x16[slot], two);
        bool waiting;
        const uint8_t *src = pb_stream_resident(e);
        if (src) {
            src += (size_t)g * full_bytes;   /* whole tensor in RDRAM */
            s_ring[slot] = -1;
            waiting = false;
        } else {
            src = pb_stream_try_take(e, g, grp_bytes, &s_ring[slot], &waiting);
        }
        s_stage_ticks += TICKS_READ() - t0;
        if (waiting) {
            uint32_t stall = 0u;
            const int phase0 = pb_pi_phase_get();
            pb_pi_phase_set(4);
            t0 = TICKS_READ();
            do {
                if (npend > 0u && pb3_pipe_ready(pfence[0])) {
                    const uint32_t start = TICKS_READ();
                    stall += start - t0;
#ifndef T64_GUEST
                    pb3_wait();
#endif
                    pb3_pipe_release(pslot[0]);
#if PEBBLE_TIMELINE
                    pb3_tl_close(TICKS_READ());
#endif
                    pb3_pipe_recombine(m, e, pgrp[0], pslot[0], out_bytes, y,
                                       pb_exact_tail_group(m, e, pgrp[0]));
                    for (uint32_t i = 1u; i < npend; i++) {
                        pfence[i - 1u] = pfence[i];
                        pslot[i - 1u] = pslot[i];
                        pgrp[i - 1u] = pgrp[i];
                    }
                    --npend;
                    ++s_early_jobs;
                    t0 = TICKS_READ();
                    s_early_ticks += t0 - start;
                }
                src = pb_stream_try_take(e, g, grp_bytes, &s_ring[slot], &waiting);
            } while (waiting);
            stall += TICKS_READ() - t0;
            pb_stream_note_stall(stall);
            s_stage_ticks += stall;
            pb_pi_phase_set(phase0);
        }
        if (!src) {
            t0 = TICKS_READ();
            src = pb3_fallback(m, e, g, pb3_grp(slot), grp_bytes);
            if (!src) {
                if (npend > 0u) {
                    pb3_pipe_wait(pfence[0]);
                    pb3_pipe_release(pslot[0]);
                }
                return false;
            }
            data_cache_hit_writeback((void *)src, grp_bytes);
            s_stage_ticks += TICKS_READ() - t0;
        }
        s_src[slot] = src;
        const bool retire = npend == PEBBLE_PIPE_DEPTH;
        if (retire) {
            t0 = TICKS_READ();
            pb3_pipe_wait(pfence[0]);
            s_ticks += TICKS_READ() - t0;
            pb3_pipe_release(pslot[0]);
        }
        fence = pb3_pipe_submit(slot, nblocks, tail, two, e->bits);
        if (fence < 0) {
            pb3_pipe_release(slot);
            return false;
        }
        if (retire) {
            pb3_pipe_recombine(m, e, pgrp[0], pslot[0], out_bytes, y,
                               pb_exact_tail_group(m, e, pgrp[0]));
            for (uint32_t i = 1u; i < npend; i++) {
                pfence[i - 1u] = pfence[i];
                pslot[i - 1u] = pslot[i];
                pgrp[i - 1u] = pgrp[i];
            }
            --npend;
        }
        pfence[npend] = fence;
        pslot[npend] = slot;
        pgrp[npend] = g;
        ++npend;
    }

    while (npend > 0u) {
        const uint32_t t0 = TICKS_READ();
        pb3_pipe_wait(pfence[0]);
        s_ticks += TICKS_READ() - t0;
        pb3_pipe_release(pslot[0]);
        pb3_pipe_recombine(m, e, pgrp[0], pslot[0], out_bytes, y,
                           pb_exact_tail_group(m, e, pgrp[0]));
        for (uint32_t i = 1u; i < npend; i++) {
            pfence[i - 1u] = pfence[i];
            pslot[i - 1u] = pslot[i];
            pgrp[i - 1u] = pgrp[i];
        }
        --npend;
    }
    pb_stream_tensor_done(m, e);
    return true;
}
#endif

#endif

void pb_rsp_init(void)
{
#if PEBBLE_RSP
    if (s_ready)
        return;
    s_ready = true;
#ifdef T64_GUEST
    pebble_v3_init();
#if PEBBLE_RSP_SCAN == 3
    pebble_scan_init();
#endif
#endif
#endif
}

uint32_t pb_rsp_commands(void) { return s_commands; }
uint32_t pb_rsp_ticks(void) { return s_ticks; }
uint64_t pb_rsp_stage_ticks(void) { return s_stage_ticks; }
uint64_t pb_rsp_recomb_ticks(void) { return s_recomb_ticks; }
uint64_t pb_rsp_submit_ticks(void) { return s_submit_ticks; }

/* Called from main before the resident tensors, so the three staging slots
 * are allocated first and residency is fitted into the space that is really
 * left.  Without this the slots were allocated lazily at the first matvec,
 * after residency had taken their room. */
bool pb_rsp_prealloc(pb_model *m)
{
#if PEBBLE_RSP
    pb_rsp_init();
    return pb3_alloc(m);
#else
    (void)m;
    return false;
#endif
}

uint32_t pb_rsp_slots(void)
{
#if PEBBLE_RSP
    return s_slots;
#else
    return 0u;
#endif
}

bool pb_rsp_matvec(pb_model *m, const pb_entry *e, const float *x, float *y)
{
#if PEBBLE_RSP
    const uint32_t rows = e->rows, pad = e->cols_padded;
    const uint32_t groups = pad / PB3_GROUP;
    const uint32_t nblocks = (rows + 7u) / 8u;
    const uint32_t out_bytes = nblocks * PB3_OUT_REC;

    if ((m->h.flags & PB_REC_FLAG) == 0u || m->h.group != PB3_GROUP ||
        e->kind != 0u || !pb_rec_width_ok(e) || groups * PB3_GROUP != pad)
        return false;
    if (!s_ready)
        pb_rsp_init();
    if (!pb3_alloc(m))
        return false;
    const bool two = pb3_two_digits(e);

    for (uint32_t i = 0; i < rows; i++)
        y[i] = 0.0f;

#if PEBBLE_STREAM && PEBBLE_PIPELINE
    /* The pipeline handles streamed and resident groups alike; residency no
     * longer implies "no stream" (hybrid builds keep the ring for the rest). */
    if (s_slots > 1u && groups != 0u && pb_stream_enabled())
        return pb3_pipelined(m, e, x, y, groups, nblocks);
#endif

    if (s_slots == 1u) {
        for (uint32_t g = 0; g < groups; g++) {
            uint32_t ts = TICKS_READ();
            if (!pb3_stage(m, e, x, g, pb3_grp(0), s_x16[0], &s_inv_s[0],
                           &s_src[0], &s_ring[0], two))
                return false;
            s_stage_ticks += TICKS_READ() - ts;
            ts = TICKS_READ();
            if (pb3_submit(s_src[0], nblocks, s_x16[0], s_out[0],
                           pb_exact_tail_group(m, e, g), two, e->bits) != 0)
                return false;
            s_submit_ticks += TICKS_READ() - ts;
            const uint32_t t0 = TICKS_READ();
            pb3_wait();
            s_ticks += TICKS_READ() - t0;
            s_commands++;
#if PEBBLE_SCALE_DMA
            pb_stream_release(s_ring[0]);
            s_ring[0] = -1;
#endif
            data_cache_hit_invalidate(s_out[0], out_bytes);
            ts = TICKS_READ();
            pb3_recombine(m, e, g, s_src[0], s_out[0], s_inv_s[0], y,
                          pb_exact_tail_group(m, e, g));
            s_recomb_ticks += TICKS_READ() - ts;
#if !PEBBLE_SCALE_DMA
            pb_stream_release(s_ring[0]);
            s_ring[0] = -1;
#endif
        }
#if PEBBLE_RSP && PEBBLE_STREAM
        pb_stream_tensor_done(m, e);
#elif PEBBLE_RSP_AHEAD
        pb3_prefetch_next(m, e);
#endif
        return true;
    }

    /* Overlapped: stage g+1 while the RSP runs g, then queue g+1 before
     * recombining g so the RSP also runs under the recombine. */
    uint32_t ts = TICKS_READ();
    if (!pb3_stage(m, e, x, 0, pb3_grp(0), s_x16[0], &s_inv_s[0], &s_src[0],
                   &s_ring[0], two))
        return false;
    s_stage_ticks += TICKS_READ() - ts;
    ts = TICKS_READ();
    if (pb3_submit(s_src[0], nblocks, s_x16[0], s_out[0],
                   pb_exact_tail_group(m, e, 0), two, e->bits) != 0)
        return false;
    s_submit_ticks += TICKS_READ() - ts;
    s_commands++;

    for (uint32_t g = 1; g < groups; g++) {
        const uint32_t slot = g % s_slots, prev = (g - 1u) % s_slots;
        ts = TICKS_READ();
        if (!pb3_stage(m, e, x, g, pb3_grp(slot), s_x16[slot], &s_inv_s[slot],
                       &s_src[slot], &s_ring[slot], two)) {
            pb3_wait();
            return false;
        }
        s_stage_ticks += TICKS_READ() - ts;
        const uint32_t t0 = TICKS_READ();
        pb3_wait();            /* group g-1 complete */
        s_ticks += TICKS_READ() - t0;
#if PEBBLE_SCALE_DMA
        pb_stream_release(s_ring[prev]);
        s_ring[prev] = -1;
#endif
        data_cache_hit_invalidate(s_out[prev], out_bytes);
        ts = TICKS_READ();
        if (pb3_submit(s_src[slot], nblocks, s_x16[slot], s_out[slot],
                       pb_exact_tail_group(m, e, g), two, e->bits) != 0)
            return false;
        s_submit_ticks += TICKS_READ() - ts;
        s_commands++;
        ts = TICKS_READ();
        pb3_recombine(m, e, g - 1u, s_src[prev], s_out[prev], s_inv_s[prev], y,
                      pb_exact_tail_group(m, e, g - 1u));
        s_recomb_ticks += TICKS_READ() - ts;
#if !PEBBLE_SCALE_DMA
        pb_stream_release(s_ring[prev]);
        s_ring[prev] = -1;
#endif
    }

    const uint32_t last = (groups - 1u) % s_slots;
    const uint32_t t0 = TICKS_READ();
    pb3_wait();
    s_ticks += TICKS_READ() - t0;
#if PEBBLE_SCALE_DMA
    pb_stream_release(s_ring[last]);
    s_ring[last] = -1;
#endif
    data_cache_hit_invalidate(s_out[last], out_bytes);
    ts = TICKS_READ();
    pb3_recombine(m, e, groups - 1u, s_src[last], s_out[last], s_inv_s[last], y,
                  pb_exact_tail_group(m, e, groups - 1u));
    s_recomb_ticks += TICKS_READ() - ts;
#if !PEBBLE_SCALE_DMA
    pb_stream_release(s_ring[last]);
    s_ring[last] = -1;
#endif
#if PEBBLE_RSP && PEBBLE_STREAM
    pb_stream_tensor_done(m, e);
#elif PEBBLE_RSP_AHEAD
    pb3_prefetch_next(m, e);
#endif
    return true;
#else
    (void)m; (void)e; (void)x; (void)y;
    return false;
#endif
}
