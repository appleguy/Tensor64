/* D640 G3 RSP command-layout mirror, checked against the shipped CPU oracle.
 * This is an arithmetic/DMEM-contract test, NOT an RSP interpreter or
 * cycle-/DMA-accurate simulator. No N64 console or SD card is accessed.
 *
 * cc -O2 -std=c11 -Wall -Wextra -Werror -DE_D_CFG=640 -DE_CTX_CFG=128 \
 *   test_d640_rsp_reference.c ../e2e_decoder_v1/e2e_core.c -lm -o /tmp/g3-d640-ref
 */
#include "../e2e_decoder_v1/e2e_core.h"
#include "../kernels/t64_kernels.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if E_D_CFG != 640
#error "D640 RSP oracle mirror requires E_D_CFG=640"
#endif
_Static_assert(E_QD == 512 && E_NH == 8 && E_NKV == 2 && E_HD == 64 &&
               (E_CTX == 128 || E_CTX == 256),
               "the D640 C core keeps 8x64 GQA and 128-token RSP KV segments");

enum {
    STATE = 0x220, ACT = 0x000, WEIGHT = 0x500,
    BATCH_OUT = 0x900, CACHE_META = 0x980, CACHE_SUMS = 0x9d0,
    PARAM = 0xa00, WIDE_SUMS = 0xa40,
    STATE_BYTES = 0xd80, CONST_BYTES = 96, DMEM_BYTES = 4096,
    MAX_ROWS = 640, MAX_GROUPS = 12
};
_Static_assert(STATE + STATE_BYTES + CONST_BYTES == DMEM_BYTES, "D640 paired DMEM must fit exactly");
_Static_assert(ACT + 10 * 128 == WEIGHT, "ten cached 64-column activation groups");
_Static_assert(WEIGHT + 1024 == BATCH_OUT, "the single 1-KiB weight DMA must not overlap output");
_Static_assert(BATCH_OUT + 128 == CACHE_META, "four 32-byte planar output blocks");
_Static_assert(CACHE_META + 10 * 8 == CACHE_SUMS, "ten cached group metadata records");
_Static_assert(CACHE_SUMS + 10 * 4 <= PARAM, "ten 32-bit activation sums");
_Static_assert(PARAM + 48 <= WIDE_SUMS, "command parameter stack");
_Static_assert(WIDE_SUMS + MAX_GROUPS * 4 <= STATE_BYTES, "wide group sums");
_Static_assert(STATE + STATE_BYTES <= DMEM_BYTES, "save-state plus constants");

static uint32_t seed = 0x640e10u;
static uint32_t rnd(void) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}
static uint16_t be16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] << 8 | p[1]);
}
static void store16(uint8_t *p, uint16_t x) {
    p[0] = (uint8_t)(x >> 8);
    p[1] = (uint8_t)x;
}
static void store32(uint8_t *p, uint32_t x) {
    store16(p, (uint16_t)(x >> 16));
    store16(p + 2, (uint16_t)x);
}
static uint32_t be32(const uint8_t *p) {
    return (uint32_t)be16(p) << 16 | be16(p + 2);
}
static int64_t floor512(int64_t n) {
    int64_t q = n / 512;
    return q - (n % 512 < 0);
}
/* Original group-major, 8-row/64-column nibble layout of t64_mat_get_code. */
static size_t original_word(unsigned rows, unsigned g, unsigned row, unsigned col) {
    return ((size_t)g * (rows / 8) + row / 8) * 256u +
           (col / 4) * 16u + (row % 8) * 2u;
}
/* Reproduce pack_paired_gemv.py: two adjacent 8-row halves, column-major. */
static void pack_paired(const uint8_t *src, uint8_t *dst,
                        unsigned rows, unsigned groups) {
    for (unsigned g = 0; g < groups; ++g)
        for (unsigned tile = 0; tile < rows / 32; ++tile)
            for (unsigned part = 0; part < 2; ++part)
                for (unsigned col = 0; col < 64; ++col)
                    for (unsigned lane = 0; lane < 8; ++lane) {
                        unsigned row = tile * 32 + part * 16 + lane;
                        uint16_t lo = be16(src + original_word(rows, g, row, col));
                        uint16_t hi = be16(src + original_word(rows, g, row + 8, col));
                        unsigned shift = 4u * (col % 4);
                        uint8_t nib_lo = (uint8_t)((lo >> shift) & 15u);
                        uint8_t nib_hi = (uint8_t)((hi >> shift) & 15u);
                        dst[((size_t)g * (rows / 32) + tile) * 1024u +
                            part * 512u + col * 8u + lane] =
                            (uint8_t)((((nib_hi ^ 8u) & 15u) << 4) | nib_lo);
                    }
}
static void dmem_to_planar(uint8_t *out, const int32_t *values) {
    for (unsigned r = 0; r < 32; ++r) {
        unsigned pos = (r / 8) * 32 + (r % 8) * 2;
        store16(out + pos, (uint16_t)values[r]);
        store16(out + pos + 16, (uint16_t)((uint32_t)values[r] >> 16));
    }
}
static int32_t planar_value(const uint8_t *p, unsigned r) {
    unsigned off = (r / 8) * 32 + (r % 8) * 2;
    return (int32_t)(be16(p + off) | ((uint32_t)be16(p + off + 16) << 16));
}
/* Follow the D640 batch state layout and its serial 1024B W0 DMA per group.
 * Model the paired-nibble decode and signed activation-sum correction; use
 * the same per-group Q6 floor as the hardware epilogue and oracle.
 */
static int rsp_batch_c_mirror(const uint8_t *packed, const int16_t *act,
                              const int32_t *sums, const uint8_t *scales,
                              unsigned rows, unsigned groups, int32_t *result) {
    uint8_t dmem[DMEM_BYTES];
    const unsigned cached = groups <= 10;
    const unsigned tiles = rows / 32;
    for (unsigned tile = 0; tile < tiles; ++tile) {
        int64_t acc[32] = {0};
        memset(dmem, 0xa5, sizeof(dmem));
        /* RSPQ saved-state begins after the fixed 0x220-byte queue header. */
        for (unsigned g = 0; g < groups; ++g) {
            if (cached) {
                for (unsigned c = 0; c < 64; ++c)
                    store16(dmem + STATE + ACT + g * 128u + c * 2u,
                            (uint16_t)act[g * 64 + c]);
                store32(dmem + STATE + CACHE_SUMS + g * 4, (uint32_t)sums[g]);
                for (unsigned p = 0; p < 4; ++p)
                    store16(dmem + STATE + CACHE_META + g * 8 + p * 2,
                            be16(scales + 2 * ((size_t)g * rows / 8 + tile * 4 + p)));
            } else {
                store32(dmem + STATE + WIDE_SUMS + g * 4, (uint32_t)sums[g]);
            }
        }
        for (unsigned g = 0; g < groups; ++g) {
            if (!cached)
                for (unsigned c = 0; c < 64; ++c)
                    store16(dmem + STATE + ACT + c * 2u, (uint16_t)act[g * 64 + c]);
            /* DMAInAsync to W0 after previous vector reads; W1 is never DMA'd. */
            memcpy(dmem + STATE + WEIGHT,
                   packed + ((size_t)g * tiles + tile) * 1024u, 1024);
            const uint8_t *wt = dmem + STATE + WEIGHT;
            const int32_t asum = (int32_t)be32(dmem + STATE +
                (cached ? CACHE_SUMS : WIDE_SUMS) + g * 4u);
            for (unsigned r = 0; r < 32; ++r) {
                unsigned part = r / 16, row_in_part = r % 16;
                unsigned lane = row_in_part % 8;
                int64_t nib_dot = 0;
                for (unsigned c = 0; c < 64; ++c) {
                    unsigned byte = wt[part * 512 + c * 8 + lane];
                    unsigned nibble = row_in_part < 8 ? byte & 15u : ((byte >> 4) ^ 8u);
                    int16_t x = (int16_t)be16(dmem + STATE + ACT +
                                (cached ? g * 128u : 0) + c * 2u);
                    nib_dot += (int64_t)nibble * x;
                }
                const int64_t dot = nib_dot - (int64_t)asum * 8;
                const unsigned s = cached ?
                    be16(dmem + STATE + CACHE_META + g * 8 + (r / 8) * 2) :
                    be16(scales + 2 * ((size_t)g * rows / 8 + tile * 4 + r / 8));
                acc[r] += floor512(dot * s);
            }
            int32_t current[32];
            for (unsigned r = 0; r < 32; ++r) {
                if (acc[r] < INT32_MIN || acc[r] > INT32_MAX) return 1;
                current[r] = (int32_t)acc[r];
            }
            dmem_to_planar(dmem + STATE + BATCH_OUT, current);
        }
        for (unsigned r = 0; r < 32; ++r)
            result[tile * 32 + r] = planar_value(dmem + STATE + BATCH_OUT, r);
    }
    return 0;
}
static int test_gemv(unsigned *vectors, unsigned *values) {
    const unsigned group_counts[] = {1, 8, 9, 10, 11};
    const unsigned row_counts[] = {32, 128, 384, 512, 576, MAX_ROWS};
    for (unsigned gi = 0; gi < sizeof(group_counts)/sizeof(*group_counts); ++gi)
        for (unsigned ri = 0; ri < sizeof(row_counts)/sizeof(*row_counts); ++ri)
            for (unsigned trial = 0; trial < 16; ++trial) {
                unsigned groups = group_counts[gi], rows = row_counts[ri];
                size_t ncode = (size_t)rows * groups * 32;
                uint8_t *raw = malloc(ncode), *packed = malloc(ncode);
                uint8_t *scales = malloc((size_t)groups * (rows / 8) * 2);
                int16_t act[MAX_GROUPS * 64], exp_act[MAX_GROUPS * 64];
                int32_t sums[MAX_GROUPS], exp_sums[MAX_GROUPS], expected[MAX_ROWS], actual[MAX_ROWS];
                if (!raw || !packed || !scales) return 2;
                for (size_t i = 0; i < ncode; ++i) raw[i] = (uint8_t)rnd();
                for (unsigned g = 0; g < groups; ++g) {
                    sums[g] = 0;
                    for (unsigned c = 0; c < 64; ++c) {
                        int x = (int)(rnd() % 4097u) - 2048;
                        if (trial == 0) x = (int)((g + 1) * (c + 3) % 511) - 255;
                        act[g * 64 + c] = (int16_t)x;
                        sums[g] += x;
                    }
                }
                for (size_t i = 0; i < (size_t)groups * rows / 8; ++i) {
                    uint16_t scale = trial == 0 ? (uint16_t)(i % 2 ? 32767u : 1u)
                                                   : (uint16_t)(rnd() & 0x7fffu);
                    store16(scales + 2 * i, scale);
                }
                pack_paired(raw, packed, rows, groups);
                t64_mat m = {rows, groups * 64, raw, scales};
                t64_quant q = {act, sums, 1.f, groups * 64};
                e_quant q_inputs = {0};
                memcpy(q_inputs.act, act, (size_t)groups * 64 * sizeof(*act));
                memcpy(q_inputs.sums, sums, (size_t)groups * sizeof(*sums));
                unsigned scale_exp = trial & 1u;
                const int16_t *rsp_act;
                const int32_t *rsp_sums;
                if (!t64_gemv_i4_q6_exp(&m, &q, scale_exp, expected) ||
                    !e_quant_exp_inputs(&q_inputs, groups * 64, scale_exp,
                                        exp_act, exp_sums, &rsp_act, &rsp_sums) ||
                    rsp_batch_c_mirror(packed, rsp_act, rsp_sums, scales, rows, groups, actual)) {
                    fprintf(stderr, "GEMV oracle/mirror rejected groups=%u rows=%u trial=%u exp=%u\n",
                            groups, rows, trial, scale_exp);
                    return 3;
                }
                for (unsigned r = 0; r < rows; ++r)
                    if (actual[r] != expected[r]) {
                        fprintf(stderr,
                            "GEMV mismatch groups=%u rows=%u trial=%u row=%u RSP=%d CPU=%d\n",
                            groups, rows, trial, r, actual[r], expected[r]);
                        return 4;
                    }
                ++*vectors;
                *values += rows;
                free(raw); free(packed); free(scales);
            }
    return 0;
}
/* Each 128-position RSP KeyDot_Run command transfers 16 x 512B K banks.
 * The CPU issues a second independent command at context 256.
 */
static void rsp_key_c_mirror(const e_state *s, unsigned layer,
                             const int16_t *query, int32_t *out) {
    for (unsigned h = 0; h < E_NH; ++h) {
        const int8_t *bank = s->kc[layer][h / 4];
        for (unsigned part = 0; part < E_CTX / 128; ++part)
            for (unsigned chunk = 0; chunk < 16; ++chunk)
                for (unsigned pos = 0; pos < 8; ++pos) {
                    int64_t sum = 0;
                    for (unsigned d = 0; d < E_HD; ++d)
                        sum += (int64_t)bank[(part * 16 + chunk) * 512 + d * 8 + pos] *
                               query[h * E_HD + d];
                    out[h * E_CTX + part * 128 + chunk * 8 + pos] = (int32_t)sum;
                }
    }
}
/* Each 128-position RSP ValueDot_Run command transfers 8 x 1024B of
 * V banks and 16-bit softmax weights. At context 256, the CPU sums both
 * int32 partial vectors after the second segmented command returns.
 */
static void rsp_value_c_mirror(const e_state *s, unsigned layer,
                               const int16_t *weights, int32_t *out) {
    for (unsigned h = 0; h < E_NH; ++h) {
        const int8_t *bank = s->vc[layer][h / 4];
        for (unsigned d = 0; d < E_HD; ++d) {
            int64_t sum = 0;
            for (unsigned part = 0; part < E_CTX / 128; ++part)
                for (unsigned chunk = 0; chunk < 8; ++chunk)
                    for (unsigned t = 0; t < 16; ++t) {
                        unsigned pos = part * 128 + chunk * 16 + t;
                        sum += (int64_t)bank[(part * 8 + chunk) * 1024 + t * E_HD + d] *
                               weights[h * E_CTX + pos];
                    }
            out[h * E_HD + d] = (int32_t)sum;
        }
    }
}
static int test_kv(unsigned *vectors, unsigned *values) {
    e_state *s = calloc(1, sizeof(*s));
    if (!s) return 5;
    int32_t kref[E_NH * E_CTX], kactual[E_NH * E_CTX];
    int32_t vref[E_NH * E_HD], vactual[E_NH * E_HD];
    for (unsigned trial = 0; trial < 128; ++trial) {
        for (unsigned head = 0; head < E_NKV; ++head)
            for (unsigned i = 0; i < E_CTX * E_HD; ++i) {
                s->kc[0][head][i] = (int8_t)rnd();
                s->vc[0][head][i] = (int8_t)rnd();
            }
        for (unsigned i = 0; i < E_NH * E_HD; ++i)
            s->qcodes[i] = (int16_t)((int)(rnd() % 16383u) - 8191);
        for (unsigned i = 0; i < E_NH * E_CTX; ++i)
            s->wcodes[i] = (int16_t)(rnd() & 32767u);
        if (!e_cpu_backend.key_dots(s, 0, s->qcodes, kref) ||
            !e_cpu_backend.value_dots(s, 0, s->wcodes, vref))
            return 6;
        rsp_key_c_mirror(s, 0, s->qcodes, kactual);
        rsp_value_c_mirror(s, 0, s->wcodes, vactual);
        for (unsigned i = 0; i < E_NH * E_CTX; ++i)
            if (kref[i] != kactual[i]) {
                fprintf(stderr, "K mismatch trial=%u index=%u CPU=%d RSP=%d\n",
                        trial, i, kref[i], kactual[i]);
                return 7;
            }
        for (unsigned i = 0; i < E_NH * E_HD; ++i)
            if (vref[i] != vactual[i]) {
                fprintf(stderr, "V mismatch trial=%u index=%u CPU=%d RSP=%d\n",
                        trial, i, vref[i], vactual[i]);
                return 8;
            }
        ++*vectors;
        *values += E_NH * (E_CTX + E_HD);
    }
    free(s);
    return 0;
}
int main(void) {
    unsigned gemv_trials = 0, gemv_values = 0, kv_trials = 0, kv_values = 0;
    int rv = test_gemv(&gemv_trials, &gemv_values);
    if (rv) return rv;
    rv = test_kv(&kv_trials, &kv_values);
    if (rv) return rv;
    printf("PASS D640 RSP C mirror: GEMV %u randomized tensors/%u exact Q6 values "
           "(groups 1/8/9/10/11, rows 32/128/384/512/576/640); KV %u randomized states/"
           "%u exact K/V int32 dots (8 heads x 64, %u positions)\n",
           gemv_trials, gemv_values, kv_trials, kv_values, (unsigned)E_CTX);
    return 0;
}
