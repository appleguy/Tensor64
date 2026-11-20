/* SOL11 real Engram v2 compute for X5 v6 (X5V6_ENGRAM_REAL=1): hash + LBA map, INT4 row decode with the scale sanitizer, and
 * the CPU epilogue. ONE header compiled into both the ROM and the host replay (-O2 -fno-fast-math -ffp-contract=off), so
 * the two cannot drift. Contract: docs/research_notes/manual_sol_20261020/sol11/sol11_contract_v1.md; task file
 * docs/research_notes/2026-10-21_task_sol11_engram_real_build_v1.md. Portable C: no libdragon.
 *
 * Hash: verbatim e2e_core.c e_hash_o2/o3 (same constants), absent context = E_VOCAB = 16384 (G3 overlay). Table j = order*4 + head.
 * Row idx -> lba = 8192 + sum_{i<j} ceil(rows_i/4) + idx/4, entry idx%4. Card bytes are opaque and read-only. */
#ifndef X5V6_ENGRAM_REAL_H
#define X5V6_ENGRAM_REAL_H
#include <stdint.h>
#include <string.h>
#include "x5v6_engram.h"
#include "../kernels/t64_kernels.h"

#if X5V6_ENGRAM_ROWS12
enum { X5R_ROWS_O2 = 1179649, X5R_ROWS_O3 = 1966123, X5R_PER_SECTOR = 15, X5R_ENTRY_STRIDE = 34,
       X5R_SECTORS_O2 = (X5R_ROWS_O2 + 14) / 15, X5R_SECTORS_O3 = (X5R_ROWS_O3 + 14) / 15,
       X5R_SENTINEL = 16384, X5R_BASE_LBA = 8192u,
       X5R_LAST_LBA = 2932443u,
       X5R_ROW_BYTES = 34, X5R_KV_ROWS = 1024, X5R_KV_CODES = 1024 * 512 / 2, X5R_KV_SCALES = 1024 * 512 / 256,
       X5R_KV_BYTES = X5R_KV_CODES + X5R_KV_SCALES };
#else
enum { X5R_ROWS_O2 = 1179649, X5R_ROWS_O3 = 1966123, X5R_PER_SECTOR = 15, X5R_ENTRY_STRIDE = 34,
       X5R_SECTORS_O2 = (X5R_ROWS_O2 + 14) / 15, X5R_SECTORS_O3 = (X5R_ROWS_O3 + 14) / 15,
       X5R_SENTINEL = 16384, X5R_BASE_LBA = 8192u,
       X5R_LAST_LBA = 2932443u,
       X5R_ROW_BYTES = 34, X5R_KV_ROWS = 1024, X5R_KV_CODES = 1024 * 512 / 2, X5R_KV_SCALES = 1024 * 512 / 256,
       X5R_KV_BYTES = X5R_KV_CODES + X5R_KV_SCALES };
#endif

static const uint32_t x5r_mult_o2[4][3] = {
    { 0xF148CE9BU, 0x7CA7FD45U, 0xAFA582FBU }, { 0xEFE97E1BU, 0x0BFEC08DU, 0xB00B7A83U },
    { 0x9A798529U, 0xC6661B15U, 0x3C312E63U }, { 0x5A4B125DU, 0x45AFAF27U, 0xF099C175U },
};
static const uint32_t x5r_mult_o3[4][4] = {
    { 0x683CF3FBU, 0xD0340EF9U, 0xBF04DCD5U, 0x655D015BU }, { 0x43B2A959U, 0x256E625DU, 0x78FE66DFU, 0x85565663U },
    { 0x49E081DBU, 0x2DD96C09U, 0xBFC36509U, 0x054B13F3U }, { 0xAAD065EDU, 0x0CE4FB15U, 0x450165F3U, 0x3B963767U },
};
static inline uint32_t x5r_hash_o2(unsigned head, uint32_t t0, uint32_t t1) {
    const uint32_t *m = x5r_mult_o2[head];
    uint32_t h = (t0 * m[0]) ^ (t1 * m[1]);
    h ^= (h >> 15); h *= m[2]; h ^= (h >> 13);
    return h % (uint32_t)X5R_ROWS_O2;
}
static inline uint32_t x5r_hash_o3(unsigned head, uint32_t t0, uint32_t t1, uint32_t t2) {
    const uint32_t *m = x5r_mult_o3[head];
    uint32_t h = (t0 * m[0]) ^ (t1 * m[1]) ^ (t2 * m[2]);
    h ^= (h >> 15); h *= m[3]; h ^= (h >> 13);
    return h % (uint32_t)X5R_ROWS_O3;
}
/* Row index of table j (0..7) for context (p2, p1, cur); absent context must already be X5R_SENTINEL. */
static inline uint32_t x5r_row_index(unsigned j, uint32_t p2, uint32_t p1, uint32_t cur) {
    return j < 4 ? x5r_hash_o2(j, p1, cur) : x5r_hash_o3(j - 4, p2, p1, cur);
}
static inline uint32_t x5r_lba(unsigned j, uint32_t idx, uint32_t *entry) {
    uint32_t start = X5R_BASE_LBA + (j < 4 ? j * (uint32_t)X5R_SECTORS_O2 : 4u * X5R_SECTORS_O2 + (j - 4) * (uint32_t)X5R_SECTORS_O3);
    if (entry) *entry = idx % (uint32_t)X5R_PER_SECTOR;
    uint32_t offset = start - X5R_BASE_LBA + idx / (uint32_t)X5R_PER_SECTOR;
    if (offset < 838876u) return 2093568u + offset;
    offset -= 838876u;
    return 0; /* impossible after the checked full-coverage extent list */
}
/* Lookup j for position i of the BE16 id array (same signature as x5e_lookup). */
static inline uint32_t x5r_lookup(const uint8_t *ids_be16, unsigned i, unsigned j, uint32_t *entry) {
    uint32_t cur = ((uint32_t)ids_be16[2 * i] << 8) | ids_be16[2 * i + 1];
    uint32_t p1 = i >= 1 ? (((uint32_t)ids_be16[2 * (i - 1)] << 8) | ids_be16[2 * (i - 1) + 1]) : (uint32_t)X5R_SENTINEL;
    uint32_t p2 = i >= 2 ? (((uint32_t)ids_be16[2 * (i - 2)] << 8) | ids_be16[2 * (i - 2) + 1]) : (uint32_t)X5R_SENTINEL;
    return x5r_lba(j, x5r_row_index(j, p2, p1, cur), entry);
}

/* Deterministic scale sanitizer on the raw BE16 scale word: clear the sign, fold the exponent into 1..14 (identity on every
 * positive normal scale < 1.0), keep the mantissa. Result is always finite, positive, normal and < 1.0. */
static inline uint16_t x5r_sanitize_scale(uint16_t h, unsigned *rewritten) {
    uint16_t in = h;
    h &= 0x7FFFu;
    unsigned e = h >> 10;
    if (e == 0) e = 1;
    if (e > 14) e = 1 + (e - 15) % 14;
    h = (uint16_t)((e << 10) | (h & 0x3FFu));
    if (rewritten && h != in) ++*rewritten;
    return h;
}
/* Decode one 128 B entry (32 B offset-binary nibbles, high = even element, then BE FP16 scale) into 64 floats. */
/* Exact IEEE-754 binary16 conversion, including signed zero, subnormals,
 * infinities and NaNs. Shared by the staged guest and CPU oracle. */
static inline float g3_exact_fp16(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 31u, mant = h & 1023u, bits;
    if (exp == 0u) {
        if (!mant) bits = sign;
        else {
            int e = -14;
            while (!(mant & 1024u)) { mant <<= 1; --e; }
            bits = sign | ((uint32_t)(e + 127) << 23) | ((mant & 1023u) << 13);
        }
    } else if (exp == 31u) bits = sign | 0x7f800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, sizeof f); return f;
}
static inline void x5r_decode_row(const uint8_t *entry128, float *out64, unsigned *rewritten) {
    (void)rewritten;
    uint16_t h = (uint16_t)(((unsigned)entry128[32] << 8) | entry128[33]);
    float sc = g3_exact_fp16(h);
    for (unsigned m = 0; m < 32; ++m) {
        out64[2 * m] = (float)((int)(entry128[m] >> 4) - 8) * sc;
        out64[2 * m + 1] = (float)((int)(entry128[m] & 15u) - 8) * sc;
    }
}

/* CPU epilogue. q6 = 1024 Q6 sums (K = 0..511, V = 512..1023), act_scale from t64_quantize_act. x_in is the model state; the
 * updated state goes to x_out (may equal x_in). Exactly the e2e_core.c Engram block: float(q6) * (act_scale/64), RMSNorm
 * eps 1e-6 (t64_rmsnorm), serial FP32 dot, gate = 1/(1+exp(-dot/sqrt(512))), x += gate*V. t64_expf is e_expf's body. */
static inline void x5r_epilogue(const float *x_in, const int32_t *q6, float act_scale, const float *h_norm, const float *k_norm,
                                float *x_out) {
    float k[X5E_VEC], v[X5E_VEC], hx[X5E_VEC], kn[X5E_VEC];
    float f = act_scale / 64.0f;
    for (unsigned r = 0; r < X5E_VEC; ++r) { k[r] = (float)q6[r] * f; v[r] = (float)q6[X5E_VEC + r] * f; }
    t64_rmsnorm(x_in, h_norm, X5E_VEC, hx);
    t64_rmsnorm(k, k_norm, X5E_VEC, kn);
    float dot = 0.0f;
    for (unsigned d = 0; d < X5E_VEC; ++d) dot += hx[d] * kn[d];
    float scaled = dot / 22.627416997969522f; /* sqrtf(512.0f), as e2e_core.c */
    float gate = 1.0f / (1.0f + t64_expf(-scaled));
    for (unsigned d = 0; d < X5E_VEC; ++d) x_out[d] = x_in[d] + gate * v[d];
}
#endif
