/* Host helper for experiments/t64_quality/test_heldout_x5_v6_engram_real.py (SOL11 real Engram v2 header x5v6_engram_real.h).
 *   hash                      stdin "j p2 p1 cur" lines -> "idx lba entry"
 *   sanitize                  stdin hex u16 lines -> "hex_out rewritten"
 *   fused fused.bin k.bin v.bin mem_f32be.bin
 *                             CPU oracle over the fused 1024x512 matrix == the split 512x512 K and V references, all 1024 Q6
 *   epilogue q6_i32be.bin x_f32be.bin norms_f32be.bin act_scale_f32be.bin
 *                             prints x_after as BE f32 hex; runs it twice and fails on any bit difference */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "x5v6_engram_real.h"

static uint8_t *slurp(const char *p, size_t want) {
    FILE *f = fopen(p, "rb"); if (!f) return NULL;
    uint8_t *b = malloc(want + 1); size_t n = fread(b, 1, want + 1, f); fclose(f);
    if (n != want) { free(b); return NULL; }
    return b;
}
static uint32_t be32(const uint8_t *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static float bef(const uint8_t *p) { uint32_t u = be32(p); float f; memcpy(&f, &u, 4); return f; }

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    if (!strcmp(argv[1], "hash")) {
        unsigned j, p2, p1, cur;
        while (scanf("%u %u %u %u", &j, &p2, &p1, &cur) == 4) {
            uint32_t idx = x5r_row_index(j, p2, p1, cur), e; uint32_t lba = x5r_lba(j, idx, &e);
            printf("%u %u %u\n", idx, lba, e);
        }
        return 0;
    }
    if (!strcmp(argv[1], "sanitize")) {
        unsigned v;
        while (scanf("%x", &v) == 1) { unsigned rw = 0; uint16_t o = x5r_sanitize_scale((uint16_t)v, &rw); printf("%04x %u\n", o, rw); }
        return 0;
    }
    if (!strcmp(argv[1], "decode") && argc == 4) {
        uint8_t *sec = slurp(argv[2], 512);
        if (!sec) return 3;
        size_t off = (size_t)atoi(argv[3]);
        if (off + X5R_ROW_BYTES > 512) { free(sec); return 4; }
        float out[64]; unsigned rw = 0;
        x5r_decode_row(sec + off, out, &rw);
        for (int i = 0; i < 64; ++i) {
            uint32_t u; memcpy(&u, &out[i], 4);
            printf("%08x\n", u);
        }
        free(sec);
        return 0;
    }
    if (!strcmp(argv[1], "fused") && argc == 6) {
        uint8_t *f = slurp(argv[2], X5R_KV_BYTES), *k = slurp(argv[3], X5E_D * 512 / 2 + X5E_D * 512 / 256), *v = slurp(argv[4], X5E_D * 512 / 2 + X5E_D * 512 / 256),
                *m = slurp(argv[5], X5E_VEC * 4);
        if (!f || !k || !v || !m) return 3;
        static float mem[X5E_VEC]; static int16_t act[X5E_VEC] __attribute__((aligned(16))); static int32_t sums[8], qf[2 * X5E_D], qk[X5E_D], qv[X5E_D];
        for (unsigned i = 0; i < X5E_VEC; ++i) mem[i] = bef(m + 4 * i);
        t64_quant q = {act, sums, 0.0f, 512};
        t64_mat mf = {2 * X5E_D, 512, f, f + X5R_KV_CODES}, mk = {X5E_D, 512, k, k + X5E_D * 512 / 2}, mv = {X5E_D, 512, v, v + X5E_D * 512 / 2};
        if (!t64_quantize_act(mem, 512, &q) || !t64_gemv_i4_q6(&mf, &q, qf) || !t64_gemv_i4_q6(&mk, &q, qk) || !t64_gemv_i4_q6(&mv, &q, qv)) return 4;
        unsigned bad = 0;
        for (unsigned i = 0; i < X5E_D; ++i) bad += (qf[i] != qk[i]) + (qf[X5E_D + i] != qv[i]);
        printf("fused_mismatches=%u\n", bad);
        return bad ? 1 : 0;
    }
    if (!strcmp(argv[1], "epilogue") && argc == 6) {
        uint8_t *q6b = slurp(argv[2], 2 * X5E_D * 4), *xb = slurp(argv[3], X5E_D * 4), *nb = slurp(argv[4], 2 * X5E_D * 4), *sb = slurp(argv[5], 4);
        if (!q6b || !xb || !nb || !sb) return 3;
        static int32_t q6[2 * X5E_D]; static float x[X5E_D], hn[X5E_D], kn[X5E_D], o1[X5E_D], o2[X5E_D];
        for (unsigned i = 0; i < 2 * X5E_D; ++i) q6[i] = (int32_t)be32(q6b + 4 * i);
        for (unsigned i = 0; i < X5E_D; ++i) { x[i] = bef(xb + 4 * i); hn[i] = bef(nb + 4 * i); kn[i] = bef(nb + 4 * X5E_D + 4 * i); }
        float sc = bef(sb);
        x5r_epilogue(x, q6, sc, hn, kn, o1);
        x5r_epilogue(x, q6, sc, hn, kn, o2);
        if (memcmp(o1, o2, sizeof o1)) return 1;
        x5r_epilogue(x, q6, sc, hn, kn, x);          /* in-place (x_out == x_in) must agree too */
        if (memcmp(o1, x, sizeof o1)) return 1;
        for (unsigned i = 0; i < X5E_D; ++i) { uint32_t u; memcpy(&u, &o1[i], 4); printf("%08x\n", u); }
        return 0;
    }
    return 2;
}
