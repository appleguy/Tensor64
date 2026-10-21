/* Host replay of the SOL11 real-Engram X5 v6 hold run (X5V6_ENGRAM_REAL=1).
 * usage: host_engram_replay weights.bin prompts.bin engram_kv_fused.bin engram_norms.bin rows.bin
 *   rows.bin = 4 timed tokens x 8 rows x 34 bytes (the X5_ENGRAM_ROWS payloads, table order), raw card bytes.
 * Prefill 0..123 is exactly host_oracle.c (no update). For positions 124..127 the update is injected where the ROM applies it:
 * the prepare_layer hook of layer-pass index 1 (e_step calls it when the model is streamed), through the SAME shared header
 * (x5v6_engram_real.h) and the CPU kernels. Per timed token prints:
 *   id logits_crc x_before_crc k_q6_crc v_q6_crc x_after_crc scales_rewritten                                          */
#include "e2e_core.h"
#ifndef X5V6_G
#define X5V6_G 3
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "x5v6_engram_real.h"

static uint32_t rd32be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static uint8_t *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return NULL; }
    long z = ftell(f); if (z <= 0 || fseek(f, 0, SEEK_SET)) { fclose(f); return NULL; }
    uint8_t *p = aligned_alloc(64, ((size_t)z + 63u) & ~63u);
    if (!p || fread(p, 1, (size_t)z, f) != (size_t)z) { free(p); fclose(f); return NULL; }
    fclose(f); *n = (size_t)z; return p;
}
static uint32_t crc_i32be(const int32_t *v, unsigned n) { return x5e_crc32_i32be(v, n); }

static e_state *g_state;
static const uint8_t *g_fused, *g_rows;
static float g_norms[2 * X5E_VEC];
static unsigned g_tok_pass;               /* layer-pass index inside the current token */
static int g_timed = -1;                  /* timed-token index, -1 = prefill (no update) */
static uint32_t g_crc[4], g_rewritten;    /* x_before, k, v, x_after */

static bool replay_prepare_layer(void *ctx, e_model *m, unsigned group, unsigned layer) {
    (void)ctx; (void)m; (void)group; (void)layer;
    unsigned pidx = g_tok_pass++;
    if (pidx != 1 || g_timed < 0) return true;
    static float x[X5E_VEC], xo[X5E_VEC];
    static int16_t act[X5E_VEC] __attribute__((aligned(16)));
    static int32_t sums[X5E_VEC / 64], q6[2 * X5E_VEC];
    unsigned rw = 0;
    for (unsigned r = 0; r < X5E_LOOKUPS; ++r) {
        uint8_t entry[X5E_ENTRY_BYTES]; memset(entry, 0, sizeof entry);
        memcpy(entry, g_rows + ((size_t)g_timed * X5E_LOOKUPS + r) * X5R_ROW_BYTES, X5R_ROW_BYTES);
        x5r_decode_row(entry, x + r * X5E_ROW_ELEMS, &rw);
    }
    t64_quant q = {act, sums, 0.0f, X5E_VEC};
    t64_mat km = {X5R_KV_ROWS, 512, g_fused, g_fused + X5R_KV_CODES};
    if (!t64_quantize_act(x, X5E_VEC, &q) || !t64_gemv_i4_q6(&km, &q, q6)) return false;
    g_crc[0] = e_crc32_be_floats(g_state->x, X5E_VEC);
    x5r_epilogue(g_state->x, q6, q.scale, g_norms, g_norms + X5E_VEC, xo);
    memcpy(g_state->x, xo, sizeof xo);
    g_crc[1] = crc_i32be(q6, X5E_VEC); g_crc[2] = crc_i32be(q6 + X5E_VEC, X5E_VEC);
    g_crc[3] = e_crc32_be_floats(g_state->x, X5E_VEC); g_rewritten = rw;
    return true;
}

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    size_t wn = 0, pn = 0, fn = 0, nn = 0, rn = 0;
    uint8_t *weights = read_file(argv[1], &wn), *prompts = read_file(argv[2], &pn), *fused = read_file(argv[3], &fn),
            *norms = read_file(argv[4], &nn), *rows = read_file(argv[5], &rn);
    if (!weights || !prompts || !fused || !norms || !rows || pn < 276 || memcmp(prompts, "T64PRM01", 8) ||
        rd32be(prompts + 8) != 1 || rd32be(prompts + 12) != 1 || rd32be(prompts + 16) != 128) return 3;
    if (fn != X5R_KV_BYTES || nn != 2 * X5E_VEC * 4 || rn != 4 * X5E_LOOKUPS * X5R_ROW_BYTES) return 3;
    for (unsigned i = 0; i < 2 * X5E_VEC; ++i) { uint32_t u = rd32be(norms + 4 * i); memcpy(&g_norms[i], &u, 4); }
    g_fused = fused; g_rows = rows;
    static e_model m; static e_state s;
    if (!e_model_load(&m, weights, wn) || (m.n_layers != 3 && m.n_layers != 2 * X5V6_G)) return 4;
    m.is_streamed = true;                      /* only so e_step calls prepare_layer; no other effect on the host path */
    e_backend be = e_cpu_backend; be.prepare_layer = replay_prepare_layer;
    e_state_reset(&s); g_state = &s;
    const uint8_t *ids = prompts + 20; int token = 0;
    for (unsigned i = 0; i < 124; ++i) {
        unsigned id = ((unsigned)ids[2*i] << 8) | ids[2*i+1];
        g_tok_pass = 0; g_timed = -1;
        token = e_step(&m, &s, &be, id, false); if (token < 0) return 5;
    }
    for (unsigned i = 124; i < 128; ++i) {
        unsigned id = ((unsigned)ids[2*i] << 8) | ids[2*i+1];
        g_tok_pass = 0; g_timed = (int)(i - 124); memset(g_crc, 0, sizeof g_crc); g_rewritten = 0;
        token = e_step(&m, &s, &be, id, true);
        if (token < 0) return 6;
        printf("%u %08x %08x %08x %08x %08x %u\n", (unsigned)token, e_crc32_be_floats(s.logits, E_VOCAB), g_crc[0], g_crc[1],
               g_crc[2], g_crc[3], g_rewritten);
    }
    if (s.pos != 128) return 7;
    free(weights); free(prompts); free(fused); free(norms); free(rows); return 0;
}
