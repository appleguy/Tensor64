/* Host replay of the SOL11 real-Engram X5 v6 hold run (X5V6_ENGRAM_REAL=1).
 * usage: host_engram_replay weights.bin prompts.bin engram_kv_fused.bin engram_norms.bin rows.bin [moe_experts.bin]
 *   rows.bin = 4 timed tokens x 8 rows x 34 bytes (the X5_ENGRAM_ROWS payloads, table order), raw card bytes.
 * Prefill 0..123 is exactly host_oracle.c (no update). For positions 124..127 the update is injected where the ROM applies it:
 * the prepare_layer hook of layer-pass index 1 (e_step calls it when the model is streamed), through the SAME shared header
 * (x5v6_engram_real.h) and the CPU kernels. Per timed token prints:
 *   id logits_crc x_before_crc k_q6_crc v_q6_crc x_after_crc scales_rewritten                                          */
#include "e2e_core.h"
#include "t75_sampler.c"
static t64_t75 g3_t75;
#ifndef X5V6_MOE_E
#define X5V6_MOE_E 0
#endif
#ifndef X5V6_A2
#define X5V6_A2 0
#endif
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
static uint8_t sustained_rows[X5E_LOOKUPS * X5R_ROW_BYTES];
static uint8_t sustained_ids[2 * 256];
static FILE *sustained_bank;

/* File offsets are logical bank offsets, independent of physical extents. */
static bool sustained_load_rows(unsigned pos) {
    uint32_t cur = ((uint32_t)sustained_ids[2*pos] << 8) | sustained_ids[2*pos+1];
    uint32_t p1 = pos ? (((uint32_t)sustained_ids[2*(pos-1)] << 8) | sustained_ids[2*(pos-1)+1]) : X5R_SENTINEL;
    uint32_t p2 = pos >= 2 ? (((uint32_t)sustained_ids[2*(pos-2)] << 8) | sustained_ids[2*(pos-2)+1]) : X5R_SENTINEL;
    for (unsigned j=0; j<X5E_LOOKUPS; ++j) {
        uint32_t idx=x5r_row_index(j,p2,p1,cur);
        uint32_t start=j < 4 ? j*(uint32_t)X5R_SECTORS_O2 : 4u*X5R_SECTORS_O2+(j-4)*X5R_SECTORS_O3;
        long offset=(long)(start+idx/(uint32_t)X5R_PER_SECTOR)*512L + (long)(idx%(uint32_t)X5R_PER_SECTOR)*(long)X5R_ENTRY_STRIDE;
        if (fseek(sustained_bank,offset,SEEK_SET) || fread(sustained_rows+j*X5R_ROW_BYTES,1,X5R_ROW_BYTES,sustained_bank)!=X5R_ROW_BYTES) return false;
    }
    return true;
}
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

#if X5V6_MOE_E
static uint8_t *moe_bank;
static size_t moe_bytes, moe_record;
#if X5V6_A2 && X5V6_MOE_ROUTER_GEMV
static uint8_t host_routes[E_CTX][2 * X5V6_G];
static int32_t host_margins[E_CTX][2 * X5V6_G];
static void host_routes_ready(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n) {
    (void)ctx;
    if (next_pos >= E_CTX || n != 2 * X5V6_G) return;
    for (unsigned layer=0; layer<n; ++layer) {
        host_routes[next_pos][layer]=routes[layer];
        host_margins[next_pos][layer]=x5v6_router_margin_units[layer];
    }
}
#endif
static size_t align64(size_t n) { return (n + 63u) & ~(size_t)63u; }
static bool select_expert(void *unused, e_model *m, void *vs, unsigned layer) {
    e_state *s = vs;
    (void)unused;
    unsigned e = s->moe_current[layer];
    if (!moe_bank || e >= X5V6_MOE_E || layer >= m->n_layers) return false;
    const uint8_t *p = moe_bank + 16 + ((size_t)layer * X5V6_MOE_E + e) * moe_record;
    size_t o = 0;
    for (unsigned i = 0; i < 3; ++i) {
        unsigned rows = i < 2 ? X5V6_MOE_EXPERT : E_D, cols = i < 2 ? E_D : X5V6_MOE_EXPERT;
        e_mat *w = &m->moe_w[layer][i];
        w->rows = rows; w->cols = cols;
        o = align64(o);
        w->codes = p + o; o += (size_t)rows * cols / 2;
        o = align64(o);
        w->scales = p + o; o += (rows / 8) * ((cols + 63) / 64) * 2;
    }
    return align64(o) == moe_record;
}
static bool load_experts(const char *path, unsigned layers) {
    moe_bank = read_file(path, &moe_bytes);
    if (!moe_bank || moe_bytes < 16 || memcmp(moe_bank, "T64MOEH1", 8) ||
        rd32be(moe_bank + 8) != layers || rd32be(moe_bank + 12) != X5V6_MOE_E)
        return false;
    size_t off = 0;
    for (unsigned i = 0; i < 3; ++i) {
        unsigned rows = i < 2 ? X5V6_MOE_EXPERT : E_D, cols = i < 2 ? E_D : X5V6_MOE_EXPERT;
        off = align64(off) + (size_t)rows * cols / 2;
        off = align64(off) + (rows / 8) * ((cols + 63) / 64) * 2;
    }
    moe_record = align64(off);
    return moe_bytes == 16 + layers * X5V6_MOE_E * moe_record;
}
#endif

#include "host_binding.h"
#include "vsum_probe_hook.h"
int main(int argc, char **argv) {
    if (argc != 6 + (X5V6_MOE_E != 0)) return 2;
    size_t wn = 0, pn = 0, fn = 0, nn = 0;
    uint8_t *weights = read_file(argv[1], &wn), *prompts = read_file(argv[2], &pn), *fused = read_file(argv[3], &fn),
            *norms = read_file(argv[4], &nn);
    uint8_t *rows = sustained_rows; sustained_bank = fopen(argv[5], "rb");
    if (!weights || !prompts || !fused || !norms || !sustained_bank || E_CTX < 255 || pn < 276 || memcmp(prompts, "T64PRM01", 8) ||
        rd32be(prompts + 8) != 1 || rd32be(prompts + 12) != 1 || rd32be(prompts + 16) != 128) return 3;
    if (fn != X5R_KV_BYTES || nn != 2 * X5E_VEC * 4) return 3;
    for (unsigned i = 0; i < 2 * X5E_VEC; ++i) { uint32_t u = rd32be(norms + 4 * i); memcpy(&g_norms[i], &u, 4); }
    g_fused = fused; g_rows = rows;
    static e_model m; static e_state s;
    if (!e_model_load(&m, weights, wn) || (m.n_layers != 3 && m.n_layers != 2 * X5V6_G) || !g3_host_setup(&m)) return 4;
#if X5V6_MOE_E
    if (!load_experts(argv[6], m.n_layers)) return 8;
#endif
    m.is_streamed = true;                      /* only so e_step calls prepare_layer; no other effect on the host path */
    e_backend be = e_cpu_backend; be.prepare_layer = replay_prepare_layer;
    if (!g3_probe_setup()) return 14; be.value_dots = g3_probe_val;
#if X5V6_MOE_E
    be.moe_select = select_expert;
#if X5V6_A2 && X5V6_MOE_ROUTER_GEMV
    be.moe_routes_ready = host_routes_ready;
#endif
#endif
#if X5V6_MOE_ROUTER_GEMV
    x5v6_router_init();
#endif
    e_state_reset(&s); g_state = &s;
    memcpy(sustained_ids, prompts + 20, 256);
    if (!t64_t75_init(&g3_t75,E_VOCAB)) return 12;
    for (unsigned i=0;i<128;i++) {
        unsigned id=((unsigned)sustained_ids[2*i]<<8)|sustained_ids[2*i+1];
        if (!t64_t75_observe(&g3_t75,id)) return 12;
    }
    int token = 0;
    for (unsigned pos=0; pos<255; ++pos) {
        unsigned id = ((unsigned)sustained_ids[2*pos] << 8) | sustained_ids[2*pos+1];
        if (!sustained_load_rows(pos)) return 9;
        g_tok_pass=0; g_timed=0; memset(g_crc,0,sizeof g_crc); g_rewritten=0;
        token=e_step(&m,&s,&be,id,pos>=127);
        if (token < 0) return 10;
        if (pos>=127) {
            unsigned chosen;
            if (!t64_t75_select(&g3_t75,s.q6,E_VOCAB,&chosen) ||
                !t64_t75_observe(&g3_t75,chosen)) return 13;
            token=(int)chosen;
            unsigned out=pos-127;
            sustained_ids[2*(pos+1)]=(uint8_t)((unsigned)token>>8);
            sustained_ids[2*(pos+1)+1]=(uint8_t)token;
            printf("%u %u %u %08x %08x %08x %08x %08x %u\n", out,id,(unsigned)token,
                   e_crc32_be_floats(s.logits,E_VOCAB),g_crc[0],g_crc[1],g_crc[2],g_crc[3],g_rewritten);
        }
    }
    if (s.pos != 255) return 11;
    if (!g3_probe_finalize()) return 15;
    fclose(sustained_bank);
    free(weights); free(prompts); free(fused); free(norms);
#if X5V6_MOE_E
    free(moe_bank);
#endif
    return 0;
}
