#include "e2e_core.h"
#ifndef X5V6_MOE_E
#define X5V6_MOE_E 0
#endif
#ifndef X5V6_G
#define X5V6_G 3
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
int main(int argc, char **argv) {
    if (argc != 3 + (X5V6_MOE_E != 0)) return 2;
    size_t wn = 0, pn = 0; uint8_t *weights = read_file(argv[1], &wn), *prompts = read_file(argv[2], &pn);
    if (!weights || !prompts || pn < 276 || memcmp(prompts, "T64PRM01", 8) ||
        rd32be(prompts + 8) != 1 || rd32be(prompts + 12) != 1 || rd32be(prompts + 16) != 128) return 3;
    static e_model m; static e_state s;
    if (!e_model_load(&m, weights, wn) || (m.n_layers != 3 && m.n_layers != 2 * X5V6_G) || !g3_host_setup(&m)) return 4;
#if X5V6_MOE_E
    if (!load_experts(argv[3], m.n_layers)) return 8;
    e_backend be = e_cpu_backend;
    be.moe_select = select_expert;
#if X5V6_A2 && X5V6_MOE_ROUTER_GEMV
    be.moe_routes_ready = host_routes_ready;
#endif
#else
    const e_backend be = e_cpu_backend;
#endif
#if X5V6_MOE_ROUTER_GEMV
    x5v6_router_init();
#endif
    e_state_reset(&s);
    const uint8_t *ids = prompts + 20; int token = 0;
    /* Prefill positions 0..123 untimed, without logits (same as v4 prefill) */
    for (unsigned i = 0; i < 124; ++i) {
        unsigned id = ((unsigned)ids[2*i] << 8) | ids[2*i+1];
        token = e_step(&m, &s, &be, id, false); if (token < 0) return 5;
    }
    /* Timed steady-state window positions 124..127 with logits */
    for (unsigned i = 124; i < 128; ++i) {
        unsigned id = ((unsigned)ids[2*i] << 8) | ids[2*i+1];
#if X5V6_A2 && X5V6_MOE_ROUTER_GEMV
        fprintf(stderr,"HOST,X5_A2_ROUTE,pos=%u,routes=",i);
        for (unsigned layer=0;layer<2*X5V6_G;++layer)
            fprintf(stderr,layer?",%u":"%u",(unsigned)host_routes[i][layer]);
        fprintf(stderr,",margin_units=");
        for (unsigned layer=0;layer<2*X5V6_G;++layer)
            fprintf(stderr,layer?",%ld":"%ld",(long)host_margins[i][layer]);
        fprintf(stderr,"\n");
#endif
        token = e_step(&m, &s, &be, id, true);
        if (token < 0) return 6;
        printf("%u %08x\n", (unsigned)token, e_crc32_be_floats(s.logits, E_VOCAB));
    }
    if (s.pos != 128) return 7;
    free(weights); free(prompts);
#if X5V6_MOE_E
    free(moe_bank);
#endif
    return 0;
}
