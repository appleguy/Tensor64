/* CDB3 integer CPU oracle. Reads the full exported table independently of the
 * guest sector backend, and feeds each greedy prediction back into the model. */
#define X5V6_CDB3_IMPL 1
#include "e2e_core.h"
#include "e2e_probe.h"
#ifndef X5V6_CDB3
#define X5V6_CDB3 1
#endif
#ifndef X5V6_G
#define X5V6_G 5
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { H_GROUPS = X5V6_G, H_LPG = 2, H_LAYERS = 2 * X5V6_G };
static const unsigned MAT_ROWS[E_NMAT] = {E_QD, 128, 128, E_D, E_F, E_F, E_D};
static const unsigned MAT_COLS[E_NMAT] = {E_D, E_D, E_D, E_QD, E_D, E_D, E_F};

static uint32_t rd32be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static float rdf32be(const uint8_t *p) {
    uint32_t u = rd32be(p); float f; memcpy(&f, &u, 4); return f;
}
static size_t align64(size_t n) { return (n + 63u) & ~(size_t)63u; }
static uint8_t *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return NULL; }
    long z = ftell(f); if (z <= 0 || fseek(f, 0, SEEK_SET)) { fclose(f); return NULL; }
    uint8_t *p = aligned_alloc(64, ((size_t)z + 63u) & ~63u);
    if (!p || fread(p, 1, (size_t)z, f) != (size_t)z) { free(p); fclose(f); return NULL; }
    fclose(f); *n = (size_t)z; return p;
}

typedef struct {
    const uint8_t *group;
    uint32_t expert_off[H_LPG], expert_bytes[H_LPG];
} h_image;
static h_image images[H_GROUPS];
static e_model m_global;
static e_state s_global;

static bool read_resident(e_model *m, const uint8_t *b, size_t n) {
    if (n < 64 || memcmp(b, "T64X5R01", 8) || rd32be(b + 8) != 5) return false;
    uint32_t off[5], sz[5];
    for (unsigned i = 0; i < 5; ++i) { off[i] = rd32be(b + 16 + i * 8); sz[i] = rd32be(b + 20 + i * 8); }
    if (sz[0] != E_VOCAB * E_D / 2 || sz[1] != E_VOCAB * E_D / 256 ||
        sz[2] != E_D * 4 || sz[3] < E_CTX * 32 * 4 || sz[4] < E_CTX * 32 * 4) return false;
    m->n_layers = H_LAYERS; m->n_groups = H_GROUPS;
    for (unsigned g = 0; g < H_GROUPS; ++g) m->loops_per_group[g] = H_LPG;
    m->is_streamed = true;
    m->emb.rows = E_VOCAB; m->emb.cols = E_D;
    m->emb.codes = b + off[0]; m->emb.scales = b + off[1];
    for (unsigned i = 0; i < E_D; ++i) m->final_norm[i] = rdf32be(b + off[2] + i * 4);
    for (unsigned i = 0; i < E_CTX * 32; ++i) {
        ((float *)m->rope_cos)[i] = rdf32be(b + off[3] + i * 4);
        ((float *)m->rope_sin)[i] = rdf32be(b + off[4] + i * 4);
    }
    return true;
}

static bool read_group(uint8_t *b, size_t n, h_image *im, unsigned g) {
    if (n < 64 || memcmp(b, "T64MOE01", 8) || rd32be(b + 8) != H_LPG || rd32be(b + 12) != 10) return false;
    im->group = b;
    uint32_t layer_off[H_LPG], layer_bytes[H_LPG];
    for (unsigned l = 0; l < H_LPG; ++l) {
        layer_off[l] = rd32be(b + 16 + l * 16);
        layer_bytes[l] = rd32be(b + 20 + l * 16);
        im->expert_off[l] = rd32be(b + 24 + l * 16);
        im->expert_bytes[l] = rd32be(b + 28 + l * 16);
        if (!layer_bytes[l] || !im->expert_bytes[l]) return false;
    }
    for (unsigned l = 0; l < H_LPG; ++l) {
        unsigned gl = g * H_LPG + l;
        const uint8_t *p = b + layer_off[l], *q = p;
        for (unsigned k = 0; k < E_NMAT; ++k) {
            e_mat *w = &m_global.w[gl][k];
            w->rows = MAT_ROWS[k]; w->cols = MAT_COLS[k];
            w->codes = q; q += MAT_ROWS[k] * MAT_COLS[k] / 2;
            q = p + align64((size_t)(q - p));
            w->scales = q; q += (MAT_ROWS[k] / 8) * ((MAT_COLS[k] + 63) / 64) * 2;
            q = p + align64((size_t)(q - p));
        }
        for (unsigned d = 0; d < E_D; ++d) m_global.attn_norm[gl][d] = rdf32be(q + 4 * d);
        q = p + align64((size_t)(q - p) + E_D * 4);
        for (unsigned d = 0; d < E_D; ++d) m_global.ffn_norm[gl][d] = rdf32be(q + 4 * d);
        q = p + align64((size_t)(q - p) + E_D * 4);
        unsigned step_base = g * H_LPG * 2 + l;
        for (unsigned r = 0; r < H_LPG; ++r) {
            for (unsigned d = 0; d < E_D; ++d) m_global.step_embed[step_base + r * H_LPG][d] = rdf32be(q + 4 * d);
            q += E_D * 4;
            q = p + align64((size_t)(q - p));
        }
        size_t record_end = (size_t)(q - p);
        if (record_end > layer_bytes[l] || layer_bytes[l] - record_end >= 64) return false;
    }
    return true;
}

static bool select_expert(void *unused, e_model *m, void *vs, unsigned layer) {
    (void)unused;
    e_state *s = vs;
    unsigned e = s->moe_current[layer];
    if (e >= 10 || layer >= m->n_layers) { fprintf(stderr, "select bad layer=%u e=%u\n", layer, e); return false; }
    unsigned g = layer / H_LPG, l = layer % H_LPG;
    const h_image *im = &images[g];
    const uint8_t *expert = im->group + im->expert_off[l] + (size_t)e * im->expert_bytes[l];
    const uint8_t *p = expert;
    for (unsigned i = 0; i < 3; ++i) {
        e_mat *w = &m->moe_w[layer][i];
        w->rows = i < 2 ? 640 : E_D; w->cols = i < 2 ? E_D : 640;
        p = expert + align64((size_t)(p - expert));
        w->codes = p; p += (size_t)w->rows * w->cols / 2;
        p = expert + align64((size_t)(p - expert));
        w->scales = p; p += (w->rows / 8) * ((w->cols + 63) / 64) * 2;
    }
    return true;
}

static bool read_sector(void *ctx, uint32_t lba, uint8_t *dst) {
    FILE *f = ctx;
    return lba < CDB3_SD_SECTORS && !fseek(f, (long)lba * 512, SEEK_SET) &&
           fread(dst, 1, 512, f) == 512;
}

int main(int argc, char **argv) {
    if (argc != 10) return 2; /* resident, g0..g4, aux, prompts, table image */
    size_t rn = 0, pn = 0;
    uint8_t *resident = read_file(argv[1], &rn);
    uint8_t *prompts = read_file(argv[8], &pn);
    if (!resident || !prompts || pn < 22 || memcmp(prompts, "T64PRM01", 8) ||
        rd32be(prompts + 8) != 1 || rd32be(prompts + 12) != 1) return 3;
    unsigned prefix = rd32be(prompts + 16);
    if (!prefix || prefix > E_CTX - (CDB3_DECODE_TOKENS - 1) || pn != 20 + 2 * prefix) return 3;
    if (!read_resident(&m_global, resident, rn)) return 4;
    for (unsigned g = 0; g < H_GROUPS; ++g) {
        size_t gn = 0;
        uint8_t *blob = read_file(argv[2 + g], &gn);
        if (!blob || !read_group(blob, gn, &images[g], g)) return 5;
    }
    size_t an = 0;
    uint8_t *aux = read_file(argv[7], &an);
    if (!aux || !x5v6_cdb3_bind(aux, an)) return 6;
    FILE *sd = fopen(argv[9], "rb");
    if (!sd) return 7;
    e_backend be = e_cpu_backend;
    be.moe_select = select_expert;
    const char *probe_env = getenv("CDB3_PROBE");
    const unsigned probe_on = probe_env && probe_env[0] == '1';
    const char *prompt_env = getenv("CDB3_PROMPT_INDEX");
    e_probe_prompt = prompt_env ? (unsigned)atoi(prompt_env) : 0u;
    const char *off_env = getenv("CDB3_ENGRAM_OFF");
    e_engram_off = off_env && off_env[0] == '1';
    e_probe_s = &s_global;
    if (probe_on) e_stage_hook = e_probe_hook;
    e_state_reset(&s_global);
    if (!x5v6_cdb3_default_routes(s_global.moe_next, s_global.moe_gate_next)) return 7;
    x5v6_cdb3_history hist = {E_VOCAB, E_VOCAB};
    const uint8_t *ids = prompts + 20;
    int token = 0;
    for (unsigned i = 0; i < prefix + CDB3_DECODE_TOKENS - 1; ++i) {
        unsigned id = i < prefix ? ((unsigned)ids[2*i] << 8) | ids[2*i+1] : (unsigned)token;
        bool logits = i + 1 >= prefix;
        if (id >= E_VOCAB || !x5v6_cdb3_read_rows(&hist, id, s_global.engram_mem, read_sector, sd)) return 8;
        e_probe_on = probe_on && (i == 0 || i + 1 == prefix);
        token = e_step(&m_global, &s_global, &be, id, logits);
        if (e_probe_on) { e_probe_on = 0; e_probe_done(); }
        if (token < 0) { fprintf(stderr, "step failed pos=%u id=%u\n", i, id); return 9; }
        if (logits) printf("%u %u %u %08x %08x\n", i, id, (unsigned)token,
                           e_crc32_be_floats(s_global.logits, E_VOCAB),
                           e_crc32_be_floats(s_global.engram_mem, E_D));
    }
    fclose(sd);
    return 0;
}
