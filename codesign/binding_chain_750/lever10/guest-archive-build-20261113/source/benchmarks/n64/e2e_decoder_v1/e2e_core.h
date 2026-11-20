#ifndef T64_E2E_CORE_H
#define T64_E2E_CORE_H
#include "x5v6_moe.h"
/* Portable e2e decoder core (host + N64). Arithmetic contract is bit-identical to
 * experiments/t64_quality/e2e_decoder_v1/sim_e2e_v1.py: exact integer GEMV/attention dots,
 * single IEEE binary32 ops elsewhere, deterministic exp. Build with -ffp-contract=off. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Shape knobs (config-only retargeting; defaults are the trained L30 decoder). Must match the weights blob
 * (experiments/t64_quality/e2e_decoder_v1/blobfmt.py reads T64_E2E_F / T64_E2E_LOOPS). */
#ifndef E_F_CFG
#define E_F_CFG 1024
#endif
#ifndef E_LOOPS_CFG
#define E_LOOPS_CFG 4
#endif
#ifndef X5V6_CTX
#define X5V6_CTX 128
#endif
#ifndef X5V6_VOCAB
#define X5V6_VOCAB 8192
#endif
#ifndef X5V6_G
#define X5V6_G 3
#endif
#ifndef X5V6_R
#define X5V6_R 2
#endif
#define X5V6_STEPS (2 * X5V6_G * X5V6_R > 3 * E_LOOPS_CFG ? 2 * X5V6_G * X5V6_R : 3 * E_LOOPS_CFG)
enum { E_D = 512, E_F = E_F_CFG, E_NH = 8, E_NKV = 2, E_HD = 64, E_CTX = X5V6_CTX, E_VOCAB = X5V6_VOCAB,
       E_LAYERS = 2 * X5V6_G, E_LOOPS = E_LOOPS_CFG, E_STEPS = X5V6_STEPS, E_NMAT = 7,
       E_MAXCOLS = (E_F_CFG > 512 ? E_F_CFG : 512) };
enum { M_WQ, M_WK, M_WV, M_WO, M_WG, M_WU, M_WD };

typedef struct { unsigned rows, cols; const uint8_t *codes, *scales; } e_mat;
typedef struct {
    unsigned n_layers, n_groups, loops_per_group[X5V6_G];
    bool is_streamed;
    e_mat w[E_LAYERS][E_NMAT];
    e_mat moe_w[E_LAYERS][3]; /* one selected expert, streamed */
    e_mat emb;
    /* Both fields must be configured together. The row callback fills a
     * caller-owned float vector and must serialize with the PI/SD scheduler. */
    bool (*g3_read_input)(void *ctx, unsigned token, float *out);
    void *g3_input_ctx;
    e_mat g3_head_a, g3_head_b;
    const float *g3_router_asset;
    float attn_norm[E_LAYERS][E_D], ffn_norm[E_LAYERS][E_D], final_norm[E_D], step_embed[E_STEPS][E_D];
    float rope_cos[E_CTX][32], rope_sin[E_CTX][32];
} e_model;

typedef struct { int16_t act[E_MAXCOLS] __attribute__((aligned(16))); int32_t sums[(E_MAXCOLS + 63) / 64]; float scale; } e_quant;

/* Profiling stages (ticks accumulated by e_step when clock != NULL). */
enum { S_EMBED, S_NORM, S_QUANT, S_GEMV, S_EPI, S_ROPE, S_KVSTORE, S_AQUANT, S_AKEY, S_ASOFT, S_AVAL, S_AFIN,
       S_ACT, S_HEAD, S_ARGMAX, S_NSTAGE };
extern const char *const e_stage_names[S_NSTAGE];
extern void (*e_stage_hook)(unsigned stage, unsigned begin);

typedef struct e_backend {
    void *ctx;
    /* act already quantized (q); out_q6[rows] receives sum over tiles of floor(dot*Q15/512). */
    bool (*gemv)(void *ctx, const e_mat *m, const e_quant *q, int32_t *out_q6);
    /* qcodes[8][64] int16 -> dots[8][128] int32 over all 128 slots (GQA kv=h/4). */
    bool (*key_dots)(void *ctx, unsigned layer, const int16_t *qcodes, int32_t *dots);
    /* wcodes[8][128] int16 -> dots[8][64] int32. */
    bool (*value_dots)(void *ctx, unsigned layer, const int16_t *wcodes, int32_t *dots);
    /* Called after the CPU wrote RSP-visible memory (cache writeback on N64; NULL on host). */
    void (*sync_out)(void *ctx, const void *ptr, size_t bytes);
    bool (*stream_group)(void *ctx, e_model *model, unsigned group);
    bool (*prepare_layer)(void *ctx, e_model *model, unsigned group, unsigned layer);
    bool (*token_end)(void *ctx, e_model *model);
    bool (*moe_select)(void *ctx, e_model *model, void *state, unsigned layer);
    void (*moe_routes_ready)(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n);
    void (*shared_retire)(void *ctx);
    bool (*gemv_tile)(void *ctx, const e_mat *m, const e_quant *q, float *out);
    bool (*attention_core)(void *ctx, void *state, unsigned layer);
    bool (*ffn_gate_up)(void *ctx, const void *model, void *state, unsigned layer);
    bool (*ffn_expert_cached)(void *ctx, const void *model, void *state, unsigned layer);
} e_backend;

typedef struct {
    float x[E_D], n[E_D], q[E_D], k[128], v[128], a[E_D], o[E_D], gate[E_F], up[E_F], ff[E_F], down[E_D];
    float logits[E_VOCAB];
    int32_t q6[E_VOCAB];
    int16_t qcodes[E_NH * E_HD] __attribute__((aligned(16))), wcodes[E_NH * E_CTX] __attribute__((aligned(16)));
    float qscale[E_NH], wscale[E_NH];
    int32_t kdots[E_NH * E_CTX], vdots[E_NH * E_HD];
    e_quant quant __attribute__((aligned(16)));
    /* K bank per (layer,kvh): [pos/8][dim64][pos%8]; V bank: [pos][dim64]. */
    int8_t kc[E_LAYERS][2][E_CTX * E_HD] __attribute__((aligned(16)));
    int8_t vc[E_LAYERS][2][E_CTX * E_HD] __attribute__((aligned(16)));
    float ks[E_LAYERS][2][E_CTX], vs[E_LAYERS][2][E_CTX];
    uint8_t moe_current[E_LAYERS], moe_next[E_LAYERS];
    float g3_gate_current[E_LAYERS], g3_gate_next[E_LAYERS], g3_shared[E_D];
    unsigned pos;
    uint32_t (*clock)(void);
    uint64_t ticks[S_NSTAGE]; /* accumulated wrap-safe deltas of the 32-bit clock */
} e_state;

bool e_model_load(e_model *m, const uint8_t *blob, size_t len);
void e_state_reset(e_state *s);
int e_code(const e_mat *m, unsigned r, unsigned c);
unsigned e_scale_q15(const e_mat *m, unsigned r, unsigned g);
extern const e_backend e_cpu_backend;
/* Returns argmax token (>=0) when want_logits, 0 when not, -1 on numeric/range error. */
int e_step(const e_model *m, e_state *s, const e_backend *be, unsigned token, bool want_logits);
uint32_t e_crc32_be_floats(const float *x, unsigned n);
uint32_t e_crc32(uint32_t crc, const void *p, size_t n); /* crc starts at 0 */
float e_expf(float x);
#endif
