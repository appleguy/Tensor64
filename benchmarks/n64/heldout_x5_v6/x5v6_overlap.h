/* Opt-in W7 P1+P2 pipeline for streamed x5v6 F1344 dense layers.
 * The 7 x 192 layout preserves 64-row tiles and permits CPU SwiGLU(k)
 * while the RSP computes gate/up(k+1). Never issues a weight PI DMA.
 * Included only under X5V6_OVERLAP; the builder strips its whole include
 * from default-off ROMs.
 */
#ifndef X5V6_OVERLAP_H
#define X5V6_OVERLAP_H
#include "w7_pipe.h"
enum { X5O_CHUNK_ROWS = 192, X5O_CHUNKS = E_F / X5O_CHUNK_ROWS };
_Static_assert(E_F == 1344 && X5O_CHUNKS == 7, "x5v6 overlap v1 is F1344 dense only");
_Static_assert(X5O_CHUNK_ROWS % 64 == 0, "64-row tiled weights");

static uint16_t x5o_k[E_NH * E_CTX * 2] __attribute__((aligned(64)));
static uint16_t x5o_v[E_NH * E_HD * 2] __attribute__((aligned(64)));
static uint16_t x5o_f[2 * E_F * 2] __attribute__((aligned(64)));
static rspq_syncpoint_t x5o_ks[E_NH], x5o_vs[E_NH], x5o_fs[X5O_CHUNKS];
static e_state *x5o_as, *x5o_fs_state;
static unsigned x5o_layer;
static const e_mat *x5o_wg, *x5o_wu;
#if X5V6_WCHECK
static uint8_t x5o_sig_parts[2][X5O_CHUNKS][64] __attribute__((aligned(64)));
static uint8_t x5o_sig_acc[2][WC_SIG_BYTES];
static bool x5o_sig_bad;

static bool x5o_sig_chunk(unsigned up, unsigned chunk) {
    const uint8_t *part = x5o_sig_parts[up][chunk];
    uint8_t *acc = x5o_sig_acc[up];
    for (unsigned i = 0; i < WC_SIG_BYTES; i += 2) {
        unsigned a = ((unsigned)acc[i] << 8) | acc[i + 1];
        unsigned b = ((unsigned)part[i] << 8) | part[i + 1];
        a = (a + b) & 0xffffu;
        acc[i] = (uint8_t)(a >> 8); acc[i + 1] = (uint8_t)a;
    }
    if (chunk + 1 != X5O_CHUNKS) return true;
    memcpy(wc_sig, acc, WC_SIG_BYTES);
    unsigned idx = x5o_layer * E_NMAT + (up ? 5u : 4u);
    wc_cnt.cmds++;  /* one logical matrix check spans seven chunk commands */
    if (wc_sig_ok((int)idx)) return true;
    wc_cnt.sig_mismatch++;
    x5o_sig_bad = true;
    return false;
}
#endif

static bool x5o_wait(rspq_syncpoint_t sp, unsigned what, unsigned part) {
    uint64_t spent = 0;
    x5t(EV_RSP_WAIT_BEG, (uint16_t)((what << 12) | part));
    bool ok = w7_sp_wait(sp, &spent);
    x5t(EV_RSP_WAIT_END, (uint16_t)((what << 12) | part));
    if (!ok) X5_STEP_FAIL("overlap_rsp_timeout", "kind=%u,part=%u", what, part);
    return ok;
}
static bool x5o_key_issue(void *ctx, unsigned h) {
    (void)ctx;
    rspq_write(kv_overlay, 0, w7_phys24(x5o_as->kc[x5o_layer][h / 4]),
               w7_phys24(x5o_as->qcodes + h * E_HD),
               w7_phys24(x5o_k + h * E_CTX * 2), E_CTX);
    x5t(EV_RSP_SUBMIT, rsp_arg(1));
    x5t(EV_OVL_KEY_ISSUE, (uint16_t)h);
    x5o_ks[h] = w7_sp_new();
    return true;
}
static bool x5o_key_wait(void *ctx, unsigned h) {
    (void)ctx;
    if (!x5o_wait(x5o_ks[h], 1, h)) return false;
    kernel_cache_inv(x5o_k + h * E_CTX * 2, E_CTX * 4u);
    unpack_dots(x5o_k + h * E_CTX * 2, E_CTX, x5o_as->kdots + h * E_CTX);
    x5t(EV_OVL_KEY_DONE, (uint16_t)h);
    return true;
}
static bool x5o_softmax(void *ctx, unsigned h) {
    (void)ctx;
    w7_softmax_head(x5o_as, x5o_layer, h);
    kernel_cache_wb(x5o_as->wcodes + h * E_CTX, E_CTX * sizeof(int16_t));
    x5t(EV_OVL_SOFTMAX, (uint16_t)h);
    return true;
}
static bool x5o_val_issue(void *ctx, unsigned h) {
    (void)ctx;
    rspq_write(kv_overlay, 1, w7_phys24(x5o_as->vc[x5o_layer][h / 4]),
               w7_phys24(x5o_as->wcodes + h * E_CTX),
               w7_phys24(x5o_v + h * E_HD * 2), E_CTX);
    x5t(EV_RSP_SUBMIT, rsp_arg(2));
    x5t(EV_OVL_VAL_ISSUE, (uint16_t)h);
    x5o_vs[h] = w7_sp_new();
    return true;
}
static bool x5o_val_wait(void *ctx, unsigned h) {
    (void)ctx;
    if (!x5o_wait(x5o_vs[h], 2, h)) return false;
    kernel_cache_inv(x5o_v + h * E_HD * 2, E_HD * 4u);
    unpack_dots(x5o_v + h * E_HD * 2, E_HD, x5o_as->vdots + h * E_HD);
    x5t(EV_OVL_VAL_DONE, (uint16_t)h);
    return true;
}
static bool x5o_attention(void *ctx, void *s, unsigned layer) {
    (void)ctx;
    x5o_as = (e_state *)s; x5o_layer = layer;
    const w7_attn_ops ops = {NULL, x5o_key_issue, x5o_key_wait,
                            x5o_softmax, x5o_val_issue, x5o_val_wait};
    return w7_attn_pipeline(&ops);
}
static bool x5o_ffn_issue(unsigned chunk, bool up) {
    const e_mat *m = up ? x5o_wu : x5o_wg;
    unsigned r = chunk * X5O_CHUNK_ROWS;
    const uint8_t *codes = m->codes + (size_t)r * m->cols / 2;
    const uint8_t *scales = m->scales + (size_t)r * m->cols / 256;
    uint16_t *dst = x5o_f + (up ? E_F * 2 : 0) + r * 2;
    rspq_write(scaled_overlay, 1, w7_phys24(codes),
               w7_phys24(x5o_fs_state->quant.act), w7_phys24(dst),
               X5O_CHUNK_ROWS, w7_phys24(scales),
               w7_phys24(x5o_fs_state->quant.sums), m->cols / 64,
#if X5V6_WCHECK
               w7_phys24(x5o_sig_parts[up ? 1u : 0u][chunk]));
#else
               0);
#endif
    x5t(EV_RSP_SUBMIT, rsp_arg(0));
    x5t(EV_OVL_FFN_ISSUE, (uint16_t)((chunk << 1) | (unsigned)up));
    if (up) x5o_fs[chunk] = w7_sp_new();
    return true;
}
static bool x5o_ffn_wait(unsigned chunk) {
    if (!x5o_wait(x5o_fs[chunk], 3, chunk)) return false;
    unsigned r = chunk * X5O_CHUNK_ROWS;
    uint16_t *g = x5o_f + r * 2, *u = x5o_f + E_F * 2 + r * 2;
    kernel_cache_inv(g, X5O_CHUNK_ROWS * 4u);
    kernel_cache_inv(u, X5O_CHUNK_ROWS * 4u);
#if X5V6_WCHECK
    kernel_cache_inv(x5o_sig_parts[0][chunk], WC_SIG_BYTES);
    kernel_cache_inv(x5o_sig_parts[1][chunk], WC_SIG_BYTES);
    (void)x5o_sig_chunk(0, chunk);
    (void)x5o_sig_chunk(1, chunk);
#endif
    unpack_dots(g, X5O_CHUNK_ROWS, x5o_fs_state->q6 + r);
    unpack_dots(u, X5O_CHUNK_ROWS, x5o_fs_state->q6 + E_F + r);
    x5t(EV_OVL_FFN_DONE, (uint16_t)chunk);
    return true;
}
static void x5o_ffn_cpu(unsigned chunk) {
    unsigned r = chunk * X5O_CHUNK_ROWS;
    float f = x5o_fs_state->quant.scale / 64.0f;
    x5t(EV_OVL_FFN_CPU_BEG, (uint16_t)chunk);
    uint32_t t0 = TICKS_READ();
    w7_epilogue(x5o_fs_state->q6 + r, f, x5o_fs_state->gate + r, X5O_CHUNK_ROWS);
    w7_epilogue(x5o_fs_state->q6 + E_F + r, f, x5o_fs_state->up + r, X5O_CHUNK_ROWS);
    x5o_fs_state->ticks[S_EPI] += (uint32_t)(TICKS_READ() - t0);
    t0 = TICKS_READ();
    t64_swiglu(x5o_fs_state->gate + r, x5o_fs_state->up + r, X5O_CHUNK_ROWS, x5o_fs_state->ff + r);
    x5o_fs_state->ticks[S_ACT] += (uint32_t)(TICKS_READ() - t0);
    x5t(EV_OVL_FFN_CPU_END, (uint16_t)chunk);
}
static bool x5o_ffn(void *ctx, const void *mp, void *sp, unsigned layer) {
    (void)ctx;
    const e_model *m = (const e_model *)mp;
    x5o_fs_state = (e_state *)sp;
#if X5V6_WCHECK
    x5o_layer = layer;
#endif
    x5o_wg = &m->w[layer][M_WG]; x5o_wu = &m->w[layer][M_WU];
    if (x5o_wg->rows != E_F || x5o_wu->rows != E_F ||
        x5o_wg->cols != E_D || x5o_wu->cols != E_D) return false;
    kernel_cache_wb(x5o_fs_state->quant.act, E_D * sizeof(int16_t));
    kernel_cache_wb(x5o_fs_state->quant.sums, (E_D / 64) * sizeof(int32_t));
    /* The retry loop exists only with WCHECK: plain builds keep the single
     * straight-line pass so their code is unchanged. */
#if X5V6_WCHECK
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        memset(x5o_sig_acc, 0, sizeof x5o_sig_acc);
        x5o_sig_bad = false;
#else
    {
#endif
        /* Queue all 14 commands to disjoint buffers, then consume completed
         * chunks on CPU while the RSP works through later commands. */
        for (unsigned c = 0; c < X5O_CHUNKS; ++c)
            if (!x5o_ffn_issue(c, false) || !x5o_ffn_issue(c, true)) return false;
        for (unsigned c = 0; c < X5O_CHUNKS; ++c) {
            if (!x5o_ffn_wait(c)) return false;
            x5o_ffn_cpu(c);
        }
#if X5V6_WCHECK
        if (x5o_sig_bad) {
            unsigned idx = layer * E_NMAT + 4u;
            if (attempt || !wc_recover_idx((int)idx)) {
                wc_cnt.fail++;
                X5_STEP_FAIL("wcheck_unrecoverable_cmd", "idx=%u,pass=%u,try=%u", idx, stream.model_pass_index, attempt + 1u);
                return false;
            }
            wc_cnt.recovered++;
            continue;
        }
        break;
#endif
    }
    if (stream.policy == POL_SD_SCHED && sd_pending &&
        w7_chain_sd_gap_ready(&chain) && !sd_service(false)) return false;
#if X5V6_SD_STAGE_CHECK
    if (sd_stage_failed) return false;
#endif
    return true;
}
#endif
