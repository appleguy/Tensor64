/* W7 ROM A: decoder CPU/RSP overlap schedules P1, P2, P3, P6 against the unchanged resident control (b24 path).
 * Same model, prompt, cached_wait GEMV overlay, D-cache handling and 127-prefill + 1-decode protocol as X5 v3. Only the
 * order of CPU and RSP work changes; every case must reproduce the control's token id and logits CRC bit-exactly. */
#include "w7_common.h"
#include "crash_recovery.h"
#include "sol5_video.h"
#include "w7_pipe.h"
#include "w7a_expected.h"

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);

enum { N_CASES = 6, K_RAW_BYTES = E_NH * E_CTX * 4, V_RAW_BYTES = E_NH * E_HD * 4, F_RAW_BYTES = 2 * E_F * 4 };
/* One guarded block holds the pipelined cases' RSP output buffers; each buffer is 16-byte-line aligned and only the
 * CPU reads it, after invalidating exactly the range the RSP wrote. */
enum { K_OFF = GUARD_BYTES, V_OFF = K_OFF + K_RAW_BYTES + GUARD_BYTES, F_OFF = V_OFF + V_RAW_BYTES + GUARD_BYTES,
       PIPE_BLOCK_BYTES = F_OFF + F_RAW_BYTES + GUARD_BYTES };

typedef enum { CPU_NONE, CPU_SCORE, CPU_ROWS32 } cpu_plan;
typedef struct { const char *name, *blob; bool head_pipe, ffn_chunk; cpu_plan cpu; } case_cfg;
static const case_cfg CASES[N_CASES] = {
    {"ctrl_resident", "weights.bin", false, false, CPU_NONE},
    {"p1_head_pipe", "weights.bin", true, false, CPU_NONE},
    {"p2_ffn_chunk", "weights_p2.bin", false, true, CPU_NONE},
    {"p3_cpu_share", "weights_p3.bin", false, false, CPU_SCORE},
    {"p6_head_ffn", "weights_p2.bin", true, true, CPU_NONE},
    {"p3_cpu_rows32", "weights_p3.bin", false, false, CPU_ROWS32},
};

typedef struct {
    uint64_t gemv_cmds, head_cmds, key_cmds, val_cmds, rsp_waits;
    uint64_t wait_gemv, wait_head, wait_key, wait_val, wait_ffn, cache_ticks, cpu_rows, cpu_rows_ticks;
} w7_stats;

static uint32_t scaled_overlay, kv_overlay;
static uint8_t *guard_mem, *pipe_mem;
static uint16_t *raw, *raw_k, *raw_v, *raw_f;
static e_model model;
static e_state state;
static e_backend backend;
static w7_stats st;
static unsigned heap_peak, heap_total, rdram_peak, rdram_global_peak, heap_samples;

static void x5_progress(const char *name, unsigned rep, unsigned pass) {
    debugf("X5P,case=%s,rep=%u,pass=%u,ticks=%u\n", name, rep, pass, (unsigned)TICKS_READ());
}
static uint32_t clock_read(void) { return TICKS_READ(); }
static void sample_heap(void) {
    heap_stats_t s; sys_get_heap_stats(&s); heap_samples++;
    unsigned accounted = (unsigned)get_memory_size() - (unsigned)s.total + (unsigned)s.used;
    if ((unsigned)s.used > heap_peak) heap_peak = (unsigned)s.used;
    if (accounted > rdram_peak) rdram_peak = accounted;
    if (accounted > rdram_global_peak) rdram_global_peak = accounted;
    heap_total = (unsigned)s.total;
}
static bool guard_ok(const uint8_t *base) {
    const uint8_t *p = UncachedAddr(base);
    for (unsigned i = 0; i < GUARD_BYTES; i++) if (p[i] != 0xa5) return false;
    return true;
}
static bool guards_ok(void) {
    bool ok = true;
    const uint8_t *p = UncachedAddr(guard_mem);
    for (unsigned i = 0; i < GUARD_BYTES; i++)
        if (p[i] != 0xa5 || p[GUARD_BYTES + DOT_BYTES + i] != 0xa5) ok = false;
    ok = ok && guard_ok(pipe_mem) && guard_ok(pipe_mem + K_OFF + K_RAW_BYTES) && guard_ok(pipe_mem + V_OFF + V_RAW_BYTES) &&
         guard_ok(pipe_mem + F_OFF + F_RAW_BYTES);
    return ok;
}
static inline void stage_add(e_state *s, unsigned stage, uint32_t t0) { s->ticks[stage] += (uint32_t)(TICKS_READ() - t0); }
static inline void cache_wb(const void *p, size_t n) {
    uint32_t t = TICKS_READ(); data_cache_hit_writeback((void *)p, n); st.cache_ticks += (uint32_t)(TICKS_READ() - t);
}
static inline void cache_inv(void *p, size_t n) {
    uint32_t t = TICKS_READ(); data_cache_hit_invalidate(p, n); st.cache_ticks += (uint32_t)(TICKS_READ() - t);
}
static inline void queue_gemv(const e_mat *m, const e_quant *q, unsigned rows) {
    rspq_write(scaled_overlay, 1, w7_phys24(m->codes), w7_phys24(q->act), w7_phys24(raw), rows,
               w7_phys24(m->scales), w7_phys24(q->sums), m->cols / 64, 0);
}

/* ---- unchanged control path (b24 / X5 v3 rsp_gemv, rsp_key, rsp_val) plus counter reads ---- */
static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    if (m->rows % 32 || m->cols % 64 || m->rows * 4u > DOT_BYTES) return false;
    bool head = m == &model.emb;
    cache_wb(q->act, m->cols * sizeof(int16_t));
    cache_wb(q->sums, (m->cols / 64) * sizeof(int32_t));
    queue_gemv(m, q, m->rows);
    rspq_flush();
    uint32_t w0 = TICKS_READ(); rspq_wait();
    if (head) st.wait_head += (uint32_t)(TICKS_READ() - w0);
    else st.wait_gemv += (uint32_t)(TICKS_READ() - w0);
    st.rsp_waits++;
    if (head) st.head_cmds++; else st.gemv_cmds++;
    cache_inv(raw, m->rows * 4u);
    unpack_dots(raw, m->rows, out);
    return true;
}
static bool rsp_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    (void)ctx;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 0, w7_phys24(state.kc[l][h / 4]), w7_phys24(qc + h * E_HD),
                   w7_phys24(raw + h * E_CTX * 2), E_CTX);
    rspq_flush();
    uint32_t w0 = TICKS_READ(); rspq_wait(); st.wait_key += (uint32_t)(TICKS_READ() - w0);
    st.rsp_waits++; st.key_cmds += E_NH;
    cache_inv(raw, E_NH * E_CTX * 4u);
    for (unsigned h = 0; h < E_NH; h++) unpack_dots(raw + h * E_CTX * 2, E_CTX, dots + h * E_CTX);
    return true;
}
static bool rsp_val(void *ctx, unsigned l, const int16_t *wc, int32_t *dots) {
    (void)ctx;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 1, w7_phys24(state.vc[l][h / 4]), w7_phys24(wc + h * E_CTX),
                   w7_phys24(raw + h * E_HD * 2), E_CTX);
    rspq_flush();
    uint32_t w0 = TICKS_READ(); rspq_wait(); st.wait_val += (uint32_t)(TICKS_READ() - w0);
    st.rsp_waits++; st.val_cmds += E_NH;
    cache_inv(raw, E_NH * E_HD * 4u);
    for (unsigned h = 0; h < E_NH; h++) unpack_dots(raw + h * E_HD * 2, E_HD, dots + h * E_HD);
    return true;
}
static void rsp_sync(void *ctx, const void *p, size_t n) { (void)ctx; cache_wb(p, n); }

/* ---- P1: per-head pipeline (hooked in place of key dots + softmax + value dots) ----
 * Shared CPU<->RSP buffers, per head h: qcodes (RSP reads; CPU wrote and wrote back before K0; not written again in the
 * pass), kc/vc banks (RSP reads; CPU wrote them in store_kv before attention and wrote them back), raw_k[h] 512 B and
 * raw_v[h] 256 B (RSP writes; CPU invalidates exactly that range, then reads), wcodes[h] 256 B (CPU writes head h, writes
 * it back, then the V(h) command reads it; the CPU never touches another head's wcodes lines while that head's V runs).
 * K and V outputs use separate buffers: V(h-1) and K(h+1) are in flight together. */
static e_state *a_s;
static unsigned a_l;
static rspq_syncpoint_t ksp[E_NH], vsp[E_NH];
static bool a_key_issue(void *ctx, unsigned h) {
    (void)ctx; uint32_t t0 = TICKS_READ();
    rspq_write(kv_overlay, 0, w7_phys24(a_s->kc[a_l][h / 4]), w7_phys24(a_s->qcodes + h * E_HD),
               w7_phys24(raw_k + h * E_CTX * 2), E_CTX);
    ksp[h] = w7_sp_new(); st.key_cmds++;
    stage_add(a_s, S_AKEY, t0); return true;
}
static bool a_key_wait(void *ctx, unsigned h) {
    (void)ctx; uint32_t t0 = TICKS_READ();
    if (!w7_sp_wait(ksp[h], &st.wait_key)) { X5_STEP_FAIL("p1_key_wait_timeout", "layer=%u,head=%u", a_l, h); return false; }
    st.rsp_waits++;
    cache_inv(raw_k + h * E_CTX * 2, E_CTX * 4u);
    unpack_dots(raw_k + h * E_CTX * 2, E_CTX, a_s->kdots + h * E_CTX);
    stage_add(a_s, S_AKEY, t0); return true;
}
static bool a_softmax(void *ctx, unsigned h) {
    (void)ctx; uint32_t t0 = TICKS_READ();
    w7_softmax_head(a_s, a_l, h);
    cache_wb(a_s->wcodes + h * E_CTX, E_CTX * sizeof(int16_t));
    stage_add(a_s, S_ASOFT, t0); return true;
}
static bool a_val_issue(void *ctx, unsigned h) {
    (void)ctx; uint32_t t0 = TICKS_READ();
    rspq_write(kv_overlay, 1, w7_phys24(a_s->vc[a_l][h / 4]), w7_phys24(a_s->wcodes + h * E_CTX),
               w7_phys24(raw_v + h * E_HD * 2), E_CTX);
    vsp[h] = w7_sp_new(); st.val_cmds++;
    stage_add(a_s, S_AVAL, t0); return true;
}
static bool a_val_wait(void *ctx, unsigned h) {
    (void)ctx; uint32_t t0 = TICKS_READ();
    if (!w7_sp_wait(vsp[h], &st.wait_val)) { X5_STEP_FAIL("p1_val_wait_timeout", "layer=%u,head=%u", a_l, h); return false; }
    st.rsp_waits++;
    cache_inv(raw_v + h * E_HD * 2, E_HD * 4u);
    unpack_dots(raw_v + h * E_HD * 2, E_HD, a_s->vdots + h * E_HD);
    stage_add(a_s, S_AVAL, t0); return true;
}
static const w7_attn_ops attn_ops = {NULL, a_key_issue, a_key_wait, a_softmax, a_val_issue, a_val_wait};
static bool attention_hook(void *ctx, void *state_p, unsigned l) {
    (void)ctx; a_s = state_p; a_l = l;
    return w7_attn_pipeline(&attn_ops);
}

/* ---- P2: FFN gate/up in 4 chunks of 256 rows (hooked in place of gate GEMV, up GEMV, epilogues, SwiGLU) ----
 * Shared buffers: act (1 KiB) and sums (32 B) are written back once before chunk 0 and not written again until the down
 * GEMV; the chunk weights are read-only; raw_f[gate|up][chunk] 1 KiB each (RSP writes, CPU invalidates that range, then
 * reads). CPU-only scratch: s->q6, s->gate, s->up, s->ff. */
static e_state *f_s;
static const e_mat *f_wg, *f_wu;
static rspq_syncpoint_t fsp[W7_FFN_CHUNKS];
static bool f_issue(void *ctx, unsigned c, bool up) {
    (void)ctx; uint32_t t0 = TICKS_READ();
    const e_mat *m = up ? f_wu : f_wg;
    rspq_write(scaled_overlay, 1, w7_phys24(m->codes + (size_t)c * W7_FFN_CHUNK_ROWS * m->cols / 2), w7_phys24(f_s->quant.act),
               w7_phys24(raw_f + (up ? E_F * 2 : 0) + c * (W7_FFN_CHUNK_ROWS * 2)), W7_FFN_CHUNK_ROWS,
               w7_phys24(m->scales + (size_t)c * W7_FFN_CHUNK_ROWS * m->cols / 256), w7_phys24(f_s->quant.sums),
               m->cols / 64, 0);
    st.gemv_cmds++;
    if (up) fsp[c] = w7_sp_new();
    stage_add(f_s, S_GEMV, t0); return true;
}
static bool f_wait(void *ctx, unsigned c) {
    (void)ctx; uint32_t t0 = TICKS_READ();
    if (!w7_sp_wait(fsp[c], &st.wait_ffn)) { X5_STEP_FAIL("p2_chunk_wait_timeout", "chunk=%u", c); return false; }
    st.rsp_waits++;
    uint16_t *g = raw_f + c * (W7_FFN_CHUNK_ROWS * 2), *u = raw_f + E_F * 2 + c * (W7_FFN_CHUNK_ROWS * 2);
    cache_inv(g, W7_FFN_CHUNK_ROWS * 4u); cache_inv(u, W7_FFN_CHUNK_ROWS * 4u);
    unpack_dots(g, W7_FFN_CHUNK_ROWS, f_s->q6 + c * W7_FFN_CHUNK_ROWS);
    unpack_dots(u, W7_FFN_CHUNK_ROWS, f_s->q6 + E_F + c * W7_FFN_CHUNK_ROWS);
    stage_add(f_s, S_GEMV, t0); return true;
}
static bool f_finish(void *ctx, unsigned c) {
    (void)ctx; unsigned o = c * W7_FFN_CHUNK_ROWS;
    uint32_t t0 = TICKS_READ();
    float f = f_s->quant.scale / 64.0f;
    w7_epilogue(f_s->q6 + o, f, f_s->gate + o, W7_FFN_CHUNK_ROWS);
    w7_epilogue(f_s->q6 + E_F + o, f, f_s->up + o, W7_FFN_CHUNK_ROWS);
    stage_add(f_s, S_EPI, t0);
    t0 = TICKS_READ();
    t64_swiglu(f_s->gate + o, f_s->up + o, W7_FFN_CHUNK_ROWS, f_s->ff + o);
    stage_add(f_s, S_ACT, t0); return true;
}
static const w7_ffn_ops ffn_ops = {NULL, f_issue, f_wait, f_finish};
static bool ffn_hook(void *ctx, const void *model_p, void *state_p, unsigned layer) {
    (void)ctx; const e_model *m = model_p; f_s = state_p;
    f_wg = &m->w[layer][M_WG]; f_wu = &m->w[layer][M_WU];
    uint32_t t0 = TICKS_READ();
    cache_wb(f_s->quant.act, f_wg->cols * sizeof(int16_t));
    cache_wb(f_s->quant.sums, (f_wg->cols / 64) * sizeof(int32_t));
    stage_add(f_s, S_GEMV, t0);
    return w7_ffn_pipeline(&ffn_ops);
}

/* ---- P3: CPU computes the last rows of every body GEMV while the RSP computes the rest ----
 * Shared buffers: act/sums (CPU wrote and wrote back; both sides only read), raw[0, rsp_rows) (RSP writes; the CPU
 * invalidates that range after the wait and then reads). The CPU's own rows read the weights through the cache and write
 * only out[rsp_rows..rows) in CPU scratch; weights are never written. */
static rspq_syncpoint_t p3_sp;
static unsigned p3_rows_cpu, p3_pass, p3_op;
static uint32_t p3_t0;
static unsigned p3_expected_ops(unsigned pass, unsigned out[7]) {
    unsigned loop = pass / 3, n = 0;
    out[n++] = M_WQ;
    if (loop == 0) { out[n++] = M_WK; out[n++] = M_WV; }
    out[n++] = M_WO; out[n++] = M_WG; out[n++] = M_WU; out[n++] = M_WD;
    return n;
}
static bool p3_locate(const e_mat *m, unsigned *layer, unsigned *kind) {
    for (unsigned l = 0; l < model.n_layers; ++l)
        for (unsigned k = 0; k < E_NMAT; ++k)
            if (m == &model.w[l][k]) { *layer = l; *kind = k; return true; }
    return false;
}
static unsigned p3_rows_for(cpu_plan plan, unsigned loop, unsigned kind) {
    if (plan == CPU_ROWS32) return 32;
    if (plan != CPU_SCORE) return 0;
    if (kind == M_WG || kind == M_WU) return 32;
    if ((kind == M_WQ || kind == M_WO || kind == M_WD) && (loop == 0 || loop == 2)) return 32;
    return 0;
}
static bool p3_issue(void *ctx, const e_mat *m, const e_quant *q, unsigned rsp_rows) {
    (void)ctx;
    if (rsp_rows * 4u > DOT_BYTES) return false;
    cache_wb(q->act, m->cols * sizeof(int16_t));
    cache_wb(q->sums, (m->cols / 64) * sizeof(int32_t));
    queue_gemv(m, q, rsp_rows);
    p3_sp = w7_sp_new(); st.gemv_cmds++;
    p3_rows_cpu = m->rows - rsp_rows;
    return true;
}
static void p3_cpu(void *ctx, bool begin) {
    (void)ctx;
    if (begin) p3_t0 = TICKS_READ();
    else { st.cpu_rows_ticks += (uint32_t)(TICKS_READ() - p3_t0); st.cpu_rows += p3_rows_cpu; }
}
static bool p3_finish(void *ctx, unsigned rsp_rows, int32_t *out) {
    (void)ctx;
    if (!w7_sp_wait(p3_sp, &st.wait_gemv)) { X5_STEP_FAIL("p3_wait_timeout", "rsp_rows=%u", rsp_rows); return false; }
    st.rsp_waits++;
    cache_inv(raw, rsp_rows * 4u);
    unpack_dots(raw, rsp_rows, out);
    return true;
}
static const w7_split_ops split_ops = {NULL, NULL, p3_issue, p3_cpu, p3_finish};
static bool rsp_gemv_p3(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    if (m == &model.emb) return rsp_gemv(ctx, m, q, out);   /* tied head stays RSP-only */
    unsigned layer, kind;
    if (!p3_locate(m, &layer, &kind) || layer != p3_pass % 3) return false;
    unsigned plan = (unsigned)(uintptr_t)ctx, expected[7], n = p3_expected_ops(p3_pass, expected);
    if (p3_op >= n || expected[p3_op] != kind) return false;
    unsigned loop = p3_pass / 3, cpu = p3_rows_for((cpu_plan)plan, loop, kind);
    p3_rows_cpu = cpu;
    bool ok = cpu ? w7_split_gemv_rows(&split_ops, m, q, out, cpu) : w7_full_split_gemv(&split_ops, m, q, out);
    if (!ok) return false;
    if (++p3_op == n) { p3_op = 0; p3_pass++; }
    return true;
}

static void log_stages(const char *case_name, unsigned rep, unsigned tokens, const uint64_t *ticks, uint64_t total) {
    char line[512]; int n = snprintf(line, sizeof line, "case=%s,rep=%u,scope=decode,tokens=%u", case_name, rep, tokens);
    for (unsigned i = 0; i < S_NSTAGE; ++i)
        n += snprintf(line + n, sizeof line - n, ",%s=%llu", e_stage_names[i], (unsigned long long)ticks[i]);
    w7_log("T64BENCH,E2E_STAGES,%s\n", line);
    uint64_t sum = 0; for (unsigned i = 0; i < S_NSTAGE; ++i) sum += ticks[i];
    w7_log("T64BENCH,SOL5_ACCOUNT,case=%s,rep=%u,tokens=%u,total_ticks=%llu,stage_ticks=%llu,unattributed_ticks=%llu\n",
        case_name, rep, tokens, (unsigned long long)total, (unsigned long long)sum, (unsigned long long)(total - sum));
}
static void log_w7(const char *name, unsigned rep, const char *scope, unsigned tokens, const w7_stats *a, const w7_stats *b) {
#define D(f) ((unsigned long long)(a->f - b->f))
    w7_log("T64BENCH,W7_CASE,case=%s,rep=%u,scope=%s,tokens=%u,gemv_cmds=%llu,head_cmds=%llu,key_cmds=%llu,val_cmds=%llu,"
           "rsp_waits=%llu,wait_gemv_ticks=%llu,wait_head_ticks=%llu,wait_key_ticks=%llu,wait_val_ticks=%llu,wait_ffn_ticks=%llu,"
           "cache_ticks=%llu,cpu_rows=%llu,cpu_rows_ticks=%llu,rdram_highwater_bytes=%u,window_prints=%u,ticks_per_sec=%u\n",
           name, rep, scope, tokens, D(gemv_cmds), D(head_cmds), D(key_cmds), D(val_cmds), D(rsp_waits), D(wait_gemv),
           D(wait_head), D(wait_key), D(wait_val), D(wait_ffn), D(cache_ticks), D(cpu_rows), D(cpu_rows_ticks), rdram_peak,
           w7_window_prints, (unsigned)TICKS_PER_SECOND);
#undef D
}

static bool run_case(const case_cfg *cfg, unsigned rep, const uint8_t *prompt_ids, unsigned prompt_len,
                     unsigned expected_id, uint32_t expected_crc) {
    const char *name = cfg->name;
    void *blob = NULL; size_t blob_n = 0;
    heap_peak = rdram_peak = heap_samples = 0;
    memset(&st, 0, sizeof(st)); w7_window_prints = 0;
    if (!load_asset(cfg->blob, &blob, &blob_n) || !e_model_load(&model, blob, blob_n)) {
        X5_STEP_FAIL("load_weights", "case=%s,rep=%u,blob=%s,blob_n=%u", name, rep, cfg->blob, (unsigned)blob_n);
        goto fail;
    }
    sample_heap();
    if (model.n_groups != 1u || model.loops_per_group[0] != 4u || model.is_streamed) {
        X5_STEP_FAIL("model_shape", "case=%s,rep=%u,n_groups=%u,loops0=%u", name, rep, (unsigned)model.n_groups,
                     (unsigned)model.loops_per_group[0]);
        goto fail;
    }
    memset(&backend, 0, sizeof(backend));
    backend.ctx = (void *)(uintptr_t)cfg->cpu; backend.key_dots = rsp_key; backend.value_dots = rsp_val; backend.sync_out = rsp_sync;
    backend.gemv = cfg->cpu != CPU_NONE ? rsp_gemv_p3 : rsp_gemv;
    backend.attention_core = cfg->head_pipe ? attention_hook : NULL;
    backend.ffn_gate_up = cfg->ffn_chunk ? ffn_hook : NULL;
    e_state_reset(&state); state.clock = clock_read;
    cache_wb(state.kc, sizeof(state.kc)); cache_wb(state.vc, sizeof(state.vc));
    for (unsigned i = 0; i + 1 < prompt_len; ++i) {
        p3_pass = p3_op = 0;
        int rc = e_step(&model, &state, &backend, ((unsigned)prompt_ids[2*i] << 8) | prompt_ids[2*i+1], false);
        if (rc < 0) { X5_STEP_FAIL("prefill_e_step", "case=%s,rep=%u,i=%u,rc=%d", name, rep, i, rc); goto fail; }
        if ((i + 1) % 16 == 0) x5_progress(name, rep, i + 1);
        sample_heap(); sc64aux_poll();
        if (sc64aux_halted()) { X5_STEP_FAIL("prefill_aux_halted", "case=%s,rep=%u,i=%u", name, rep, i); goto fail; }
    }
    unsigned token = ((unsigned)prompt_ids[2*(prompt_len-1)] << 8) | prompt_ids[2*(prompt_len-1)+1];
    memset(state.ticks, 0, sizeof(state.ticks));
    w7_stats base = st;
    /* ---- timed window: counter reads only, no output ---- */
    w7_in_window = 1;
    uint32_t t0 = TICKS_READ();
    uint32_t compute_start = TICKS_READ();
    p3_pass = p3_op = 0;
    int id = e_step(&model, &state, &backend, token, true);
    uint32_t compute_end = TICKS_READ();
    uint32_t t1 = TICKS_READ();
    w7_in_window = 0;
    /* ---- window closed ---- */
    uint32_t crc = e_crc32_be_floats(state.logits, E_VOCAB), dt = t1 - t0;
    if (id < 0 || (unsigned)id != expected_id || crc != expected_crc) {
        X5_STEP_FAIL("decode_mismatch", "case=%s,rep=%u,id=%d,expected_id=%u,crc=%08x,expected_crc=%08x", name, rep, id,
                     expected_id, (unsigned)crc, (unsigned)expected_crc);
        goto fail;
    }
    uint32_t compute_ticks = compute_end - compute_start;
    w7_log("T64BENCH,E2E_TOK,case=%s,rep=%u,i=0,id=%d,crc=%08x,start=%u,end=%u,ticks=%u,compute_ticks=%u,ctx=%u\n",
           name, rep, id, crc, t0, t1, dt, compute_ticks, state.pos);
    log_stages(name, rep, 1, state.ticks, compute_ticks);
    x5_progress(name, rep, 128);
    sample_heap(); sc64aux_poll();
    if (sc64aux_halted()) { X5_STEP_FAIL("decode_aux_halted", "case=%s,rep=%u", name, rep); goto fail; }
    w7_stats zero; memset(&zero, 0, sizeof zero);
    log_w7(name, rep, "all", 128, &st, &zero);
    log_w7(name, rep, "decode", 1, &st, &base);
    if (!guards_ok()) { X5_STEP_FAIL("case_guards", "case=%s,rep=%u", name, rep); goto fail; }
    free(blob);
    return true;
fail:
    w7_in_window = 0;
    if (blob) free(blob);
    w7_log("ERROR,X5_CASE,case=%s,rep=%u\n", name, rep);
    return false;
}

int main(void) {
    t64_crash_recovery_install();
    debug_init_usblog(); sc64aux_init(NULL); t64_hwtelemetry_init(); sol5_video_init();
    w7_log("META,schema=w7_overlap_v1_a\n");
    w7_log("T64BENCH,W7_BUILD,id=%s\n", T64_ROM_BUILD_ID);
    w7_log("T64BENCH,SOL5_CONTRACT,norm=fused_rmsnorm_quant,quant=standalone_only,profile=complete_fused_call,context=128,embed=token_plus_step,act=swiglu_plus_both_residuals\n");
    w7_log("T64BENCH,X5_SOL5_PROFILE,library=video_cached_wait_build1,gemv_overlay=scaled_gemv_cached_wait,batch_linears=0,swiglu_execution=prepared_cpu,profile_core=1\n");
    w7_log("T64BENCH,W7_CONTRACT,rom=a,context=128,prompt_tokens=128,generated_tokens=1,layers=3,loops=4,ffn=1024\n");
    if (get_memory_size() != 8388608 || dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS) goto failed;
    if (!t64_pwd0_arm()) goto failed;
    PI_REG_DOM1_LAT = 40; PI_REG_DOM1_PWD = 0; PI_REG_DOM1_PGS = 15; PI_REG_DOM1_RLS = 0;
    if (PI_REG_DOM1_LAT != 40 || PI_REG_DOM1_PWD != 0 || PI_REG_DOM1_PGS != 15 || PI_REG_DOM1_RLS != 0) goto failed;
    w7_log("T64BENCH,X5_PI,lat=%u,pwd=%u,pgs=%u,rls=%u\n", PI_REG_DOM1_LAT, PI_REG_DOM1_PWD, PI_REG_DOM1_PGS, PI_REG_DOM1_RLS);
    void *prompts = NULL; size_t prompts_n = 0;
    if (!load_asset("prompts.bin", &prompts, &prompts_n) || prompts_n < 24 || memcmp(prompts, "T64PRM01", 8) ||
        rd32be((uint8_t *)prompts + 8) != 1 || rd32be((uint8_t *)prompts + 12) != 1) goto failed;
    uint8_t *pb = prompts; unsigned prompt_len = rd32be(pb + 16);
    if (prompt_len != 128 || prompts_n < 20 + 2 * prompt_len) goto failed;
    const uint8_t *ids = pb + 20;
    rspq_init(); scaled_overlay = rspq_overlay_register(&rsp_scaled_i4); kv_overlay = rspq_overlay_register(&rsp_attention_kv);
    guard_mem = memalign(64, DOT_BYTES + 2 * GUARD_BYTES);
    pipe_mem = memalign(64, PIPE_BLOCK_BYTES);
    if (!guard_mem || !pipe_mem) goto failed;
    raw = (uint16_t *)(guard_mem + GUARD_BYTES);
    raw_k = (uint16_t *)(pipe_mem + K_OFF); raw_v = (uint16_t *)(pipe_mem + V_OFF); raw_f = (uint16_t *)(pipe_mem + F_OFF);
    memset(guard_mem, 0xa5, DOT_BYTES + 2 * GUARD_BYTES);
    memset(pipe_mem, 0xa5, PIPE_BLOCK_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem, DOT_BYTES + 2 * GUARD_BYTES);
    data_cache_hit_writeback_invalidate(pipe_mem, PIPE_BLOCK_BYTES);
    wait_ms(5000); sample_heap();
    for (unsigned rep = 0; rep < T64_W7_REPS; ++rep) for (unsigned c = 0; c < N_CASES; ++c) {
        const case_cfg *cfg = &CASES[c];
        sol5_video_progress(c + 1, rep + 1, T64_W7_REPS);
        w7_log("T64BENCH,W7_CASE_START,case=%s,rep=%u,head_pipe=%u,ffn_chunk=%u,cpu_plan=%u,blob=%s\n", cfg->name, rep,
               cfg->head_pipe, cfg->ffn_chunk, cfg->cpu, cfg->blob);
        debugf("X5P,case=%s,rep=%u,phase=start,ticks=%u\n", cfg->name, rep, (unsigned)TICKS_READ());
        unsigned expected_id = 0; uint32_t expected_crc = 0;
        if (!w7_expected(cfg->name, rep, &expected_id, &expected_crc)) goto failed;
        if (!run_case(cfg, rep, ids, prompt_len, expected_id, expected_crc)) goto failed;
        debugf("X5P,case=%s,rep=%u,phase=end,ticks=%u\n", cfg->name, rep, (unsigned)TICKS_READ());
        sc64aux_poll(); if (sc64aux_halted()) goto failed;
    }
    sample_heap();
    sol5_video_log(); sol5_video_finish(true);
    w7_log("T64BENCH,X5_FINAL,rdram_highwater_bytes=%u,heap_peak_used_bytes=%u,heap_total_bytes=%u,samples=%u,guards=%u\n",
           rdram_global_peak, heap_peak, heap_total, heap_samples, guards_ok());
    w7_log("STATUS,w7_overlap_a,passed\nT64BENCH,W7A_DONE,1\n");
    t64_hwtelemetry_flush(true); for (;;) { sc64aux_poll(); wait_ms(10); }
failed:
    sol5_video_finish(false);
    w7_log("ERROR,w7_overlap_a,failure\nSTATUS,w7_overlap_a,failed\n");
    t64_hwtelemetry_flush(false); for (;;) { sc64aux_poll(); wait_ms(10); }
    return 1;
}
