/* SOL5 measurement harness, based on committed SOL4 opt6; shared decoder edits are untouched. */
#include <libdragon.h>
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "e2e_core.h"
#include "../hardware_telemetry.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "sol5_video.h"
#ifdef SOL6_GEMV
#include "sol6_adapter.h"
#endif

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);
static uint32_t scaled_overlay, kv_overlay;
enum { DOT_BYTES = 65536, GUARD_BYTES = 64 };
static uint8_t *guard_mem;
static uint16_t *raw;
static e_state *g_state;
static unsigned heap_peak, heap_total, rdram_peak, heap_samples;
#ifdef SOL6_GEMV
enum { SOL6_MAT_COUNT = E_LAYERS * E_NMAT + 1 };
static const e_mat *sol6_mats[SOL6_MAT_COUNT];
static const uint8_t *sol6_scales[SOL6_MAT_COUNT];
static uint8_t *sol6_scale_arena;

static bool sol6_prepare_model_scales(const e_model *model) {
    size_t total = 0;
    unsigned n = 0;
    for (unsigned l = 0; l < E_LAYERS; ++l)
        for (unsigned i = 0; i < E_NMAT; ++i) {
            const e_mat *m = &model->w[l][i];
            if (m->rows % 32 || m->cols % 64) return false;
            sol6_mats[n++] = m;
            total += sol6_scale_bytes(m->rows, m->cols);
        }
    if (model->emb.rows) {
        if (model->emb.rows % 32 || model->emb.cols % 64) return false;
        sol6_mats[n++] = &model->emb;
        total += sol6_scale_bytes(model->emb.rows, model->emb.cols);
    }
    if (n != SOL6_MAT_COUNT) return false;
    sol6_scale_arena = memalign(8, total);
    if (!sol6_scale_arena) return false;
    size_t off = 0;
    for (unsigned i = 0; i < n; ++i) {
        const e_mat *m = sol6_mats[i];
        size_t bytes = sol6_scale_bytes(m->rows, m->cols);
        sol6_scales[i] = sol6_scale_arena + off;
        sol6_repack_scales(sol6_scale_arena + off, m->scales, m->rows, m->cols);
        off += bytes;
    }
    data_cache_hit_writeback(sol6_scale_arena, total);
    return true;
}

static const uint8_t *sol6_scale_for(const e_mat *m) {
    for (unsigned i = 0; i < SOL6_MAT_COUNT; ++i)
        if (sol6_mats[i] == m) return sol6_scales[i];
    return NULL;
}
#endif

static uint32_t clock_read(void) { return TICKS_READ(); }
static void sample_heap(void) {
    heap_stats_t s; sys_get_heap_stats(&s); heap_samples++;
    unsigned accounted = (unsigned)get_memory_size() - (unsigned)s.total + (unsigned)s.used;
    if ((unsigned)s.used > heap_peak) heap_peak = (unsigned)s.used;
    if (accounted > rdram_peak) rdram_peak = accounted;
    heap_total = (unsigned)s.total;
}
static inline void unpack_dots(const uint16_t *r, unsigned rows, int32_t *out) {
    for (unsigned i = 0; i < rows; i += 8) {
        const uint16_t *d = r + (i / 8) * 16;
        out[i + 0] = (int32_t)(((uint32_t)d[8] << 16) | d[0]);
        out[i + 1] = (int32_t)(((uint32_t)d[9] << 16) | d[1]);
        out[i + 2] = (int32_t)(((uint32_t)d[10] << 16) | d[2]);
        out[i + 3] = (int32_t)(((uint32_t)d[11] << 16) | d[3]);
        out[i + 4] = (int32_t)(((uint32_t)d[12] << 16) | d[4]);
        out[i + 5] = (int32_t)(((uint32_t)d[13] << 16) | d[5]);
        out[i + 6] = (int32_t)(((uint32_t)d[14] << 16) | d[6]);
        out[i + 7] = (int32_t)(((uint32_t)d[15] << 16) | d[7]);
    }
}
static bool guards_ok(void) {
    const uint8_t *p = UncachedAddr(guard_mem);
    for (unsigned i = 0; i < GUARD_BYTES; i++)
        if (p[i] != 0xa5 || p[GUARD_BYTES + DOT_BYTES + i] != 0xa5) return false;
    return true;
}
static uint32_t phys24(const void *p) { return PhysicalAddr(p) & 0xffffffu; }

static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    if (m->rows % 32 || m->cols % 64 || m->rows * 4u > DOT_BYTES) return false;
    data_cache_hit_writeback((void *)q->act, m->cols * sizeof(int16_t));
    data_cache_hit_writeback((void *)q->sums, (m->cols / 64) * sizeof(int32_t));
    const uint8_t *scales = m->scales;
#ifdef SOL6_GEMV
    scales = sol6_scale_for(m);
    if (!scales) return false;
#endif
    rspq_write(scaled_overlay, 1,
               phys24(m->codes),
               phys24(q->act),
               phys24(raw),
               m->rows,
               phys24(scales),
               phys24(q->sums),
               (uint32_t)(m->cols / 64),
               0);
    rspq_flush(); rspq_wait();
    data_cache_hit_invalidate(raw, m->rows * 4u);
    unpack_dots(raw, m->rows, out);
    return true;
}
static bool rsp_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    (void)ctx; const e_state *s = g_state;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 0, phys24(s->kc[l][h / 4]), phys24(qc + h * E_HD), phys24(raw + h * E_CTX * 2), E_CTX);
    rspq_flush(); rspq_wait();
    data_cache_hit_invalidate(raw, E_NH * E_CTX * 4u);
    for (unsigned h = 0; h < E_NH; h++)
        unpack_dots(raw + h * E_CTX * 2, E_CTX, dots + h * E_CTX);
    return true;
}
static bool rsp_val(void *ctx, unsigned l, const int16_t *wc, int32_t *dots) {
    (void)ctx; const e_state *s = g_state;
    for (unsigned h = 0; h < E_NH; h++)
        rspq_write(kv_overlay, 1, phys24(s->vc[l][h / 4]), phys24(wc + h * E_CTX), phys24(raw + h * E_HD * 2), E_CTX);
    rspq_flush(); rspq_wait();
    data_cache_hit_invalidate(raw, E_NH * E_HD * 4u);
    for (unsigned h = 0; h < E_NH; h++)
        unpack_dots(raw + h * E_HD * 2, E_HD, dots + h * E_HD);
    return true;
}
static void rsp_sync(void *ctx, const void *p, size_t n) { (void)ctx; data_cache_hit_writeback((void *)p, n); }
static const e_backend rsp_backend = {NULL, rsp_gemv, rsp_key, rsp_val, rsp_sync};

static uint32_t lcg(uint32_t *s) { *s = *s * 1664525u + 1013904223u; return *s >> 8; }

static void idle_forever(bool complete) {
    (void)complete;
    for (;;) { sc64aux_poll(); wait_ms(10); }
}

static uint32_t rd32be(const uint8_t *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }

/* Chunked PI DMA that never crosses a 64 KiB ROM boundary. */
static bool load_asset(const char *name, void **out, size_t *bytes) {
    uint32_t base = dfs_rom_addr(name); int size = dfs_rom_size(name);
    if (!base || size <= 0) return false;
    uint8_t *buf = memalign(64, ((size_t)size + 63) & ~(size_t)63);
    if (!buf) return false;
    size_t done = 0;
    while (done < (size_t)size) {
        uint32_t addr = base + (uint32_t)done;
        size_t chunk = 65536 - (addr & 0xffffu);
        if (chunk > (size_t)size - done) chunk = (size_t)size - done;
        dma_read(buf + done, addr, chunk);
        done += chunk;
    }
    data_cache_hit_invalidate(buf, ((size_t)size + 63) & ~(size_t)63);
    *out = buf; *bytes = (size_t)size;
    return true;
}

static void log_stages(unsigned p, const char *scope, unsigned tokens, const uint64_t *t, uint64_t total) {
    char line[320]; int n = snprintf(line, sizeof line, "p=%u,scope=%s,tokens=%u", p, scope, tokens);
    for (unsigned i = 0; i < S_NSTAGE; i++) n += snprintf(line + n, sizeof line - n, ",%s=%llu", e_stage_names[i], (unsigned long long)t[i]);
    n += snprintf(line + n, sizeof line - n, ",engram=0");
    t64_hwtelemetry_logf("T64BENCH,E2E_STAGES,%s\n", line);
    uint64_t sum = 0; for (unsigned i = 0; i < S_NSTAGE; i++) sum += t[i];
    t64_hwtelemetry_logf("T64BENCH,SOL5_ACCOUNT,p=%u,scope=%s,tokens=%u,total_ticks=%llu,stage_ticks=%llu,unattributed_ticks=%llu\n", p,scope,tokens,(unsigned long long)total,(unsigned long long)sum,(unsigned long long)(total-sum));
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("sol5_pipeline_v1", "");
    debug_init_usblog();
    sc64aux_init(NULL); /* AUX HALT/REBOOT/PING are honored by IRQ and by explicit polls below. */
    t64_hwtelemetry_init();
    sol5_video_init();
    t64_hwtelemetry_logf("META,schema=e2e_decoder_v1\n");
    t64_hwtelemetry_logf("T64BENCH,SOL5_CONTRACT,norm=fused_rmsnorm_quant,quant=standalone_only,profile=complete_fused_call,context=128,embed=token_plus_step,act=swiglu_plus_both_residuals\n");
    t64_hwtelemetry_logf("T64BENCH,START,rdram_bytes=%u,expansion_pak=%u,ticks_per_sec=%u\n",
        (unsigned)get_memory_size(), get_memory_size() == 8388608, (unsigned)TICKS_PER_SECOND);
    t64_hwtelemetry_logf("T64BENCH,E2E_AUX,ready=%d\n", sc64aux_ready());
    bool ok = get_memory_size() == 8388608;
    if (!ok) goto failed;
    if (dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS) { t64_hwtelemetry_logf("ERROR,e2e,dfs_init\n"); goto failed; }
    void *blob = NULL, *pr = NULL; size_t blob_n = 0, pr_n = 0;
    uint32_t t_load = TICKS_READ();
    if (!load_asset("weights.bin", &blob, &blob_n) || !load_asset("prompts.bin", &pr, &pr_n)) { t64_hwtelemetry_logf("ERROR,e2e,asset_load\n"); goto failed; }
    t_load = TICKS_READ() - t_load;
    uint32_t wcrc = e_crc32(0, blob, blob_n), pcrc = e_crc32(0, pr, pr_n);
    const uint8_t *pb = pr;
    if (pr_n < 16 || memcmp(pb, "T64PRM01", 8) != 0) { t64_hwtelemetry_logf("ERROR,e2e,prompt_magic\n"); goto failed; }
    unsigned n_prompts = rd32be(pb + 8), gen = rd32be(pb + 12);
    e_model *model = memalign(64, sizeof(*model));
    g_state = memalign(64, sizeof(*g_state));
    guard_mem = memalign(64, DOT_BYTES + 2 * GUARD_BYTES);
    if (!model || !g_state || !guard_mem || !e_model_load(model, blob, blob_n)) { t64_hwtelemetry_logf("ERROR,e2e,model_load\n"); goto failed; }
#ifdef SOL6_GEMV
    if (!sol6_prepare_model_scales(model)) { t64_hwtelemetry_logf("ERROR,e2e,sol6_scale_repack\n"); goto failed; }
#endif
    e_state *st = g_state;
    memset(st, 0, sizeof(*st)); /* e_state_reset preserves clock; initialize it first. */
    memset(guard_mem, 0xa5, DOT_BYTES + 2 * GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem, DOT_BYTES + 2 * GUARD_BYTES);
    raw = (uint16_t *)(guard_mem + GUARD_BYTES);
    rspq_init();
    scaled_overlay = rspq_overlay_register(&rsp_scaled_i4);
    kv_overlay = rspq_overlay_register(&rsp_attention_kv);
    t64_hwtelemetry_logf("T64BENCH,E2E_SETUP,d=512,q_heads=8,kv_heads=2,head_dim=64,ffn=%u,ctx=128,physical_layers=3,loops=%u,steps=%u,vocab=8192,kv_share_loops=1,kv_bits=8,scale_q=15,linear_output_q=6,act_qmax=8191,query_qmax=8191,prob_qmax=32767,backend=rsp_kv_cpu_softmax,weights_bytes=%u,weights_crc32=%08x,prompts_crc32=%08x,n_prompts=%u,gen_tokens=%u,load_ticks=%u\n",
        (unsigned)E_F, (unsigned)E_LOOPS, (unsigned)E_STEPS, (unsigned)blob_n, (unsigned)wcrc, (unsigned)pcrc, n_prompts, gen, (unsigned)t_load);

    /* Untimed canaries: RSP vs exact CPU integer reference on real weights / synthetic K,V. */
    wait_ms(5000);
    {
        e_state_reset(st);
        uint32_t seed = 0x1234567u;
        static int32_t ref_q6[E_VOCAB];
        unsigned bad_g = 0, bad_k = 0, bad_v = 0;
        const e_mat *mats[3] = {&model->w[0][M_WQ], &model->w[1][M_WD], &model->emb};
        for (unsigned i = 0; i < 3; i++) {
            e_quant *q = &st->quant; memset(q, 0, sizeof(*q)); q->scale = 1.0f;
            for (unsigned c = 0; c < mats[i]->cols; c++) { int a = (int)(lcg(&seed) % 16383u) - 8191; q->act[c] = (int16_t)a; q->sums[c / 64] += a; }
            if (!e_cpu_backend.gemv(NULL, mats[i], q, ref_q6) || !rsp_gemv(NULL, mats[i], q, st->q6)) goto failed;
            for (unsigned r = 0; r < mats[i]->rows; r++) if (ref_q6[r] != st->q6[r]) { if (!bad_g) bad_g = r + 1; t64_hwtelemetry_logf("ERROR,gemv_canary,mat=%u,row=%u,rsp=%d,cpu=%d\n", i, r, st->q6[r], ref_q6[r]); break; }
        }
        for (unsigned l = 0; l < E_LAYERS; l++) for (unsigned h = 0; h < 2; h++) for (unsigned i = 0; i < E_CTX * E_HD; i++) {
            st->kc[l][h][i] = (int8_t)((int)(lcg(&seed) % 255u) - 127); st->vc[l][h][i] = (int8_t)((int)(lcg(&seed) % 255u) - 127);
        }
        data_cache_hit_writeback(st->kc, sizeof(st->kc)); data_cache_hit_writeback(st->vc, sizeof(st->vc));
        for (unsigned i = 0; i < E_NH * E_HD; i++) st->qcodes[i] = (int16_t)((int)(lcg(&seed) % 16383u) - 8191);
        for (unsigned i = 0; i < E_NH * E_CTX; i++) st->wcodes[i] = (int16_t)(lcg(&seed) % 32768u);
        data_cache_hit_writeback(st->qcodes, sizeof(st->qcodes)); data_cache_hit_writeback(st->wcodes, sizeof(st->wcodes));
        static int32_t kref[E_NH * E_CTX], vref[E_NH * E_HD];
        for (unsigned l = 0; l < E_LAYERS; l++) {
            if (!e_cpu_backend.key_dots(st, l, st->qcodes, kref) || !rsp_key(NULL, l, st->qcodes, st->kdots)) goto failed;
            for (unsigned i = 0; i < E_NH * E_CTX; i++) if (kref[i] != st->kdots[i]) { if (!bad_k) bad_k = i + 1; t64_hwtelemetry_logf("ERROR,key_canary,layer=%u,index=%u,rsp=%d,cpu=%d\n", l, i, st->kdots[i], kref[i]); break; }
            if (!e_cpu_backend.value_dots(st, l, st->wcodes, vref) || !rsp_val(NULL, l, st->wcodes, st->vdots)) goto failed;
            for (unsigned i = 0; i < E_NH * E_HD; i++) if (vref[i] != st->vdots[i]) { if (!bad_v) bad_v = i + 1; t64_hwtelemetry_logf("ERROR,value_canary,layer=%u,index=%u,rsp=%d,cpu=%d\n", l, i, st->vdots[i], vref[i]); break; }
        }
        bool guarded = guards_ok();
        t64_hwtelemetry_logf("T64BENCH,E2E_CANARY,gemv_bad=%u,key_bad=%u,value_bad=%u,guards=%u\n", bad_g, bad_k, bad_v, guarded);
        if (bad_g || bad_k || bad_v || !guarded) goto failed;
    }

    st->clock = clock_read;
    sample_heap();
    uint32_t run_start = TICKS_READ(); uint64_t run_total = 0;
    const uint8_t *cur = pb + 16;
    for (unsigned p = 0; p < n_prompts; p++) {
        sol5_video_progress(p+1,0,127);
        unsigned len = rd32be(cur); const uint8_t *idp = cur + 4; cur += 4 + ((len * 2 + 3) & ~3u);
        if (!len || len + gen - 1 > E_CTX) { t64_hwtelemetry_logf("ERROR,e2e,prompt_length\n"); goto failed; }
        e_state_reset(st); st->clock = clock_read;
        data_cache_hit_writeback(st->kc, sizeof(st->kc)); data_cache_hit_writeback(st->vc, sizeof(st->vc));
        uint32_t p_start = TICKS_READ(); uint64_t snap[S_NSTAGE], pre_total = 0, dec_total = 0;
        for (unsigned i = 0; i + 1 < len; i++) {
            unsigned tok = ((unsigned)idp[2 * i] << 8) | idp[2 * i + 1];
            uint32_t s0 = TICKS_READ();
            if (e_step(model, st, &rsp_backend, tok, false) < 0) { t64_hwtelemetry_logf("ERROR,e2e,prefill_step,p=%u,i=%u\n", p, i); goto failed; }
            pre_total += (uint32_t)(TICKS_READ() - s0);
            sample_heap();
            sol5_video_progress(p+1,i+1,127);
            sc64aux_poll();
            if (sc64aux_halted()) { t64_hwtelemetry_logf("ERROR,e2e,halted_by_host\n"); goto failed; }
            if ((i & 15u) == 15u) debugf("SOL5,p=%u,prefill=%u/%u\n",p,i+1,len-1);
        }
        memcpy(snap, st->ticks, sizeof snap);
        log_stages(p, "prefill", len - 1, snap, pre_total);
        memset(st->ticks, 0, sizeof st->ticks);
        unsigned tok = ((unsigned)idp[2 * (len - 1)] << 8) | idp[2 * (len - 1) + 1];
        run_total += pre_total;
        for (unsigned j = 0; j < gen; j++) {
            uint32_t t0 = TICKS_READ();
            int id = e_step(model, st, &rsp_backend, tok, true);
            uint32_t t1 = TICKS_READ();
            if (id < 0) { t64_hwtelemetry_logf("ERROR,e2e,decode_step,p=%u,i=%u\n", p, j); goto failed; }
            t64_hwtelemetry_logf("T64BENCH,E2E_TOK,p=%u,i=%u,id=%d,crc=%08x,start=%u,end=%u,ticks=%u,ctx=%u\n", p, j, id,
                (unsigned)e_crc32_be_floats(st->logits, E_VOCAB), (unsigned)t0, (unsigned)t1, (unsigned)(t1 - t0), st->pos);
            dec_total += (uint32_t)(t1 - t0);
            run_total += (uint32_t)(t1 - t0);
            sample_heap();
            tok = (unsigned)id;
            sc64aux_poll();
            if (sc64aux_halted()) { t64_hwtelemetry_logf("ERROR,e2e,halted_by_host\n"); t64_hwtelemetry_flush(false); idle_forever(false); }
        }
        uint32_t p_end = TICKS_READ();
        log_stages(p, "decode", gen, st->ticks, dec_total);
        t64_hwtelemetry_logf("T64BENCH,E2E_PROMPT,p=%u,len=%u,gen=%u,prefill_ticks=%llu,decode_ticks=%llu,wall_start=%u,wall_end=%u\n",
            p, len, gen, (unsigned long long)pre_total, (unsigned long long)dec_total, (unsigned)p_start, (unsigned)p_end);
    }
    uint32_t run_end = TICKS_READ();
    bool guarded = guards_ok();
    t64_hwtelemetry_logf("T64BENCH,E2E_TOTAL,start=%u,end=%u,step_ticks_sum=%llu\n", (unsigned)run_start, (unsigned)run_end, (unsigned long long)run_total);
    t64_hwtelemetry_logf("T64BENCH,E2E_HEAP,heap_total_bytes=%u,heap_peak_used_bytes=%u,heap_min_remaining_bytes=%u,nonheap_reserved_bytes=%u,rdram_accounted_highwater_bytes=%u,samples=%u,instrumentation=post_token\n",
        heap_total, heap_peak, heap_total - heap_peak, (unsigned)get_memory_size() - heap_total, rdram_peak, heap_samples);
    t64_hwtelemetry_logf("T64BENCH,E2E_GUARDS,passed=%u\n", guarded);
    t64_hwtelemetry_logf("T64BENCH,E2E_AUX_FINAL,ready=%d,irq_count=%u,last_message=%08x\n", sc64aux_ready(), (unsigned)sc64aux_irq_count(), (unsigned)sc64aux_last_message());
    if (!guarded) goto failed;
    sol5_video_log();sol5_video_finish(true);
    t64_hwtelemetry_logf("STATUS,e2e_decoder,passed\n");
    t64_hwtelemetry_logf("T64BENCH,E2E_DECODER_DONE,1\n");
    t64_hwtelemetry_flush(true);
    idle_forever(true);
failed:
    sol5_video_finish(false);
    t64_hwtelemetry_logf("ERROR,e2e_decoder,failure\n");
    t64_hwtelemetry_flush(false);
    debugf("SOL5,GUEST_FAILED_IDLE,1\n");
    idle_forever(false);
    return 1;
}
