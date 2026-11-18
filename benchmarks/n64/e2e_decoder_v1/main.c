#include <libdragon.h>
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "e2e_core.h"
#include "attention_partials.h"
#include "../hardware_telemetry.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"

#if T64_GATE_PA
#include <libcart/cart.h>
static uint8_t *g_sd_scratch = NULL;
static uint32_t g_pa_read_ticks[1000];
static uint32_t g_pa_token_ticks[1000];
static uint32_t g_pa_sample_count = 0;
static uint32_t g_pa_fpga_errors = 0;
static uint32_t g_pa_total_reads = 0;
static uint32_t g_pa_prng = 0x5436F001u;

static inline uint32_t pa_prng_next(void) {
    g_pa_prng = (g_pa_prng * 1664525u + 1013904223u);
    return g_pa_prng;
}

static inline uint32_t pa_get_random_lba(void) {
    enum { LBA_MIN = 8192u, LBA_MAX = 524288u };
    return LBA_MIN + (pa_prng_next() % (LBA_MAX - LBA_MIN - 8u));
}

void t64_gate_pa_mid_token(void) {
    if (!g_sd_scratch) return;
    uint32_t lba = pa_get_random_lba();
    uint32_t rd_t0 = TICKS_READ();
    int rc = cart_card_rd_dram(g_sd_scratch, lba, 8u);
    uint32_t rd_t1 = TICKS_READ();
    g_pa_total_reads++;
    if (rc != 0) g_pa_fpga_errors++;
    uint32_t rd_ticks = rd_t1 - rd_t0;
    if (g_pa_sample_count < 1000) {
        g_pa_read_ticks[g_pa_sample_count] = rd_ticks;
    }
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    return (va > vb) - (va < vb);
}
#endif

#if T64_GATE_PC
static uint8_t *g_pc_scratch = NULL;
#endif

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);
/* The resident attention overlay processes exactly 128 positions.  Changing
 * the portable core's context without replacing that ABI would leave part of
 * the key/value result unwritten or use the wrong per-head strides. */
#ifndef T64_EXPERIMENTAL_SEGMENTED_ATTENTION
#define T64_EXPERIMENTAL_SEGMENTED_ATTENTION 0
#endif
_Static_assert(E_CTX == 128 || (E_CTX == 256 && T64_EXPERIMENTAL_SEGMENTED_ATTENTION),
               "RSP attention overlay requires 128-position context");
_Static_assert(E_HD == 64, "RSP attention partial layout requires 64 dimensions");
enum { KV_SEGMENT = 128, KV_PARTS = E_CTX / KV_SEGMENT };
static uint32_t scaled_overlay, kv_overlay;
enum { DOT_BYTES = 65536, GUARD_BYTES = 64 };
static uint8_t *guard_mem;
static uint16_t *raw;
static e_state *g_state;
static unsigned heap_peak, heap_total, rdram_peak, heap_samples;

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
static int16_t rsp_exp_act[E_MAXCOLS] __attribute__((aligned(16)));
static int32_t rsp_exp_sums[(E_MAXCOLS + 63) / 64] __attribute__((aligned(16)));

static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    const int16_t *act; const int32_t *sums;
    if (m->rows % 32 || m->cols % 64 || m->rows * 4u > DOT_BYTES ||
        !e_quant_exp_inputs(q, m->cols, m->scale_exp, rsp_exp_act, rsp_exp_sums, &act, &sums)) return false;
    data_cache_hit_writeback((void *)act, m->cols * sizeof(int16_t));
    data_cache_hit_writeback((void *)sums, (m->cols / 64) * sizeof(int32_t));
    rspq_write(scaled_overlay, 1,
               phys24(m->codes),
               phys24(act),
               phys24(raw),
               m->rows,
               phys24(m->scales),
               phys24(sums),
               (uint32_t)(m->cols / 64),
               0);
    rspq_flush(); rspq_wait();
    data_cache_hit_invalidate(raw, m->rows * 4u);
    unpack_dots(raw, m->rows, out);
    return true;
}
static bool rsp_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    (void)ctx; const e_state *s = g_state;
    for (unsigned h = 0; h < E_NH; h++) for (unsigned p = 0; p < KV_PARTS; p++)
        rspq_write(kv_overlay, 0, phys24(s->kc[l][h / 4] + p * KV_SEGMENT * E_HD),
                   phys24(qc + h * E_HD), phys24(raw + (h * E_CTX + p * KV_SEGMENT) * 2), KV_SEGMENT);
    rspq_flush(); rspq_wait();
    data_cache_hit_invalidate(raw, E_NH * E_CTX * 4u);
    for (unsigned h = 0; h < E_NH; h++)
        unpack_dots(raw + h * E_CTX * 2, E_CTX, dots + h * E_CTX);
    return true;
}
static bool rsp_val(void *ctx, unsigned l, const int16_t *wc, int32_t *dots) {
    (void)ctx; const e_state *s = g_state;
    for (unsigned h = 0; h < E_NH; h++) for (unsigned p = 0; p < KV_PARTS; p++)
        rspq_write(kv_overlay, 1, phys24(s->vc[l][h / 4] + p * KV_SEGMENT * E_HD),
                   phys24(wc + h * E_CTX + p * KV_SEGMENT),
                   phys24(raw + (h * KV_PARTS + p) * E_HD * 2), KV_SEGMENT);
    rspq_flush(); rspq_wait();
    data_cache_hit_invalidate(raw, E_NH * KV_PARTS * E_HD * 4u);
    for (unsigned h = 0; h < E_NH; h++)
        if (!e_reduce_value_partials(raw + h * KV_PARTS * E_HD * 2, KV_PARTS, dots + h * E_HD)) return false;
    return true;
}
typedef struct {
    uint32_t virt_addr;
    uint32_t phys_addr;
} engram_map_entry_t;

static uint32_t g_engram_map_count = 0;
static engram_map_entry_t *g_engram_map = NULL;

static void engram_map_init(uint32_t cart_base) {
    uint32_t hdr[64] __attribute__((aligned(16)));
    dma_read(hdr, cart_base, 256);
    data_cache_hit_invalidate(hdr, 256);
    if (memcmp(hdr, "T64ENG02", 8) != 0) return;
    uint32_t count_buf[4] __attribute__((aligned(16))) = {0};
    dma_read(count_buf, cart_base + 256, 4);
    data_cache_hit_invalidate(count_buf, 16);
    uint32_t count = count_buf[0];
    if (!count || count > 16384) return;
    g_engram_map = memalign(16, count * sizeof(engram_map_entry_t));
    if (!g_engram_map) return;
    dma_read(g_engram_map, cart_base + 260, count * sizeof(engram_map_entry_t));
    data_cache_hit_invalidate(g_engram_map, (count * sizeof(engram_map_entry_t) + 15) & ~15u);
    g_engram_map_count = count;
}

static inline uint32_t engram_map_lookup(uint32_t virt_addr) {
    if (!g_engram_map || !g_engram_map_count) return virt_addr;
    int lo = 0, hi = (int)g_engram_map_count - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        uint32_t v = g_engram_map[mid].virt_addr;
        if (v == virt_addr) return g_engram_map[mid].phys_addr;
        if (v < virt_addr) lo = mid + 1;
        else hi = mid - 1;
    }
    return virt_addr;
}

static void rsp_sync(void *ctx, const void *p, size_t n) { (void)ctx; data_cache_hit_writeback((void *)p, n); }
static void n64_cart_read(void *ctx, void *dst, uint32_t cart_addr, size_t bytes) {
    (void)ctx;
    uint32_t target_addr = engram_map_lookup(cart_addr);
    data_cache_hit_writeback_invalidate(dst, (bytes + 15) & ~15u);
    dma_read_async(dst, target_addr & ~1u, (bytes + 1) & ~1u);
    dma_wait();
    data_cache_hit_invalidate(dst, (bytes + 15) & ~15u);
}
static const e_backend rsp_backend = {NULL, rsp_gemv, rsp_key, rsp_val, rsp_sync, n64_cart_read};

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

#include "stage_format.h"

static bool log_stages(unsigned p, const char *scope, unsigned tokens, const uint64_t *t) {
    char line[512];
    if (!e_format_stages(line, sizeof line, p, scope, tokens, t)) {
        t64_hwtelemetry_logf("ERROR,e2e,stage_format,p=%u\n", p);
        return false;
    }
    t64_hwtelemetry_logf("%s", line);
    return true;
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("e2e_decoder_v1", "");
    debug_init_usblog();
    sc64aux_init(NULL); /* AUX HALT/REBOOT/PING are honored by IRQ and by explicit polls below. */
    t64_hwtelemetry_init();
    t64_hwtelemetry_logf("META,schema=e2e_decoder_v1\n");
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
    if (model->is_v2) {
        engram_map_init(0x10800000);
        e_model_set_engram_tables(model, NULL, 0x10800000);
    }
#if T64_GATE_PA
    if (cart_init() != 0 || cart_card_init() != 0) {
        t64_hwtelemetry_logf("ERROR,pa_cart_init_failed\n");
        goto failed;
    }
    g_sd_scratch = malloc_uncached(4096u);
    if (!g_sd_scratch) {
        t64_hwtelemetry_logf("ERROR,pa_sd_scratch_alloc_failed\n");
        goto failed;
    }
    t64_hwtelemetry_logf("T64BENCH,GATE_PA_INIT,status=ok\n");
#endif
#if T64_GATE_PC
    g_pc_scratch = malloc_uncached(1024 * 1024);
    if (!g_pc_scratch) {
        t64_hwtelemetry_logf("ERROR,pc_scratch_alloc_failed\n");
        goto failed;
    }
    t64_hwtelemetry_logf("T64BENCH,GATE_PC_INIT,scratch_bytes=%u,status=ok\n", 1024 * 1024);
#endif
    e_state *st = g_state;
    memset(guard_mem, 0xa5, DOT_BYTES + 2 * GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem, DOT_BYTES + 2 * GUARD_BYTES);
    raw = (uint16_t *)(guard_mem + GUARD_BYTES);
    rspq_init();
    scaled_overlay = rspq_overlay_register(&rsp_scaled_i4);
    kv_overlay = rspq_overlay_register(&rsp_attention_kv);
    t64_hwtelemetry_logf("T64BENCH,E2E_SETUP,d=512,q_heads=8,kv_heads=2,head_dim=64,ffn=%u,ctx=%u,physical_layers=3,loops=%u,steps=%u,vocab=8192,kv_share_loops=1,kv_bits=8,scale_q=15,linear_output_q=6,act_qmax=8191,query_qmax=8191,prob_qmax=32767,backend=rsp_kv_cpu_softmax,weights_bytes=%u,weights_crc32=%08x,prompts_crc32=%08x,n_prompts=%u,gen_tokens=%u,load_ticks=%u\n",
        (unsigned)E_F, (unsigned)E_CTX, (unsigned)E_LOOPS, (unsigned)E_STEPS, (unsigned)blob_n, (unsigned)wcrc, (unsigned)pcrc, n_prompts, gen, (unsigned)t_load);

    /* Untimed canaries: RSP vs exact CPU integer reference on real weights / synthetic K,V. */
    wait_ms(5000);
    {
        e_state_reset(st);
        uint32_t seed = 0x1234567u;
        static int32_t ref_q6[E_VOCAB];
        unsigned bad_g = 0, bad_k = 0, bad_v = 0;
        const e_mat *mats[4] = {&model->w[0][M_WQ], &model->w[1][M_WD], &model->emb, model->is_v2 ? &model->head_b : &model->emb};
        unsigned n_canary_mats = model->is_v2 ? 4 : 3;
        for (unsigned i = 0; i < n_canary_mats; i++) {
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
#if T64_GATE_PC
    uint64_t all_dec_total = 0;
#endif
    const uint8_t *cur = pb + 16;
    for (unsigned p = 0; p < n_prompts; p++) {
        unsigned len = rd32be(cur); const uint8_t *idp = cur + 4; cur += 4 + ((len * 2 + 3) & ~3u);
        if (!len || len + gen > E_CTX) { t64_hwtelemetry_logf("ERROR,e2e,prompt_length\n"); goto failed; }
        e_state_reset(st); st->clock = clock_read;
        data_cache_hit_writeback(st->kc, sizeof(st->kc)); data_cache_hit_writeback(st->vc, sizeof(st->vc));
        uint32_t p_start = TICKS_READ(); uint64_t snap[S_NSTAGE], pre_total = 0, dec_total = 0;
        for (unsigned i = 0; i + 1 < len; i++) {
            unsigned tok = ((unsigned)idp[2 * i] << 8) | idp[2 * i + 1];
            uint32_t s0 = TICKS_READ();
            if (e_step(model, st, &rsp_backend, tok, false) < 0) { t64_hwtelemetry_logf("ERROR,e2e,prefill_step,p=%u,i=%u\n", p, i); goto failed; }
            pre_total += (uint32_t)(TICKS_READ() - s0);
            sample_heap();
        }
        memcpy(snap, st->ticks, sizeof snap);
        if (!log_stages(p, "prefill", len - 1, snap)) goto failed;
        memset(st->ticks, 0, sizeof st->ticks);
        unsigned tok = ((unsigned)idp[2 * (len - 1)] << 8) | idp[2 * (len - 1) + 1];
        run_total += pre_total;
        if (model->is_v2) {
            e_engram_prefetch(model, st, tok, &rsp_backend);
        }
        for (unsigned j = 0; j < gen; j++) {
#if T64_GATE_PC
            /* 1 MB continuous asynchronous PI DMA into scratch buffer */
            dma_read_async(g_pc_scratch, 0x10040000, 1024 * 1024);
#endif
            uint32_t t0 = TICKS_READ();
            int id = e_step(model, st, &rsp_backend, tok, true);
#if T64_GATE_PC
            dma_wait();
#endif
            uint32_t t1 = TICKS_READ();
            if (id < 0) { t64_hwtelemetry_logf("ERROR,e2e,decode_step,p=%u,i=%u\n", p, j); goto failed; }
#if T64_GATE_PA
            if (g_pa_sample_count < 1000) {
                g_pa_token_ticks[g_pa_sample_count] = t1 - t0;
                g_pa_sample_count++;
            }
#endif
            t64_hwtelemetry_logf("T64BENCH,E2E_TOK,p=%u,i=%u,id=%d,crc=%08x,start=%u,end=%u,ticks=%u\n", p, j, id,
                (unsigned)e_crc32_be_floats(st->logits, E_VOCAB), (unsigned)t0, (unsigned)t1, (unsigned)(t1 - t0));
            dec_total += (uint32_t)(t1 - t0);
#if T64_GATE_PC
            all_dec_total += (uint32_t)(t1 - t0);
#endif
            run_total += (uint32_t)(t1 - t0);
            sample_heap();
            tok = (unsigned)id;
            if (model->is_v2 && j + 1 < gen) {
                e_engram_prefetch(model, st, tok, &rsp_backend);
            }
            sc64aux_poll();
            if (sc64aux_halted()) { t64_hwtelemetry_logf("ERROR,e2e,halted_by_host\n"); t64_hwtelemetry_flush(false); idle_forever(false); }
        }
        uint32_t p_end = TICKS_READ();
        if (!log_stages(p, "decode", gen, st->ticks)) goto failed;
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
#if T64_GATE_PA
    debugf("Pass 0 complete (%u tokens). Continuing until 1000 tokens for P-A gate...\n", (unsigned)g_pa_sample_count);
    while (g_pa_sample_count < 1000) {
        for (unsigned p = 0; p < n_prompts && g_pa_sample_count < 1000; p++) {
            const uint8_t *cur_p = pb + 16;
            for (unsigned k = 0; k < p; k++) {
                unsigned l = rd32be(cur_p);
                cur_p += 4 + ((l * 2 + 3) & ~3u);
            }
            unsigned len = rd32be(cur_p);
            const uint8_t *idp = cur_p + 4;
            e_state_reset(st); st->clock = NULL;
            data_cache_hit_writeback(st->kc, sizeof(st->kc));
            data_cache_hit_writeback(st->vc, sizeof(st->vc));
            for (unsigned i = 0; i + 1 < len; i++) {
                unsigned tok = ((unsigned)idp[2 * i] << 8) | idp[2 * i + 1];
                e_step(model, st, &rsp_backend, tok, false);
            }
            unsigned tok = ((unsigned)idp[2 * (len - 1)] << 8) | idp[2 * (len - 1) + 1];
            if (model->is_v2) e_engram_prefetch(model, st, tok, &rsp_backend);
            for (unsigned j = 0; j < gen && g_pa_sample_count < 1000; j++) {
                uint32_t t0 = TICKS_READ();
                int id = e_step(model, st, &rsp_backend, tok, true);
                uint32_t t1 = TICKS_READ();
                if (id < 0) goto failed;
                g_pa_token_ticks[g_pa_sample_count] = t1 - t0;
                g_pa_sample_count++;
                tok = (unsigned)id;
                if (model->is_v2 && j + 1 < gen) e_engram_prefetch(model, st, tok, &rsp_backend);
                if (g_pa_sample_count % 100 == 0) {
                    debugf("GATE_PA_PROGRESS,tokens=%u/1000,fpga_errors=%u\n", (unsigned)g_pa_sample_count, (unsigned)g_pa_fpga_errors);
                }
                sc64aux_poll();
                if (sc64aux_halted()) goto failed;
            }
        }
    }
    debugf("Completed 1000 tokens for P-A gate. Computing statistics...\n");
    static uint32_t s_sort_reads[1000];
    static uint32_t s_sort_tokens[1000];
    memcpy(s_sort_reads, g_pa_read_ticks, sizeof(s_sort_reads));
    memcpy(s_sort_tokens, g_pa_token_ticks, sizeof(s_sort_tokens));
    qsort(s_sort_reads, 1000, sizeof(uint32_t), cmp_u32);
    qsort(s_sort_tokens, 1000, sizeof(uint32_t), cmp_u32);

    uint32_t sd_p50_us = (uint32_t)(((uint64_t)s_sort_reads[500] * 1000000ULL) / TICKS_PER_SECOND);
    uint32_t sd_p99_us = (uint32_t)(((uint64_t)s_sort_reads[990] * 1000000ULL) / TICKS_PER_SECOND);
    float tok_p50_ms = (float)s_sort_tokens[500] * 1000.0f / (float)TICKS_PER_SECOND;
    float tok_p99_ms = (float)s_sort_tokens[990] * 1000.0f / (float)TICKS_PER_SECOND;
    float delta_p50_ms = tok_p50_ms - 431.253f;
    float delta_p99_ms = tok_p99_ms - 437.765f;
    bool pa_passed = (g_pa_fpga_errors == 0) && (delta_p50_ms < 20.0f) && (delta_p99_ms < 20.0f);
    t64_hwtelemetry_logf("T64BENCH,GATE_PA_SUMMARY,tokens=1000,fpga_errors=%u,sd_read_p50_us=%u,sd_read_p99_us=%u,tok_p50_ms=%.3f,tok_p99_ms=%.3f,delta_ms_p50=%.3f,delta_ms_p99=%.3f,passed=%u\n",
        (unsigned)g_pa_fpga_errors, (unsigned)sd_p50_us, (unsigned)sd_p99_us, tok_p50_ms, tok_p99_ms, delta_p50_ms, delta_p99_ms, (unsigned)pa_passed);
#endif
#if T64_GATE_PC
    float pc_mean_ms = (float)all_dec_total * 1000.0f / (float)((uint64_t)TICKS_PER_SECOND * n_prompts * gen);
    float delta_pc_ms = pc_mean_ms - 431.325f;
    bool pc_alive = delta_pc_ms <= 20.0f;
    bool pc_killed = delta_pc_ms >= 56.0f;
    t64_hwtelemetry_logf("T64BENCH,GATE_PC_SUMMARY,dma_mb_per_tok=1,tokens=%u,baseline_mean_ms=431.325,pc_mean_ms=%.3f,delta_ms_per_mb=%.3f,alive=%u,killed=%u\n",
        (unsigned)(n_prompts * gen), pc_mean_ms, delta_pc_ms, (unsigned)pc_alive, (unsigned)pc_killed);
#endif
    t64_hwtelemetry_logf("STATUS,e2e_decoder,passed\n");
    t64_hwtelemetry_logf("T64BENCH,E2E_DECODER_DONE,1\n");
    t64_hwtelemetry_flush(true);
    idle_forever(true);
failed:
    t64_hwtelemetry_logf("ERROR,e2e_decoder,failure\n");
    t64_hwtelemetry_flush(false);
    idle_forever(false);
    return 1;
}
