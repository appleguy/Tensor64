/* SOL5 measurement harness, based on committed SOL4 opt6; shared decoder edits are untouched. */
#include <libdragon.h>
#include "../common/t64_pwd0.h"
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <libcart/cart.h>
#include "e2e_core.h"
#include "../hardware_telemetry.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sd_probe_geometry.h"
#include "sol5_video.h"

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);
static uint32_t scaled_overlay, kv_overlay;
enum { DOT_BYTES = 65536, GUARD_BYTES = 64, RDRAM_HWM_LIMIT = 7597480 };
#define SD_LBA_MIN 8192u
#define SD_LBA_MAX 524288u
#define SD_LBA_SPAN (SD_LBA_MAX - SD_LBA_MIN + 1u)
#define SD_GEOMETRY_LAST_LBA (SD_LBA_MAX + 256u)
#ifndef T64_SD_PROBE_VERIFIED_LAST_LBA
#define T64_SD_PROBE_VERIFIED_LAST_LBA 0u
#endif
#define PI_DOM1_LAT (*(volatile uint32_t *)0xa4600014u)
#define PI_DOM1_PWD (*(volatile uint32_t *)0xa4600018u)
#define PI_DOM1_PGS (*(volatile uint32_t *)0xa460001cu)
#define PI_DOM1_RLS (*(volatile uint32_t *)0xa4600020u)
static uint8_t *guard_mem;
static uint16_t *raw;
static e_state *g_state;
static unsigned heap_peak, heap_total, rdram_peak, heap_samples;
static unsigned gemv_cached_act_count, gemv_streamed_act_count;
static uint8_t sd_read_buffer[T64_SD_SECTOR_SIZE] __attribute__((aligned(16)));
static uint32_t sd_random_state = 0x5436F001u;
static bool sd_ready;
static bool pi_dom1_changed;
static uint32_t pi_dom1_saved[4];

static uint32_t clock_read(void) { return TICKS_READ(); }

static uint32_t sd_random_next(void)
{
    sd_random_state = sd_random_state * 1664525u + 1013904223u;
    return sd_random_state;
}

static uint32_t sd_random_lba(void)
{
    const uint64_t domain = UINT64_C(1) << 32;
    const uint64_t accepted = domain - domain % SD_LBA_SPAN;
    uint32_t value;
    do { value = sd_random_next(); } while ((uint64_t)value >= accepted);
    return SD_LBA_MIN + value % SD_LBA_SPAN;
}

/* Read-only on-media guard copied from sd_tail_probe: validate the declared
 * FAT/exFAT range before issuing any random sector reads. */
static bool sd_read_only_init(void)
{
    int cart_rc = cart_init();
    if (cart_rc != 0 || cart_type != CART_SC) {
        t64_hwtelemetry_logf("ERROR,sd_cart_init,code=%d,cart_type=%d\n", cart_rc, cart_type);
        return false;
    }
    int sd_rc = cart_card_init();
    if (sd_rc != 0) {
        t64_hwtelemetry_logf("ERROR,sd_card_init,code=%d\n", sd_rc);
        return false;
    }
    if (cart_card_rd_dram(sd_read_buffer, 0u, 1u) != 0) {
        t64_hwtelemetry_logf("ERROR,sd_geometry,lba0_read=1\n");
        return false;
    }
    t64_sd_geometry_t geometry;
    if (!t64_sd_geometry_from_sector0(sd_read_buffer, SD_LBA_MIN,
                                      SD_GEOMETRY_LAST_LBA, &geometry)) {
        t64_hwtelemetry_logf("ERROR,sd_geometry,range_not_covered=1\n");
        return false;
    }
    if (T64_SD_PROBE_VERIFIED_LAST_LBA &&
        T64_SD_PROBE_VERIFIED_LAST_LBA < SD_GEOMETRY_LAST_LBA) {
        t64_hwtelemetry_logf("ERROR,sd_geometry,compiled_capacity_bound_too_small=1\n");
        return false;
    }
    t64_hwtelemetry_logf("T64BENCH,SD_GEOMETRY,layout=%u,first_lba=%u,last_lba=%u,declared_sectors=%u,read_only=1\n",
        geometry.layout, geometry.partition_first_lba, geometry.partition_last_lba,
        geometry.declared_sectors);
    sd_ready = true;
    return true;
}

static bool sd_read_eight(uint32_t *out_ticks, uint32_t *out_crc)
{
    if (!sd_ready) return false;
    uint32_t start = TICKS_READ();
    uint32_t crc = 0;
    for (unsigned i = 0; i < 8u; ++i) {
        uint32_t lba = sd_random_lba();
        if (cart_card_rd_dram(sd_read_buffer, lba, 1u) != 0) {
            t64_hwtelemetry_logf("ERROR,sd_read,lba=%u,read=%u\n", lba, i);
            return false;
        }
        crc = e_crc32(crc, sd_read_buffer, sizeof(sd_read_buffer));
    }
    *out_ticks = TICKS_READ() - start;
    *out_crc = crc;
    return true;
}

static bool apply_fast_dom1_once(void)
{
    pi_dom1_saved[0] = PI_DOM1_LAT; pi_dom1_saved[1] = PI_DOM1_PWD;
    pi_dom1_saved[2] = PI_DOM1_PGS; pi_dom1_saved[3] = PI_DOM1_RLS;
    if (!t64_pwd0_arm()) { t64_hwtelemetry_logf("ERROR,pi_pwd0_arm\n"); return false; }
    PI_DOM1_LAT = 40u; PI_DOM1_PWD = 0u; PI_DOM1_PGS = 15u; PI_DOM1_RLS = 0u;
    uint32_t lat = PI_DOM1_LAT, pwd = PI_DOM1_PWD, pgs = PI_DOM1_PGS, rls = PI_DOM1_RLS;
    pi_dom1_changed = true;
    t64_hwtelemetry_logf("T64BENCH,PI_DOM1,lat=%u,pwd=%u,pgs=%u,rls=%u,readback_ok=%u,scope=post_dfs_and_assets\n",
        lat, pwd, pgs, rls, lat == 40u && pwd == 0u && pgs == 15u && rls == 0u);
    return lat == 40u && pwd == 0u && pgs == 15u && rls == 0u;
}

static void restore_dom1(void)
{
    if (!pi_dom1_changed) return;
    if (pi_dom1_saved[1] == 0u) {
        if (!t64_pwd0_enable_or_boot()) { t64_hwtelemetry_logf("ERROR,pi_pwd0_arm_failed_restore\n"); }
    } else {
        PI_DOM1_LAT = pi_dom1_saved[0]; PI_DOM1_PWD = pi_dom1_saved[1];
        PI_DOM1_PGS = pi_dom1_saved[2]; PI_DOM1_RLS = pi_dom1_saved[3];
    }
    pi_dom1_changed = false;
}

static const char *case_name(unsigned p)
{
#if E_F_CFG == 1024
    return p == 0u ? "ctrl_f1024" : "engram_sd";
#else
    (void)p;
    return "x6_f1344";
#endif
}

static bool case_uses_sd(unsigned p)
{
#if E_F_CFG == 1024
    return p == 1u;
#else
    (void)p;
    return false;
#endif
}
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
    if (m->cols <= 512u) gemv_cached_act_count++;
    else gemv_streamed_act_count++;
    data_cache_hit_writeback((void *)q->act, m->cols * sizeof(int16_t));
    data_cache_hit_writeback((void *)q->sums, (m->cols / 64) * sizeof(int32_t));
    rspq_write(scaled_overlay, 1,
               phys24(m->codes),
               phys24(q->act),
               phys24(raw),
               m->rows,
               phys24(m->scales),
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
    t64_status_init("heldout_rom_a_x6_sd_v1", "");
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
#if E_F_CFG == 1024
    if (n_prompts != 2u || gen != 1u) { t64_hwtelemetry_logf("ERROR,e2e,case_count_or_gen\n"); goto failed; }
#else
    if (n_prompts != 1u || gen != 1u) { t64_hwtelemetry_logf("ERROR,e2e,case_count_or_gen\n"); goto failed; }
#endif
    e_model *model = memalign(64, sizeof(*model));
    g_state = memalign(64, sizeof(*g_state));
    guard_mem = memalign(64, DOT_BYTES + 2 * GUARD_BYTES);
    if (!model || !g_state || !guard_mem || !e_model_load(model, blob, blob_n)) { t64_hwtelemetry_logf("ERROR,e2e,model_load\n"); goto failed; }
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
    if (blob_n < 8u || memcmp(blob, "T64E2E01", 8u) != 0) {
        t64_hwtelemetry_logf("ERROR,e2e,expected_v1_pack\n");
        goto failed;
    }

#if E_F_CFG == 1024
    if (!sd_read_only_init()) goto failed;
#endif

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

    if (!apply_fast_dom1_once()) goto failed;
    st->clock = clock_read;
    sample_heap();
    uint32_t run_start = TICKS_READ(); uint64_t run_total = 0;
    const uint8_t *cur = pb + 16;
    for (unsigned p = 0; p < n_prompts; p++) {
        const char *name = case_name(p);
        bool sd_case = case_uses_sd(p);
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
            uint32_t sd_ticks = 0, sd_crc = 0;
            if (sd_case && !sd_read_eight(&sd_ticks, &sd_crc)) goto failed;
            gemv_cached_act_count = 0;
            gemv_streamed_act_count = 0;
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
            t64_hwtelemetry_logf("T64BENCH,GEMV_PATHS,case=%s,cached_act_gemvs=%u,streamed_act_gemvs=%u,streamed_act_cols=%u,overlay=scaled_gemv_cached_wait\n",
                name, gemv_cached_act_count, gemv_streamed_act_count, gemv_streamed_act_count ? (unsigned)E_F : 0u);
            t64_hwtelemetry_logf("T64BENCH,SD_READS,case=%s,engram_compute=absent,read_only=1,reads=%u,bytes=%u,ticks=%u,checksum=%08x\n",
                name, sd_case ? 8u : 0u, sd_case ? 4096u : 0u, sd_ticks, sd_crc);
            uint32_t case_total = sd_ticks + (uint32_t)(t1 - t0);
            t64_hwtelemetry_logf("T64BENCH,CASE_TOTAL,case=%s,prompt_index=%u,context=%u,prompt_tokens=%u,gen_tokens=1,compute_ticks=%u,sd_ticks=%u,total_ticks=%u,pi_bytes_per_token=0,pi_mb_per_s=NA,pi_wait_ticks=0,rdram_highwater_bytes=%u\n",
                name, p, st->pos, len, (unsigned)(t1 - t0), sd_ticks, case_total, rdram_peak);
            if (rdram_peak > RDRAM_HWM_LIMIT) {
                t64_hwtelemetry_logf("ERROR,rdram_hwm,bytes=%u,limit=%u\n", rdram_peak, RDRAM_HWM_LIMIT);
                goto failed;
            }
            sc64aux_poll();
            if (sc64aux_halted()) { t64_hwtelemetry_logf("ERROR,e2e,halted_by_host\n"); t64_hwtelemetry_flush(false); idle_forever(false); }
        }
        uint32_t p_end = TICKS_READ();
        log_stages(p, "decode", gen, st->ticks, dec_total);
        t64_hwtelemetry_logf("T64BENCH,E2E_PROMPT,p=%u,len=%u,gen=%u,prefill_ticks=%llu,decode_ticks=%llu,wall_start=%u,wall_end=%u\n",
            p, len, gen, (unsigned long long)pre_total, (unsigned long long)dec_total, (unsigned)p_start, (unsigned)p_end);
    }
    restore_dom1();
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
    restore_dom1();
    sol5_video_finish(false);
    t64_hwtelemetry_logf("ERROR,e2e_decoder,failure\n");
    t64_hwtelemetry_flush(false);
    debugf("SOL5,GUEST_FAILED_IDLE,1\n");
    idle_forever(false);
    return 1;
}
