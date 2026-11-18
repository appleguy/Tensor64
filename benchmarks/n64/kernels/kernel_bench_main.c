#include <libdragon.h>
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "t64_kernels.h"
#include "../hardware_telemetry.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);
static uint32_t scaled_overlay, kv_overlay;
enum { DOT_BYTES = 65536, GUARD_BYTES = 64 };
static uint8_t *guard_mem;
static uint16_t *raw;

static uint32_t phys24(const void *p) { return PhysicalAddr(p) & 0xffffffu; }
static int32_t unpack_dot(const uint16_t *r, unsigned row) {
    const uint16_t *d = r + (row / 8) * 16;
    uint32_t u = ((uint32_t)d[8 + row % 8] << 16) | d[row % 8];
    int32_t v; memcpy(&v, &u, 4); return v;
}

static void idle_forever(bool complete) {
    (void)complete;
    for (;;) { sc64aux_poll(); wait_ms(10); }
}

static uint32_t lcg_state = 0x12345678;
static uint32_t lcg_next(void) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state >> 8;
}

static void log_bench(
    const char *kernel, const char *variant,
    unsigned rows, unsigned cols, unsigned k_dim, unsigned heads, unsigned ctx,
    uint64_t macs, uint32_t bytes_in, uint32_t bytes_out,
    unsigned reps, uint64_t total_ticks, uint32_t crc32, const char *status
) {
    uint64_t ticks_per_call = reps > 0 ? (total_ticks / reps) : 0;
    double mmac = (ticks_per_call > 0 && macs > 0) ? ((double)macs * 46.875) / (double)ticks_per_call : 0.0;
    t64_hwtelemetry_logf(
        "T64BENCH,KERNEL_BENCH,kernel=%s,variant=%s,rows=%u,cols=%u,k_dim=%u,heads=%u,ctx=%u,macs=%llu,bytes_in=%u,bytes_out=%u,reps=%u,total_ticks=%llu,ticks_per_call=%llu,mmac_per_sec=%.2f,crc32=%08x,status=%s\n",
        kernel, variant, rows, cols, k_dim, heads, ctx,
        (unsigned long long)macs, bytes_in, bytes_out, reps,
        (unsigned long long)total_ticks, (unsigned long long)ticks_per_call,
        mmac, crc32, status
    );
}

/* Sweep production shapes */
static void sweep_gemv(void) {
    static const struct { unsigned r, c; const char *name; } shapes[] = {
        {512, 512, "gemv_q_o"},
        {128, 512, "gemv_kv"},
        {1024, 512, "gemv_gate_up"},
        {512, 1024, "gemv_down"},
        {8192, 512, "gemv_head"}
    };

    int16_t *act = memalign(16, 1024 * sizeof(int16_t));
    int32_t sums[1024 / 64];
    for (int i = 0; i < 1024; i++) act[i] = (int16_t)((int)(lcg_next() % 16383u) - 8191);
    for (int g = 0; g < 1024 / 64; g++) {
        sums[g] = 0;
        for (int j = 0; j < 64; j++) sums[g] += act[g * 64 + j];
    }
    t64_quant q = {act, sums, 0.05f, 1024};
    data_cache_hit_writeback(act, 1024 * sizeof(int16_t));

    for (unsigned s = 0; s < sizeof(shapes)/sizeof(shapes[0]); s++) {
        unsigned rows = shapes[s].r;
        unsigned cols = shapes[s].c;
        size_t code_bytes = (size_t)rows * cols / 2;
        size_t scale_bytes = (size_t)(rows / 8) * (cols / 64) * 2;
        uint8_t *codes = memalign(64, code_bytes);
        uint8_t *scales = memalign(64, scale_bytes);
        if (!codes || !scales) continue;

        for (size_t i = 0; i < code_bytes; i++) codes[i] = (uint8_t)lcg_next();
        for (size_t i = 0; i < scale_bytes; i += 2) {
            uint16_t sc = (uint16_t)(1000 + (lcg_next() % 30000));
            scales[i] = (uint8_t)(sc >> 8);
            scales[i + 1] = (uint8_t)sc;
        }
        data_cache_hit_writeback(codes, code_bytes);
        data_cache_hit_writeback(scales, scale_bytes);

        t64_mat m = {rows, cols, codes, scales};
        q.cols = cols;

        /* Benchmark RSP execution */
        unsigned reps = (rows >= 8192) ? 4 : 16;
        uint32_t t0 = TICKS_READ();
        for (unsigned rep = 0; rep < reps; rep++) {
            for (unsigned g = 0; g < cols / 64; g++) {
                rspq_write(scaled_overlay, 0,
                    phys24(codes + (size_t)g * rows * 32),
                    phys24(act + g * 64),
                    phys24(raw),
                    rows,
                    phys24(scales + (size_t)g * (rows / 8) * 2),
                    (uint32_t)sums[g],
                    g != 0, 0
                );
            }
            rspq_flush();
            rspq_wait();
        }
        uint32_t t1 = TICKS_READ();
        uint64_t total_ticks = (uint32_t)(t1 - t0);

        uint32_t crc = t64_crc32(0, raw, rows * 4);
        uint64_t macs = (uint64_t)rows * cols;
        uint32_t bin = (uint32_t)(code_bytes + scale_bytes + cols * 2);
        uint32_t bout = rows * 4;

        log_bench(shapes[s].name, "rsp_v1", rows, cols, 64, 0, 0, macs, bin, bout, reps, total_ticks, crc, "PASS");
        sc64aux_poll();

        free(codes);
        free(scales);
    }
    free(act);
}

static void sweep_norm_quant(void) {
    enum { D = 512, REPS = 64 };
    float *x = memalign(16, D * sizeof(float));
    float *gamma = memalign(16, D * sizeof(float));
    float *y = memalign(16, D * sizeof(float));
    int16_t *act = memalign(16, D * sizeof(int16_t));
    int32_t sums[D / 64];

    for (int i = 0; i < D; i++) {
        x[i] = (float)((int)(lcg_next() % 2000) - 1000) / 300.0f;
        gamma[i] = 1.0f + (float)((int)(lcg_next() % 200) - 100) / 1000.0f;
    }
    t64_quant q = {act, sums, 0.0f, D};

    uint32_t t0 = TICKS_READ();
    for (unsigned rep = 0; rep < REPS; rep++) {
        t64_norm_quant(x, gamma, D, &q, y);
    }
    uint32_t t1 = TICKS_READ();

    uint32_t crc = t64_crc32(0, act, D * sizeof(int16_t));
    log_bench("norm_quant", "c_fused", D, D, 0, 0, 0, D * 2, D * 8, D * 2 + (D / 64) * 4, REPS, (uint32_t)(t1 - t0), crc, "PASS");

    free(x); free(gamma); free(y); free(act);
}

static void sweep_swiglu(void) {
    enum { REPS = 64 };
    unsigned dims[] = {1024, 1536};
    for (int idx = 0; idx < 2; idx++) {
        unsigned F = dims[idx];
        float *gate = memalign(16, F * sizeof(float));
        float *up = memalign(16, F * sizeof(float));
        float *ff = memalign(16, F * sizeof(float));
        for (unsigned i = 0; i < F; i++) {
            gate[i] = (float)((int)(lcg_next() % 2000) - 1000) / 200.0f;
            up[i] = (float)((int)(lcg_next() % 2000) - 1000) / 200.0f;
        }
        uint32_t t0 = TICKS_READ();
        for (unsigned rep = 0; rep < REPS; rep++) {
            t64_swiglu(gate, up, F, ff);
        }
        uint32_t t1 = TICKS_READ();
        uint32_t crc = t64_crc32(0, ff, F * sizeof(float));
        log_bench("swiglu", "c_ref", F, F, 0, 0, 0, F * 3, F * 8, F * 4, REPS, (uint32_t)(t1 - t0), crc, "PASS");
        free(gate); free(up); free(ff);
    }
}

static void sweep_rope(void) {
    enum { HEADS = 8, HD = 64, REPS = 128 };
    float *x = memalign(16, HEADS * HD * sizeof(float));
    float cos_tab[128][32], sin_tab[128][32];
    for (int p = 0; p < 128; p++) {
        for (int j = 0; j < 32; j++) {
            cos_tab[p][j] = cosf((float)(p * (j + 1)) * 0.01f);
            sin_tab[p][j] = sinf((float)(p * (j + 1)) * 0.01f);
        }
    }
    for (int i = 0; i < HEADS * HD; i++) x[i] = 1.0f;

    uint32_t t0 = TICKS_READ();
    for (unsigned rep = 0; rep < REPS; rep++) {
        t64_rope(x, HEADS, rep % 128, (const float (*)[32])cos_tab, (const float (*)[32])sin_tab);
    }
    uint32_t t1 = TICKS_READ();
    uint32_t crc = t64_crc32(0, x, HEADS * HD * sizeof(float));
    log_bench("rope", "c_ref", HEADS * HD, HEADS * HD, HD, HEADS, 128, HEADS * 32 * 4, HEADS * HD * 4 + 256, HEADS * HD * 4, REPS, (uint32_t)(t1 - t0), crc, "PASS");
    free(x);
}

static void sweep_attention_gqa(void) {
    enum { QH = 8, KVH = 2, HD = 64, CTX = 128 };
    t64_attn_config cfg = {QH, KVH, HD, CTX};
    float *q = memalign(16, QH * HD * sizeof(float));
    int8_t *kc = memalign(16, KVH * CTX * HD);
    int8_t *vc = memalign(16, KVH * CTX * HD);
    float *ks = memalign(16, KVH * CTX * sizeof(float));
    float *vs = memalign(16, KVH * CTX * sizeof(float));
    float *out_a = memalign(16, QH * HD * sizeof(float));

    for (int i = 0; i < QH * HD; i++) q[i] = 1.0f;
    for (int i = 0; i < KVH * CTX * HD; i++) { kc[i] = 1; vc[i] = 1; }
    for (int i = 0; i < KVH * CTX; i++) { ks[i] = 0.02f; vs[i] = 0.02f; }

    unsigned ctx_points[] = {32, 64, 128};
    for (int idx = 0; idx < 3; idx++) {
        unsigned pos = ctx_points[idx] - 1;
        enum { REPS = 16 };
        uint32_t t0 = TICKS_READ();
        for (unsigned rep = 0; rep < REPS; rep++) {
            t64_attention_gqa(q, kc, ks, vc, vs, pos, &cfg, out_a);
        }
        uint32_t t1 = TICKS_READ();
        uint32_t crc = t64_crc32(0, out_a, QH * HD * sizeof(float));
        uint64_t macs = (uint64_t)QH * (pos + 1) * HD * 2;
        log_bench("attn_gqa", "c_ref", QH * HD, (pos + 1), HD, QH, pos + 1, macs, (pos + 1) * HD * 2, QH * HD * 4, REPS, (uint32_t)(t1 - t0), crc, "PASS");
        sc64aux_poll();
    }

    free(q); free(kc); free(vc); free(ks); free(vs); free(out_a);
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("kernel_bench", "");
    debug_init_usblog();
    sc64aux_init(NULL);
    t64_hwtelemetry_init();
    t64_hwtelemetry_logf("META,schema=kernel_microbench_v1\n");
    t64_hwtelemetry_logf("T64BENCH,START,rdram_bytes=%u,expansion_pak=%u,ticks_per_sec=%u\n",
        (unsigned)get_memory_size(), get_memory_size() == 8388608, (unsigned)TICKS_PER_SECOND);

    guard_mem = memalign(64, DOT_BYTES + 2 * GUARD_BYTES);
    memset(guard_mem, 0xa5, DOT_BYTES + 2 * GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem, DOT_BYTES + 2 * GUARD_BYTES);
    raw = (uint16_t *)UncachedAddr(guard_mem + GUARD_BYTES);

    rspq_init();
    scaled_overlay = rspq_overlay_register(&rsp_scaled_i4);
    kv_overlay = rspq_overlay_register(&rsp_attention_kv);

    t64_hwtelemetry_logf("T64BENCH,KERNEL_SWEEP_START,shapes=5\n");
    sweep_gemv();
    sweep_norm_quant();
    sweep_swiglu();
    sweep_rope();
    sweep_attention_gqa();
    t64_hwtelemetry_logf("T64BENCH,KERNEL_SWEEP_DONE,1\n");
    t64_hwtelemetry_flush(true);
    idle_forever(true);
    return 0;
}
