/*
 * Falcon-H1-Tiny-90M FP32-math decode on the N64: published BF16 weights streamed from the SC64 MicroSD
 * (read-only), Mamba2 state + conv state in RDRAM, per-layer KV on SD scratch (RDRAM cannot hold both).
 * Per generated token prints id + hidden-state CRC32 for comparison with falcon_h1_90m_fp32/fp32_host.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>
#include <libcart/cart.h>
#include <malloc.h>

#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../falcon_h1_90m_fp32/fp32_falcon.h"
#include "prompt.h"

#ifndef FALCON_BANK_LBA
#define FALCON_BANK_LBA 10000000u
#endif
#define FALCON_MAXPOS 160
#ifndef FALCON_NNEW
#define FALCON_NNEW 128
#endif
#ifndef FALCON_RUN_ID
#define FALCON_RUN_ID 1u
#endif
#ifndef FALCON_STATE_LBA
#define FALCON_STATE_LBA 10400000u /* two slots, FALCON_STATE_SLOT_SECT apart; scratch past the bank */
#endif
#ifndef FALCON_BUDGET_SEC
#define FALCON_BUDGET_SEC 2700u /* checkpoint + exit (code 2) once a session's steps exceed this */
#endif
#ifndef FALCON_CKPT_EVERY
#define FALCON_CKPT_EVERY 8
#endif
#define FALCON_STATE_SLOT_SECT 10000u
#define FALCON_KV_LBA 10430000u /* layer*MAXPOS+pos, 2 sectors each */
#define FALCON_SSM_FLOATS (24u * 24 * 32 * 64)
#define FALCON_CONV_FLOATS (24u * 896 * 3)
#define TICKS_PER_SEC 46875000u
#define SEC 512u
#define RDBUF (65536u + SEC)

static uint8_t g_rd[RDBUF] __attribute__((aligned(16)));
static uint32_t g_sd_reads, g_sd_bytes, g_sd_ticks;

/* Read len bytes at byte offset off of the bank via sector reads. */
static int sd_rd(void *user, uint64_t off, void *dst, uint32_t len)
{
    (void)user;
    uint8_t *out = dst;
    while (len) {
        uint32_t lba = FALCON_BANK_LBA + (uint32_t)(off / SEC);
        uint32_t skip = (uint32_t)(off % SEC);
        uint32_t want = len + skip;
        if (want > 65536u) want = 65536u;
        uint32_t nsec = (want + SEC - 1) / SEC;
        data_cache_hit_invalidate(g_rd, nsec * SEC);
        uint32_t s0 = get_ticks();
        if (cart_card_rd_dram(g_rd, lba, nsec) != 0) return 1;
        g_sd_ticks += get_ticks() - s0;
        data_cache_hit_invalidate(g_rd, nsec * SEC);
        uint32_t avail = nsec * SEC - skip;
        uint32_t n = len < avail ? len : avail;
        memcpy(out, g_rd + skip, n);
        out += n; off += n; len -= n;
        ++g_sd_reads; g_sd_bytes += nsec * SEC;
    }
    return 0;
}

static FalconCtx g_ctx;
void fx_mark(int a, int b)
{
    static int n;
    if (n++ < 400) debugf("T64BENCH,FX_MARK,%d,%d\n", a, b);
}
static float *g_state; /* ssm floats then conv floats */
static uint8_t g_kvbuf[SEC * 2] __attribute__((aligned(16)));

/* KV scratch on SD: layer*MAXPOS+pos -> 2 sectors (k128, v128 floats) */
static int kv_load(void *user, int layer, int n, float *dst)
{
    (void)user;
    uint32_t lba = FALCON_KV_LBA + (uint32_t)layer * FALCON_MAXPOS * 2u;
    uint32_t nsec = (uint32_t)n * 2u;
    uint8_t *p = (uint8_t *)dst;
    for (uint32_t i = 0; i < nsec; i += 128) {
        uint32_t k = nsec - i < 128 ? nsec - i : 128;
        data_cache_hit_invalidate(p + (size_t)i * SEC, k * SEC);
        if (cart_card_rd_dram(p + (size_t)i * SEC, lba + i, k) != 0) return 1;
        data_cache_hit_invalidate(p + (size_t)i * SEC, k * SEC);
    }
    return 0;
}

static int kv_store(void *user, int layer, int pos, const float *src)
{
    (void)user;
    memcpy(g_kvbuf, src, sizeof g_kvbuf);
    data_cache_hit_writeback(g_kvbuf, sizeof g_kvbuf);
    return cart_card_wr_dram(g_kvbuf, FALCON_KV_LBA + ((uint32_t)layer * FALCON_MAXPOS + (uint32_t)pos) * 2u, 2) != 0;
}

typedef struct {
    uint32_t magic, run_id, window, gen, next_pos, tok, n_ids, cache_crc;
    uint16_t ids[FALCON_NNEW];
    uint8_t pad[SEC - 32 - 2 * FALCON_NNEW - 4];
    uint32_t hdr_crc;
} state_hdr_t;
_Static_assert(sizeof(state_hdr_t) == SEC, "state header must be one sector");
#define STATE_MAGIC 0x46414C43u
static state_hdr_t g_hdr __attribute__((aligned(16)));
static state_hdr_t g_hdr2 __attribute__((aligned(16)));

static uint32_t cache_crc(size_t bytes)
{
    return falcon_crc(0, g_state, bytes);
}

static bool state_save(uint32_t slot, size_t cache_bytes, uint32_t gen, int next_pos, int tok,
                       int n_ids, const uint16_t *ids)
{
    uint32_t lba = FALCON_STATE_LBA + slot * FALCON_STATE_SLOT_SECT;
    uint8_t *p = (uint8_t *)g_state;
    uint32_t nsec = (uint32_t)(cache_bytes / SEC);
    for (uint32_t i = 0; i < nsec; i += 128) {
        uint32_t k = nsec - i < 128 ? nsec - i : 128;
        data_cache_hit_writeback(p + (size_t)i * SEC, k * SEC);
        if (cart_card_wr_dram(p + (size_t)i * SEC, lba + 1 + i, k) != 0) return false;
    }
    memset(&g_hdr, 0, sizeof g_hdr);
    g_hdr.magic = STATE_MAGIC; g_hdr.run_id = FALCON_RUN_ID; g_hdr.window = FALCON_MAXPOS;
    g_hdr.gen = gen; g_hdr.next_pos = (uint32_t)next_pos; g_hdr.tok = (uint32_t)tok;
    g_hdr.n_ids = (uint32_t)n_ids; g_hdr.cache_crc = cache_crc(cache_bytes);
    for (int i = 0; i < n_ids; ++i) g_hdr.ids[i] = ids[i];
    g_hdr.hdr_crc = falcon_crc(0, &g_hdr, SEC - 4);
    data_cache_hit_writeback(&g_hdr, SEC);
    return cart_card_wr_dram(&g_hdr, lba, 1) == 0;
}

/* Returns the validated slot's header in g_hdr (cache loaded) or false. */
static bool state_load(size_t cache_bytes)
{
    bool have = false;
    uint32_t best_slot = 0;
    for (uint32_t slot = 0; slot < 2; ++slot) {
        uint32_t lba = FALCON_STATE_LBA + slot * FALCON_STATE_SLOT_SECT;
        data_cache_hit_invalidate(&g_hdr2, SEC);
        if (cart_card_rd_dram(&g_hdr2, lba, 1) != 0) continue;
        data_cache_hit_invalidate(&g_hdr2, SEC);
        if (g_hdr2.magic != STATE_MAGIC || g_hdr2.run_id != FALCON_RUN_ID ||
            g_hdr2.window != FALCON_MAXPOS ||
            g_hdr2.hdr_crc != falcon_crc(0, &g_hdr2, SEC - 4)) continue;
        if (!have || g_hdr2.gen > g_hdr.gen) { g_hdr = g_hdr2; have = true; best_slot = slot; }
    }
    if (!have) return false;
    uint32_t lba = FALCON_STATE_LBA + best_slot * FALCON_STATE_SLOT_SECT;
    uint8_t *p = (uint8_t *)g_state;
    uint32_t nsec = (uint32_t)(cache_bytes / SEC);
    for (uint32_t i = 0; i < nsec; i += 128) {
        uint32_t k = nsec - i < 128 ? nsec - i : 128;
        data_cache_hit_invalidate(p + (size_t)i * SEC, k * SEC);
        if (cart_card_rd_dram(p + (size_t)i * SEC, lba + 1 + i, k) != 0) return false;
        data_cache_hit_invalidate(p + (size_t)i * SEC, k * SEC);
    }
    return cache_crc(cache_bytes) == g_hdr.cache_crc;
}

static int run(void)
{
    /* VR4300 raises an unimplemented-operation exception on denormal floats; flush them to zero. */
    C1_WRITE_FCR31(C1_FCR31() | C1_FCR31_FS);
    if (cart_init() != 0 || cart_type != CART_SC) {
        debugf("STATUS,cart_init,failed\n");
        return 0;
    }
    if (cart_card_init() != 0) {
        debugf("STATUS,sd_card_init,failed\n");
        return 0;
    }
    size_t cache_bytes = (size_t)(FALCON_SSM_FLOATS + FALCON_CONV_FLOATS) * sizeof(float);
    g_ctx.rd = sd_rd; g_ctx.kv_load = kv_load; g_ctx.kv_store = kv_store; g_ctx.user = NULL;
    g_state = memalign(16, cache_bytes);
    g_ctx.kv = memalign(16, (size_t)FALCON_MAXPOS * 1024);
    if (g_state) memset(g_state, 0, cache_bytes);
    g_ctx.ssm = g_state; g_ctx.conv = g_state + FALCON_SSM_FLOATS;
    if (!g_state || !g_ctx.kv) { debugf("STATUS,cache_alloc,failed,bytes=%lu\n", (unsigned long)cache_bytes); return 0; }
    debugf("T64BENCH,FALCON_BEGIN,bank_lba=%lu,maxpos=%d,n_prompt=%d,n_new=%d,bank_bytes=%lu\n",
           (unsigned long)FALCON_BANK_LBA, FALCON_MAXPOS, FALCON_NPROMPT, FALCON_NNEW,
           (unsigned long)falcon_bank_bytes());
    float h[512];
    uint16_t ids[FALCON_NNEW];
    int tok = falcon_prompt[0], id = 0, pos = 0, n_ids = 0;
    uint32_t gen = 0;
    if (state_load(cache_bytes)) {
        pos = (int)g_hdr.next_pos; tok = (int)g_hdr.tok; n_ids = (int)g_hdr.n_ids; gen = g_hdr.gen;
        for (int i = 0; i < n_ids; ++i) ids[i] = g_hdr.ids[i];
        debugf("T64BENCH,FALCON_RESUME,pos=%d,n_ids=%d,gen=%lu\n", pos, n_ids, (unsigned long)gen);
    } else {
        memset(g_state, 0, cache_bytes);
        debugf("T64BENCH,FALCON_FRESH,1\n");
    }
    uint64_t run_ticks = 0;
    int steps = 0;
    for (; pos < FALCON_NPROMPT + FALCON_NNEW - 1; ++pos) {
        if (pos < FALCON_NPROMPT) tok = falcon_prompt[pos];
        uint32_t t0 = get_ticks();
        if (falcon_step(&g_ctx, tok, pos, h)) {
            debugf("T64BENCH,FALCON_FAIL,pos=%d,sd_reads=%lu\n", pos, (unsigned long)g_sd_reads);
            return 0;
        }
        uint32_t t1 = get_ticks();
        run_ticks += (uint32_t)(t1 - t0);
        ++steps;
        if (pos >= FALCON_NPROMPT - 1) {
            if (falcon_argmax(&g_ctx, h, &id)) { debugf("T64BENCH,FALCON_FAIL,argmax,pos=%d\n", pos); return 0; }
            debugf("T64BENCH,FALCON_TOKEN,n=%d,id=%d,hidden_crc=%08lx,step_ticks=%lu\n",
                   pos - FALCON_NPROMPT + 1, id, (unsigned long)falcon_crc(0, h, sizeof h),
                   (unsigned long)(t1 - t0));
            ids[n_ids++] = (uint16_t)id;
            tok = id;
        } else {
            debugf("T64BENCH,FALCON_PREFILL,pos=%d,hidden_crc=%08lx,step_ticks=%lu,sd_ticks=%lu\n",
                   pos, (unsigned long)falcon_crc(0, h, sizeof h), (unsigned long)(t1 - t0), (unsigned long)g_sd_ticks);
        }
        bool last = pos + 1 >= FALCON_NPROMPT + FALCON_NNEW - 1;
        bool over = run_ticks > (uint64_t)FALCON_BUDGET_SEC * TICKS_PER_SEC;
        if (!last && (over || steps == 1 || steps % FALCON_CKPT_EVERY == 0)) {
            ++gen;
            if (!state_save(gen & 1u, cache_bytes, gen, pos + 1, tok, n_ids, ids)) {
                debugf("T64BENCH,FALCON_FAIL,state_save,gen=%lu\n", (unsigned long)gen);
                return 0;
            }
            debugf("T64BENCH,FALCON_CHECKPOINT,gen=%lu,next_pos=%d,n_ids=%d\n", (unsigned long)gen, pos + 1, n_ids);
            if (over) return 2;
        }
    }
    debugf("T64BENCH,FALCON_DONE,1,sd_reads=%lu,sd_bytes=%lu\n",
           (unsigned long)g_sd_reads, (unsigned long)g_sd_bytes);
    return 1;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("falcon_fp32_rom", T64_BUILD_SHA);
    if (!debug_init_usblog()) return 1;
    int rc = run();
    debugf("T64BENCH,FALCON_EXIT,%d\n", rc);
    return rc == 1 ? 0 : (rc == 2 ? 0 : 1);
}
