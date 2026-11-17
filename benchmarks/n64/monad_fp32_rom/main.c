/*
 * Monad 57M FP32-math decode on the N64: published BF16 weights streamed from
 * the SC64 MicroSD (read-only); full-context FP32 KV (156 positions, 131072 B/token, 20.4 MB) lives in
 * SC64 SDRAM (PI DMA write/read, layer-major), RDRAM holds only the working set (one layer's KV, 312 KB). Per generated token
 * prints id + hidden-state CRC32 for comparison with the host reference
 * (monad57m/fp32_host, same window).
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>
#include <libcart/cart.h>
#include <malloc.h>
#include <cop1.h>

#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"
#include "../monad57m/fp32_monad.h"
#include "prompt.h"

#ifndef MONAD_BANK_LBA
#define MONAD_BANK_LBA 9600000u
#endif
#ifndef MONAD_WINDOW
#define MONAD_WINDOW 0 /* 0 = full context, KV in SDRAM; nonzero = RDRAM ring (legacy) */
#endif
#ifndef MONAD_NNEW
#define MONAD_NNEW 128
#endif
#ifndef MONAD_RUN_ID
#define MONAD_RUN_ID 1u
#endif
#ifndef MONAD_STATE_LBA
#define MONAD_STATE_LBA 9900000u /* two slots, MONAD_STATE_SLOT_SECT apart; scratch past the bank */
#endif
#ifndef MONAD_BUDGET_SEC
#define MONAD_BUDGET_SEC 2700u /* checkpoint + exit (code 2) once a session's steps exceed this */
#endif
#ifndef MONAD_CKPT_EVERY
#define MONAD_CKPT_EVERY 8
#endif
#ifndef MONAD_KV_BASE
#define MONAD_KV_BASE 0x10100000u /* 1 MiB ROM keepout, then the full-context KV arena */
#endif
#define MONAD_REC_BYTES (2u * 256u * 4u)
#define MONAD_SDRAM_BASE 0x10000000u
#define MONAD_ROM_KEEP_BYTES 0x00100000u
#define MONAD_SDRAM_USB_BASE 0x13FE0000u
#define MONAD_SDRAM_USB_BYTES 0x00020000u
#define MONAD_KV_BYTES (64u * MONAD_MAXPOS * MONAD_REC_BYTES)
#define MONAD_LAYER_SECT (MONAD_MAXPOS * MONAD_REC_BYTES / 512u)
#define MONAD_STATE_SLOT_SECT (1u + 64u * MONAD_LAYER_SECT)
#define TICKS_PER_SEC 46875000u
#define SEC 512u
#define RDBUF (65536u + SEC)

#define MONAD_SC64_SCR 0x1FFF0000u
#define MONAD_SC64_DATA0 0x1FFF0004u
#define MONAD_SC64_DATA1 0x1FFF0008u
#define MONAD_SC64_KEY 0x1FFF0010u
#define MONAD_SC64_KEY_UNLOCK_1 0x5F554E4Cu
#define MONAD_SC64_KEY_UNLOCK_2 0x4F434B5Fu
#define MONAD_SC64_CONFIG_SET 'C'
#define MONAD_SC64_CFG_ROM_WRITE_ENABLE 1u
#define MONAD_SC64_CMD_BUSY (1u << 31)
#define MONAD_SC64_CMD_ERROR (1u << 30)

static uint8_t g_rd[RDBUF] __attribute__((aligned(16)));
static uint32_t g_sd_reads, g_sd_bytes, g_sd_ticks;
static uint32_t g_rom_write_previous;
static bool g_rom_write_enabled;

/* PI writes to cartridge SDRAM are protected by SC64 until ROM_WRITE_ENABLE is set. */
static bool sc64_rom_write_set(bool enabled, uint32_t *previous)
{
    io_write(MONAD_SC64_KEY, 0u);
    io_write(MONAD_SC64_KEY, MONAD_SC64_KEY_UNLOCK_1);
    io_write(MONAD_SC64_KEY, MONAD_SC64_KEY_UNLOCK_2);
    io_write(MONAD_SC64_DATA0, MONAD_SC64_CFG_ROM_WRITE_ENABLE);
    io_write(MONAD_SC64_DATA1, enabled ? 1u : 0u);
    io_write(MONAD_SC64_SCR, MONAD_SC64_CONFIG_SET);

    uint32_t start = get_ticks();
    uint32_t status;
    do {
        status = io_read(MONAD_SC64_SCR);
        if (!(status & MONAD_SC64_CMD_BUSY)) break;
        sc64aux_poll();
    } while ((uint32_t)(get_ticks() - start) < TICKS_PER_SEC / 4u);
    if (status & (MONAD_SC64_CMD_BUSY | MONAD_SC64_CMD_ERROR)) return false;
    if (previous) *previous = io_read(MONAD_SC64_DATA1) & 1u;
    return true;
}

/* Read len bytes at byte offset off of the bank via sector reads. */
static int sd_rd(void *user, uint64_t off, void *dst, uint32_t len)
{
    (void)user;
    uint8_t *out = dst;
    while (len) {
        uint32_t lba = MONAD_BANK_LBA + (uint32_t)(off / SEC);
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

static MonadCtx g_ctx __attribute__((aligned(16)));

#if MONAD_WINDOW == 0
static int kv_rd(void *u, uint64_t off, void *dst, uint32_t len)
{
    (void)u;
    dma_read(dst, MONAD_KV_BASE + (uint32_t)off, len);
    return 0;
}
static int kv_wr(void *u, uint64_t off, const void *src, uint32_t len)
{
    (void)u;
    data_cache_hit_writeback((void *)src, len);
    dma_write(src, MONAD_KV_BASE + (uint32_t)off, len);
    dma_wait();
    return 0;
}
/* SDRAM write/readback self-test at the top of the KV region (PI write enable + addressing). */
static bool kv_selftest(void)
{
    uint32_t *a = (uint32_t *)g_ctx.kvbuf, *b = a + 1024;
    uint64_t off = (uint64_t)MONAD_KV_BYTES - 4096u;
    uint64_t kv_end = (uint64_t)MONAD_KV_BASE + MONAD_KV_BYTES;
    uint64_t cart_end = (uint64_t)MONAD_SDRAM_BASE + cart_size;
    uint64_t usable_end = cart_end < MONAD_SDRAM_USB_BASE ? cart_end : MONAD_SDRAM_USB_BASE;
    uint32_t probe = MONAD_KV_BASE + (uint32_t)off;
    bool layout_ok = MONAD_KV_BASE >= MONAD_SDRAM_BASE + MONAD_ROM_KEEP_BYTES &&
                     kv_end <= usable_end && cart_end <= MONAD_SDRAM_USB_BASE;
    debugf("T64BENCH,MONAD_SDRAM_LAYOUT,cart_base=0x%08lx,cart_bytes=%lu,rom_keepout_base=0x%08lx,rom_keepout_bytes=%lu,kv_base=0x%08lx,kv_bytes=%lu,kv_end=0x%08lx,usb_stage_base=0x%08lx,usb_stage_bytes=%lu,probe_base=0x%08lx,probe_bytes=4096\n",
           (unsigned long)MONAD_SDRAM_BASE, (unsigned long)cart_size,
           (unsigned long)MONAD_SDRAM_BASE, (unsigned long)MONAD_ROM_KEEP_BYTES,
           (unsigned long)MONAD_KV_BASE, (unsigned long)MONAD_KV_BYTES,
           (unsigned long)kv_end, (unsigned long)MONAD_SDRAM_USB_BASE,
           (unsigned long)MONAD_SDRAM_USB_BYTES, (unsigned long)probe);
    if (!layout_ok) {
        debugf("T64BENCH,MONAD_SDRAM_SELFTEST,pass=0,reason=layout\n");
        return false;
    }
    for (int i = 0; i < 1024; ++i) a[i] = 0x9e3779b9u * (uint32_t)(i + 1);
    kv_wr(NULL, off, a, 4096);
    memset(b, 0, 4096);
    data_cache_hit_writeback_invalidate(b, 4096);
    kv_rd(NULL, off, b, 4096);
    data_cache_hit_invalidate(b, 4096);
    bool pass = memcmp(a, b, 4096) == 0;
    debugf("T64BENCH,MONAD_SDRAM_SELFTEST,probe_base=0x%08lx,probe_bytes=4096,write_enable=1,readback=%s\n",
           (unsigned long)probe, pass ? "pass" : "fail");
    return pass;
}
#endif

typedef struct {
    uint32_t magic, run_id, window, gen, next_pos, tok, n_ids, cache_crc;
    uint16_t ids[MONAD_NNEW];
    uint8_t pad[SEC - 32 - 2 * MONAD_NNEW - 4];
    uint32_t hdr_crc;
} state_hdr_t;
_Static_assert(sizeof(state_hdr_t) == SEC, "state header must be one sector");
#define STATE_MAGIC 0x4D4E4443u
static state_hdr_t g_hdr __attribute__((aligned(16)));
static state_hdr_t g_hdr2 __attribute__((aligned(16)));

#if MONAD_WINDOW == 0
/* KV state = positions [0,npos) of each layer, streamed SDRAM <-> SD through kvbuf. */
static bool kv_state(bool save, uint32_t lba, uint32_t npos, uint32_t *crc)
{
    uint8_t *p = (uint8_t *)g_ctx.kvbuf;
    uint32_t bytes = npos * MONAD_REC_BYTES, nsec = bytes / SEC;
    for (uint32_t l = 0; l < 64; ++l) {
        uint64_t so = (uint64_t)l * MONAD_MAXPOS * MONAD_REC_BYTES;
        uint32_t sd = lba + 1 + l * MONAD_LAYER_SECT;
        if (!nsec) continue;
        if (save) {
            kv_rd(NULL, so, p, bytes);
            *crc = monad_crc(*crc, p, bytes);
            data_cache_hit_writeback(p, bytes);
            for (uint32_t i = 0; i < nsec; i += 128) {
                uint32_t k = nsec - i < 128 ? nsec - i : 128;
                if (cart_card_wr_dram(p + (size_t)i * SEC, sd + i, k) != 0) return false;
            }
        } else {
            for (uint32_t i = 0; i < nsec; i += 128) {
                uint32_t k = nsec - i < 128 ? nsec - i : 128;
                data_cache_hit_invalidate(p + (size_t)i * SEC, k * SEC);
                if (cart_card_rd_dram(p + (size_t)i * SEC, sd + i, k) != 0) return false;
                data_cache_hit_invalidate(p + (size_t)i * SEC, k * SEC);
            }
            *crc = monad_crc(*crc, p, bytes);
            kv_wr(NULL, so, p, bytes);
        }
    }
    return true;
}
#else
static uint32_t cache_crc(size_t bytes) { return monad_crc(0, g_ctx.cache, bytes); }
static bool kv_state(bool save, uint32_t lba, uint32_t npos, uint32_t *crc)
{
    (void)npos;
    uint8_t *p = (uint8_t *)g_ctx.cache;
    size_t cache_bytes = (size_t)MONAD_WINDOW * 64 * 2 * 256 * sizeof(float);
    uint32_t nsec = (uint32_t)(cache_bytes / SEC);
    for (uint32_t i = 0; i < nsec; i += 128) {
        uint32_t k = nsec - i < 128 ? nsec - i : 128;
        if (save) {
            data_cache_hit_writeback(p + (size_t)i * SEC, k * SEC);
            if (cart_card_wr_dram(p + (size_t)i * SEC, lba + 1 + i, k) != 0) return false;
        } else {
            data_cache_hit_invalidate(p + (size_t)i * SEC, k * SEC);
            if (cart_card_rd_dram(p + (size_t)i * SEC, lba + 1 + i, k) != 0) return false;
            data_cache_hit_invalidate(p + (size_t)i * SEC, k * SEC);
        }
    }
    if (!save) *crc = cache_crc(cache_bytes);
    else *crc = cache_crc(cache_bytes);
    return true;
}
#endif

static bool state_save(uint32_t slot, uint32_t gen, int next_pos, int tok,
                       int n_ids, const uint16_t *ids)
{
    uint32_t lba = MONAD_STATE_LBA + slot * MONAD_STATE_SLOT_SECT, crc = 0;
    if (!kv_state(true, lba, (uint32_t)next_pos, &crc)) return false;
    memset(&g_hdr, 0, sizeof g_hdr);
    g_hdr.magic = STATE_MAGIC; g_hdr.run_id = MONAD_RUN_ID; g_hdr.window = MONAD_WINDOW;
    g_hdr.gen = gen; g_hdr.next_pos = (uint32_t)next_pos; g_hdr.tok = (uint32_t)tok;
    g_hdr.n_ids = (uint32_t)n_ids; g_hdr.cache_crc = crc;
    for (int i = 0; i < n_ids; ++i) g_hdr.ids[i] = ids[i];
    g_hdr.hdr_crc = monad_crc(0, &g_hdr, SEC - 4);
    data_cache_hit_writeback(&g_hdr, SEC);
    return cart_card_wr_dram(&g_hdr, lba, 1) == 0;
}

/* Returns the validated slot's header in g_hdr (KV restored) or false. */
static bool state_load(void)
{
    bool have = false;
    uint32_t best_slot = 0;
    for (uint32_t slot = 0; slot < 2; ++slot) {
        uint32_t lba = MONAD_STATE_LBA + slot * MONAD_STATE_SLOT_SECT;
        data_cache_hit_invalidate(&g_hdr2, SEC);
        if (cart_card_rd_dram(&g_hdr2, lba, 1) != 0) continue;
        data_cache_hit_invalidate(&g_hdr2, SEC);
        if (g_hdr2.magic != STATE_MAGIC || g_hdr2.run_id != MONAD_RUN_ID ||
            g_hdr2.window != MONAD_WINDOW || g_hdr2.next_pos > MONAD_MAXPOS ||
            g_hdr2.hdr_crc != monad_crc(0, &g_hdr2, SEC - 4)) continue;
        if (!have || g_hdr2.gen > g_hdr.gen) { g_hdr = g_hdr2; have = true; best_slot = slot; }
    }
    if (!have) return false;
    uint32_t crc = 0;
    if (!kv_state(false, MONAD_STATE_LBA + best_slot * MONAD_STATE_SLOT_SECT, g_hdr.next_pos, &crc)) return false;
    return crc == g_hdr.cache_crc;
}

static int run(void)
{
    if (cart_init() != 0 || cart_type != CART_SC) {
        debugf("STATUS,cart_init,failed\n");
        return 0;
    }
    if (cart_card_init() != 0) {
        debugf("STATUS,sd_card_init,failed\n");
        return 0;
    }
    if (!sc64_rom_write_set(true, &g_rom_write_previous)) {
        debugf("STATUS,sdram_write_enable,failed\n");
        return 0;
    }
    g_rom_write_enabled = true;
    C1_WRITE_FCR31(C1_FCR31() | C1_FCR31_FS); /* VR4300 has no denormals; host bf() flushes BF16 denormals */
    g_ctx.rd = sd_rd; g_ctx.user = NULL; g_ctx.window = MONAD_WINDOW;
#if MONAD_WINDOW == 0
    size_t cache_bytes = (size_t)MONAD_MAXPOS * 2 * 256 * sizeof(float); /* one layer's KV working set */
    g_ctx.kvbuf = memalign(64, cache_bytes);
    if (!g_ctx.kvbuf) { debugf("STATUS,kvbuf_alloc,failed,bytes=%lu\n", (unsigned long)cache_bytes); return 0; }
    g_ctx.kv_rd = kv_rd; g_ctx.kv_wr = kv_wr;
    if (!kv_selftest()) {
        debugf("STATUS,sdram_kv_selftest,failed,cart_size=%lu\n", (unsigned long)cart_size);
        return 0;
    }
#else
    size_t cache_bytes = (size_t)MONAD_WINDOW * 64 * 2 * 256 * sizeof(float);
    g_ctx.cache = memalign(64, cache_bytes);
    if (!g_ctx.cache) { debugf("STATUS,cache_alloc,failed,bytes=%lu\n", (unsigned long)cache_bytes); return 0; }
#endif
    debugf("T64BENCH,MONAD_BEGIN,bank_lba=%lu,window=%d,n_prompt=%d,n_new=%d,bank_bytes=%lu\n",
           (unsigned long)MONAD_BANK_LBA, MONAD_WINDOW, MONAD_NPROMPT, MONAD_NNEW,
           (unsigned long)monad_bank_bytes());
    float h[256];
    uint16_t ids[MONAD_NNEW];
    int tok = monad_prompt[0], id = 0, pos = 0, n_ids = 0;
    uint32_t gen = 0;
    if (state_load()) {
        pos = (int)g_hdr.next_pos; tok = (int)g_hdr.tok; n_ids = (int)g_hdr.n_ids; gen = g_hdr.gen;
        for (int i = 0; i < n_ids; ++i) ids[i] = g_hdr.ids[i];
        debugf("T64BENCH,MONAD_RESUME,pos=%d,n_ids=%d,gen=%lu\n", pos, n_ids, (unsigned long)gen);
    } else {
        debugf("T64BENCH,MONAD_FRESH,1\n");
    }
    uint64_t run_ticks = 0;
    int steps = 0;
    for (; pos < MONAD_NPROMPT + MONAD_NNEW - 1; ++pos) {
        if (pos < MONAD_NPROMPT) tok = monad_prompt[pos];
        uint32_t t0 = get_ticks();
        if (monad_step(&g_ctx, tok, pos, h)) {
            debugf("T64BENCH,MONAD_FAIL,pos=%d,sd_reads=%lu\n", pos, (unsigned long)g_sd_reads);
            return 0;
        }
        uint32_t t1 = get_ticks();
        run_ticks += (uint32_t)(t1 - t0);
        ++steps;
        if (pos >= MONAD_NPROMPT - 1) {
            if (monad_argmax(&g_ctx, h, &id)) { debugf("T64BENCH,MONAD_FAIL,argmax,pos=%d\n", pos); return 0; }
            debugf("T64BENCH,MONAD_TOKEN,n=%d,id=%d,hidden_crc=%08lx,step_ticks=%lu\n",
                   pos - MONAD_NPROMPT + 1, id, (unsigned long)monad_crc(0, h, sizeof h),
                   (unsigned long)(t1 - t0));
            ids[n_ids++] = (uint16_t)id;
            tok = id;
        } else {
            debugf("T64BENCH,MONAD_PREFILL,pos=%d,hidden_crc=%08lx,step_ticks=%lu,sd_ticks=%lu\n",
                   pos, (unsigned long)monad_crc(0, h, sizeof h), (unsigned long)(t1 - t0), (unsigned long)g_sd_ticks);
        }
        bool last = pos + 1 >= MONAD_NPROMPT + MONAD_NNEW - 1;
        bool over = run_ticks > (uint64_t)MONAD_BUDGET_SEC * TICKS_PER_SEC;
        if (!last && (over || steps == 1 || steps % MONAD_CKPT_EVERY == 0)) {
            ++gen;
            if (!state_save(gen & 1u, gen, pos + 1, tok, n_ids, ids)) {
                debugf("T64BENCH,MONAD_FAIL,state_save,gen=%lu\n", (unsigned long)gen);
                return 0;
            }
            debugf("T64BENCH,MONAD_CHECKPOINT,gen=%lu,next_pos=%d,n_ids=%d\n", (unsigned long)gen, pos + 1, n_ids);
            if (over) return 2;
        }
    }
    debugf("T64BENCH,MONAD_DONE,1,sd_reads=%lu,sd_bytes=%lu\n",
           (unsigned long)g_sd_reads, (unsigned long)g_sd_bytes);
    return 1;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("monad_fp32_rom", T64_BUILD_SHA);
    if (!debug_init_usblog()) return 1;
    int rc = run();
    if (g_rom_write_enabled) {
        if (!sc64_rom_write_set(g_rom_write_previous != 0, NULL)) {
            debugf("STATUS,sdram_write_restore,failed\n");
            rc = 0;
        }
        g_rom_write_enabled = false;
    }
    debugf("T64BENCH,MONAD_EXIT,%d\n", rc);
    return rc == 1 ? 0 : (rc == 2 ? 0 : 1);
}
