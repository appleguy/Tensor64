/*
 * Monad 57M FP32-math decode on the N64: published BF16 weights streamed from
 * the SC64 MicroSD (read-only), sliding-window KV in RDRAM. Per generated token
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

#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../monad57m/fp32_monad.h"
#include "prompt.h"

#ifndef MONAD_BANK_LBA
#define MONAD_BANK_LBA 9600000u
#endif
#ifndef MONAD_WINDOW
#define MONAD_WINDOW 32
#endif
#ifndef MONAD_NNEW
#define MONAD_NNEW 128
#endif
#define TICKS_PER_SEC 46875000u
#define SEC 512u
#define RDBUF (65536u + SEC)

static uint8_t g_rd[RDBUF] __attribute__((aligned(16)));
static uint32_t g_sd_reads, g_sd_bytes;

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
        if (cart_card_rd_dram(g_rd, lba, nsec) != 0) return 1;
        data_cache_hit_invalidate(g_rd, nsec * SEC);
        uint32_t avail = nsec * SEC - skip;
        uint32_t n = len < avail ? len : avail;
        memcpy(out, g_rd + skip, n);
        out += n; off += n; len -= n;
        ++g_sd_reads; g_sd_bytes += nsec * SEC;
    }
    return 0;
}

static MonadCtx g_ctx;

static bool run(void)
{
    if (cart_init() != 0 || cart_type != CART_SC) {
        debugf("STATUS,cart_init,failed\n");
        return false;
    }
    if (cart_card_init() != 0) {
        debugf("STATUS,sd_card_init,failed\n");
        return false;
    }
    size_t cache_bytes = (size_t)MONAD_WINDOW * 64 * 2 * 256 * sizeof(float);
    g_ctx.rd = sd_rd; g_ctx.user = NULL; g_ctx.window = MONAD_WINDOW;
    g_ctx.cache = malloc(cache_bytes);
    if (!g_ctx.cache) { debugf("STATUS,cache_alloc,failed,bytes=%lu\n", (unsigned long)cache_bytes); return false; }
    debugf("T64BENCH,MONAD_BEGIN,bank_lba=%lu,window=%d,n_prompt=%d,n_new=%d,bank_bytes=%lu\n",
           (unsigned long)MONAD_BANK_LBA, MONAD_WINDOW, MONAD_NPROMPT, MONAD_NNEW,
           (unsigned long)monad_bank_bytes());
    float h[256];
    int tok = monad_prompt[0], id = 0;
    for (int pos = 0; pos < MONAD_NPROMPT + MONAD_NNEW - 1; ++pos) {
        if (pos < MONAD_NPROMPT) tok = monad_prompt[pos];
        uint32_t t0 = get_ticks();
        if (monad_step(&g_ctx, tok, pos, h)) {
            debugf("T64BENCH,MONAD_FAIL,pos=%d,sd_reads=%lu\n", pos, (unsigned long)g_sd_reads);
            return false;
        }
        uint32_t t1 = get_ticks();
        if (pos >= MONAD_NPROMPT - 1) {
            if (monad_argmax(&g_ctx, h, &id)) { debugf("T64BENCH,MONAD_FAIL,argmax,pos=%d\n", pos); return false; }
            debugf("T64BENCH,MONAD_TOKEN,n=%d,id=%d,hidden_crc=%08lx,step_ticks=%lu\n",
                   pos - MONAD_NPROMPT + 1, id, (unsigned long)monad_crc(0, h, sizeof h),
                   (unsigned long)(t1 - t0));
            tok = id;
        } else {
            debugf("T64BENCH,MONAD_PREFILL,pos=%d,hidden_crc=%08lx,step_ticks=%lu\n",
                   pos, (unsigned long)monad_crc(0, h, sizeof h), (unsigned long)(t1 - t0));
        }
    }
    debugf("T64BENCH,MONAD_DONE,1,sd_reads=%lu,sd_bytes=%lu\n",
           (unsigned long)g_sd_reads, (unsigned long)g_sd_bytes);
    return true;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("monad_fp32_rom", T64_BUILD_SHA);
    if (!debug_init_usblog()) return 1;
    bool ok = run();
    debugf("T64BENCH,MONAD_EXIT,%d\n", ok ? 1 : 0);
    return ok ? 0 : 1;
}
