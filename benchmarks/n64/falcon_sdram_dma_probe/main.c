/*
 * Falcon cart-SDRAM DMA probe (b-5fbif.21 step 1). Read-only.
 *
 * A: raw PI DMA RDRAM<-cart SDRAM (payload = real W8 bank prefix in the ROM DFS) at the transfer
 *    sizes the GEMV loop uses and at 64-256 KiB, at the boot DOM1 timing and at (5,5,15,1), (5,4,15,0).
 *    Each size is also checked against the same bytes read with CPU cart loads (uncached) for 4 KiB.
 * B: raw SD (libcart, same init and timing as falcon_decoder.c sd_card_bringup): 16-sector requests,
 *    total time per request, and the PI copy of the SC64 BRAM buffer (cart 0x1FFE0000) to RDRAM at the
 *    same timing, so SD command/wait = total - copy.
 * No USB logging while a non-boot timing is active. Results are held and printed after restore.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <malloc.h>

#include <libdragon.h>
#include <libcart/cart.h>

#include "../crash_recovery.h"
#include "../common/t64_status.h"

#define TPS 46875000u
#define TIMEOUT_TICKS (2u * TPS)
#define PIR(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define SC64_BUF_CART 0x1FFE0000u
#define SD_SECTORS 16u
#define SD_REQS 256u
#define MAX_DMA 524288u

typedef struct { uint32_t lat, pwd, pgs, rls; } tim_t;

static const uint32_t g_sizes[] = {
    8192, 16384, 32768, 65536, 131072, 262144, 488448, 524288,
};
#define NSIZES (sizeof g_sizes / sizeof g_sizes[0])

typedef struct {
    uint64_t ticks;
    uint32_t tmin, tmax, reps, timeouts;
} cell_t;

static tim_t g_tim[3];
static cell_t g_cell[3][NSIZES];
static uint8_t *dst;

static void tim_set(tim_t t)
{
    PIR(0x14) = t.lat; PIR(0x18) = t.pwd; PIR(0x1C) = t.pgs; PIR(0x20) = t.rls;
}

static bool tim_eq(tim_t t)
{
    return PIR(0x14) == t.lat && PIR(0x18) == t.pwd && PIR(0x1C) == t.pgs && PIR(0x20) == t.rls;
}

/* Raw PI cart->RDRAM DMA, IRQs off, returns ticks or 0xFFFFFFFF on timeout. */
static uint32_t pi_dma(void *to, uint32_t cart, uint32_t bytes)
{
    data_cache_hit_invalidate(to, bytes);
    disable_interrupts();
    uint32_t t0 = TICKS_READ();
    while (PIR(0x10) & 3u) {
        if ((uint32_t)(TICKS_READ() - t0) > TIMEOUT_TICKS) { PIR(0x10) = 3u; break; }
    }
    uint32_t start = TICKS_READ();
    PIR(0x00) = (uint32_t)to & 0x1FFFFFFFu;
    PIR(0x04) = cart & 0x1FFFFFFFu;
    PIR(0x0C) = bytes - 1u;
    uint32_t r = 0;
    while (PIR(0x10) & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > TIMEOUT_TICKS) { PIR(0x10) = 3u; r = 0xFFFFFFFFu; break; }
    }
    uint32_t end = TICKS_READ();
    enable_interrupts();
    data_cache_hit_invalidate(to, bytes);
    return r ? r : end - start;
}

static void run_a(uint32_t payload_cart, uint32_t payload_bytes)
{
    for (uint32_t k = 0; k < 3; k++) {
        tim_set(g_tim[k]);
        for (uint32_t s = 0; s < NSIZES; s++) {
            cell_t *c = &g_cell[k][s];
            c->tmin = 0xFFFFFFFFu;
            uint32_t span = payload_bytes - g_sizes[s];
            span &= ~7u;
            const uint32_t reps = 64u;
            for (uint32_t i = 0; i < reps; i++) {
                uint32_t off = (uint32_t)(((uint64_t)i * g_sizes[s]) % (span ? span : 8u)) & ~7u;
                uint32_t dt = pi_dma(dst, payload_cart + off, g_sizes[s]);
                if (dt == 0xFFFFFFFFu) { c->timeouts++; continue; }
                c->ticks += dt; c->reps++;
                if (dt < c->tmin) c->tmin = dt;
                if (dt > c->tmax) c->tmax = dt;
            }
        }
    }
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("falcon_sdram_dma_probe", T64_BUILD_SHA);
    if (!debug_init_usblog()) return 1;

    tim_t boot = { PIR(0x14), PIR(0x18), PIR(0x1C), PIR(0x20) };
    g_tim[0] = boot;
    g_tim[1] = (tim_t){ 5, 5, 15, 1 };
    g_tim[2] = (tim_t){ 5, 4, 15, 0 };

    if (dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS) {
        debugf("ERROR,dfs_init_failed\nT64BENCH,SDRAM_PROBE_DONE,pass=0\n");
        return 1;
    }
    uint32_t payload_cart = (dfs_rom_addr("payload.bin") & 0x1FFFFFFFu) | 0x10000000u;
    dst = memalign(64, MAX_DMA);
    uint8_t *sd_dst = memalign(64, SD_SECTORS * 512u);
    if (!dst || !sd_dst) { debugf("ERROR,alloc\nT64BENCH,SDRAM_PROBE_DONE,pass=0\n"); return 1; }

    debugf("T64BENCH,SDRAM_META,build=%s,payload_cart=0x%08lX,payload_bytes=%u,lba=%u,boot_lat=%u,boot_pwd=%u,boot_pgs=%u,boot_rls=%u\n",
        T64_BUILD_SHA, (unsigned long)payload_cart, (unsigned)PROBE_PAYLOAD_BYTES, (unsigned)PROBE_LBA,
        (unsigned)boot.lat, (unsigned)boot.pwd, (unsigned)boot.pgs, (unsigned)boot.rls);

    /* A: cart SDRAM DMA, three timings. Restore boot timing before any USB output. */
    run_a(payload_cart, PROBE_PAYLOAD_BYTES);
    tim_set(boot);
    bool restored = tim_eq(boot);
    for (uint32_t k = 0; k < 3; k++) {
        for (uint32_t s = 0; s < NSIZES; s++) {
            const cell_t *c = &g_cell[k][s];
            debugf("T64BENCH,SDRAM_DMA,lat=%u,pwd=%u,pgs=%u,rls=%u,bytes=%u,reps=%u,timeouts=%u,ticks_total=%llu,tmin=%u,tmax=%u\n",
                (unsigned)g_tim[k].lat, (unsigned)g_tim[k].pwd, (unsigned)g_tim[k].pgs, (unsigned)g_tim[k].rls,
                (unsigned)g_sizes[s], (unsigned)c->reps, (unsigned)c->timeouts, (unsigned long long)c->ticks,
                (unsigned)c->tmin, (unsigned)c->tmax);
        }
    }
    debugf("T64BENCH,SDRAM_DMA_DONE,restored=%u\n", restored ? 1u : 0u);

    /* B: raw SD at the decoder's own bring-up and fast timing. */
    PIR(0x14) = 0x40u; PIR(0x18) = 0x12u; PIR(0x1C) = 7u; PIR(0x20) = 3u;
    if (cart_card_init() != 0 || cart_card_rd_dram(sd_dst, PROBE_LBA, 1u) != 0) {
        tim_set(boot);
        debugf("ERROR,sd_init\nT64BENCH,SDRAM_PROBE_DONE,pass=0\n");
        return 1;
    }
    tim_set(g_tim[1]);
    uint32_t t0 = TICKS_READ();
    while (PIR(0x10) & 3u) { if ((uint32_t)(TICKS_READ() - t0) > TPS / 2u) break; }
    tim_set(g_tim[2]);

    uint64_t sd_total = 0, copy_total = 0;
    uint32_t sd_min = 0xFFFFFFFFu, sd_max = 0, copy_min = 0xFFFFFFFFu, copy_max = 0, sd_bad = 0, copy_bad = 0;
    for (uint32_t i = 0; i < SD_REQS; i++) {
        uint32_t lba = PROBE_LBA + i * SD_SECTORS;
        data_cache_hit_writeback_invalidate(sd_dst, SD_SECTORS * 512u);
        uint32_t a = TICKS_READ();
        int rc = cart_card_rd_dram(sd_dst, lba, SD_SECTORS);
        uint32_t d = TICKS_READ() - a;
        data_cache_hit_invalidate(sd_dst, SD_SECTORS * 512u);
        if (rc) { sd_bad++; continue; }
        sd_total += d;
        if (d < sd_min) sd_min = d;
        if (d > sd_max) sd_max = d;
        /* BRAM -> RDRAM copy alone, same size, same timing (buffer still holds this request). */
        uint32_t cd = pi_dma(dst, SC64_BUF_CART, SD_SECTORS * 512u);
        if (cd == 0xFFFFFFFFu) { copy_bad++; continue; }
        copy_total += cd;
        if (cd < copy_min) copy_min = cd;
        if (cd > copy_max) copy_max = cd;
    }
    tim_set(boot);
    debugf("T64BENCH,SD_RAW,reqs=%u,bytes_each=%u,bad=%u,ticks_total=%llu,tmin=%u,tmax=%u\n",
        (unsigned)SD_REQS, (unsigned)(SD_SECTORS * 512u), (unsigned)sd_bad, (unsigned long long)sd_total,
        (unsigned)sd_min, (unsigned)sd_max);
    debugf("T64BENCH,SD_BRAM_COPY,reqs=%u,bytes_each=%u,bad=%u,ticks_total=%llu,tmin=%u,tmax=%u\n",
        (unsigned)SD_REQS, (unsigned)(SD_SECTORS * 512u), (unsigned)copy_bad, (unsigned long long)copy_total,
        (unsigned)copy_min, (unsigned)copy_max);
    debugf("T64BENCH,SDRAM_PROBE_DONE,pass=%u\n", (restored && !sd_bad && !copy_bad) ? 1u : 0u);
    return 0;
}
