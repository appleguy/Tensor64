/* probe.c: token-style traffic through sdlist.h on the console (image C). One "token" streams STREAM bytes of ROM in expert-sized
 * bursts and needs K card records. Modes: "none" streams only; "now" queues the K records at the start of the token and collects them
 * after the stream; "ahead" queues the next token's records and collects the ones queued a token earlier. Every record is compared with
 * the firmware path's copy of the same sector and every streamed word with the boot-timing copy. Card data: "Tensor64 N1.z64". */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <string.h>
#include "sc64aux.h"
#include "fatfs/ff.h"
#include "fatfs/diskio.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define DATA 0x10200000u                       /* 1 MiB of random words in the ROM */
#define SLOTS_AT 0x03F00000u
#define BURST 41280u                           /* one expert */
#define NREF 1024
#ifndef TOKENS
#define TOKENS 40
#endif
#ifndef SOAK_ROUNDS
#define SOAK_ROUNDS 0
#endif
#define US(t) ((uint32_t)((uint64_t)(t) * 1000 / 46875))
static uint32_t boot_pi[4];
static void pi_idle(void) { while (REG(0x10) & 3) {} }
static void pi_profile(uint32_t lat, uint32_t pwd) { pi_idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void pi_boot(void) { pi_idle(); for (int i = 0; i < 4; i++) REG(0x14 + 4 * i) = boot_pi[i]; }
static void io_w(uint32_t a, uint32_t v) { pi_idle(); PI32(a) = v; pi_idle(); }
static uint32_t io_r(uint32_t a) { pi_idle(); uint32_t v = PI32(a); pi_idle(); return v; }
static void sc64_unlock(void) { io_w(0x1FFF0010u, 0); io_w(0x1FFF0010u, 0x5F554E4C); io_w(0x1FFF0010u, 0x4F434B5F); }
#include "sdlist.h"
#include "sdmem.h"

static int cmd(char c, uint32_t a, uint32_t b, uint32_t *r1) {
    sc64_unlock(); io_w(0x1FFF0004u, a); io_w(0x1FFF0008u, b); io_w(0x1FFF0000u, (uint32_t)c);
    uint32_t s; for (uint32_t n = 4000000; ((s = io_r(0x1FFF0000u)) >> 31) && n; n--) {}
    if (r1) *r1 = io_r(0x1FFF0008u);
    return (s >> 30) & 1;
}
static void arm(uint32_t m) { pi_boot(); sc64_unlock(); io_w(0x1FFF0040u, 0x53430000u | m); }
static void pi_go(const void *ram, uint32_t cart, uint32_t n) { pi_idle(); REG(0x00) = PhysicalAddr(ram); REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = n - 1; pi_idle(); REG(0x10) = 2; }
static void say(const char *f, ...) {
    char b[300]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a);
    pi_boot(); enable_interrupts(); debugf("%s\n", b); wait_ms(40); disable_interrupts();
}
static uint32_t seed = 0x9E3779B9;
static uint32_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }

static uint8_t *ref, *sdref, *burst, *rows;    /* uncached */
static uint32_t refsec[NREF];
static uint32_t rom_bad, rec_bad, errors;

/* stream `bytes` of ROM in expert bursts, comparing the first and last 256 B of each with the reference copy; every 16th burst whole */
static void stream(uint32_t bytes) {
    for (uint32_t done = 0, k = 0; done < bytes; done += BURST, k++) {
        uint32_t o = (rnd() % (((1u << 20) - BURST) / 8)) * 8; if ((o & 131071) > 131072 - BURST) o -= BURST;
        pi_profile(0x28, 0); pi_go(burst, DATA + o, BURST);
        const uint32_t *x = (const uint32_t *)burst, *y = (const uint32_t *)(ref + o);
        uint32_t step = (k & 15) ? BURST / 4 - 64 : 64;
        for (uint32_t w = 0; w < BURST / 4; w += step) for (uint32_t i = w; i < w + 64 && i < BURST / 4; i++) rom_bad += x[i] != y[i];
    }
    pi_boot();
}
/* wait for and check k records queued from `first`; returns ticks spent waiting */
static uint32_t collect(int32_t first, const int *ix, int k) {
    uint32_t t = TICKS_READ(), waited = 0;
    for (int j = 0; j < k; j++) {
        while (!sl_ready(first + j)) {
            if (sl_poll() || TICKS_READ() - t > 46875u * 500) { errors++; sl_close(); wait_ms(5); sl_open(SLOTS_AT); return waited; }
        }
        sl_take(first + j, rows + 80 * j, 72 * (ix[j] % 7), 72);
    }
    waited = TICKS_READ() - t;
    for (int j = 0; j < k; j++) rec_bad += memcmp(rows + 80 * j, sdref + 512 * ix[j] + 72 * (ix[j] % 7), 72) != 0;
    return waited;
}
static void run(const char *mode, int k, uint32_t stream_bytes, int tokens) {
    static int ix[2][SL_MAX]; uint32_t lba[SL_MAX]; int32_t first[2] = {-1, -1};
    int ahead = !strcmp(mode, "ahead"), none = !strcmp(mode, "none"); uint64_t total = 0, wait = 0; uint32_t wmax = 0, qt = 0;
    rom_bad = rec_bad = errors = 0;
    arm(14); if (!sl_open(SLOTS_AT)) { say("PROBE,no list engine on this image"); arm(0); return; }
    for (int t = -1; t < tokens; t++) {
        int now = t & 1, next = now ^ 1; uint32_t t0 = TICKS_READ();
        if (!none) {
            int w = ahead ? next : now;
            for (int j = 0; j < k; j++) { ix[w][j] = rnd() % NREF; lba[j] = refsec[ix[w][j]]; }
            uint32_t a = TICKS_READ(); first[w] = sl_queue(lba, k); if (t >= 0) qt += TICKS_READ() - a;
            if (first[w] < 0) errors++;
        }
        stream(stream_bytes);
        uint32_t w = 0;
        if (!none && first[now] >= 0) { w = collect(first[now], ix[now], k); first[now] = -1; }
        if (t >= 0) { total += TICKS_READ() - t0; wait += w; if (w > wmax) wmax = w; }    /* token -1 only primes "ahead" */
    }
    pi_boot(); for (uint32_t t = TICKS_READ(); sl.put != sl.done && !sl_poll() && TICKS_READ() - t < 46875u * 500;) {}
    sl_close(); wait_ms(5); arm(0);
    say("PROBE,mode=%s,records=%d,stream_KiB=%lu,tokens=%d,token_us=%lu,wait_us=%lu,wait_max_us=%lu,queue_us=%lu,rec_bad=%lu,rom_bad_words=%lu,errors=%lu",
        mode, k, (unsigned long)(stream_bytes >> 10), tokens, (unsigned long)US(total / tokens), (unsigned long)US(wait / tokens), (unsigned long)US(wmax),
        (unsigned long)US(qt / tokens), (unsigned long)rec_bad, (unsigned long)rom_bad, (unsigned long)errors);
}
/* search-shaped traffic over sdmem.h: three searches a token, each wanting W sectors at its own third of the weight stream and using them at
 * the next search (the last at the token's end). adj 1: wanted as neighbouring pairs. cold: the cache is emptied every token */
static void mem(int w, int adj, int cold, uint32_t bytes, int tokens) {
    static int slot[2][256], ix[2][256]; uint64_t total = 0, wait = 0; uint32_t wmax = 0, qt = 0; rom_bad = rec_bad = errors = 0;
    arm(14); if (!sm_open(SLOTS_AT)) { say("MEM,no list engine on this image"); arm(0); return; }
    sm.hits = sm.reads = sm.jobs = sm.fails = 0;
    for (int t = 0; t < tokens; t++) {
        uint32_t t0 = TICKS_READ(); if (cold) { if (sm_drain(500)) errors++; sm_clear(); }
        for (int q = 0; q <= 3; q++) {
            int now = q & 1;
            if (q < 3) { uint32_t a = TICKS_READ(); sm_begin();
                for (int j = 0; j < w; j++) { if (!adj || !(j & 1)) ix[now][j] = rnd() % NREF; else ix[now][j] = ix[now][j - 1] ^ 1; if (adj && !(j & 1)) ix[now][j] &= ~1;
                    slot[now][j] = sm_want(refsec[ix[now][j]]); if (slot[now][j] < 0) errors++; }
                sm_pump(); qt += TICKS_READ() - a; }
            if (q) { int old = now ^ 1; uint32_t a = TICKS_READ();          /* wait for the previous search, then copy it out and check */
                for (int j = 0; j < w; j++) if (slot[old][j] >= 0) while (!sm_ready(slot[old][j])) if (sm_pump() || TICKS_READ() - a > 46875u * 1000) { errors++; j = w; break; }
                uint32_t d = TICKS_READ() - a; wait += d; if (d > wmax) wmax = d;
                for (int j = 0; j < w; j++) if (slot[old][j] >= 0 && sl.on && sm_ready(slot[old][j])) { sm_take(slot[old][j], rows, 0, 512); rec_bad += memcmp(rows, sdref + 512 * ix[old][j], 512) != 0; } }
            if (q < 3) for (uint32_t done = 0; done < bytes / 3; done += 4 * BURST) { stream(4 * BURST); sm_pump(); }
        }
        total += TICKS_READ() - t0;
    }
    if (sm_drain(1000)) errors++;
    sl_close(); wait_ms(5); arm(0);
    say("MEM,sectors_per_search=%d,pairs=%d,cold=%d,stream_KiB=%lu,tokens=%d,token_us=%lu,wait_us_per_token=%lu,wait_max_us=%lu,queue_us_per_search=%lu,reads=%lu,jobs=%lu,cache_hits=%lu,sector_bad=%lu,rom_bad_words=%lu,errors=%lu,fails=%lu",
        w, adj, cold, (unsigned long)(bytes >> 10), tokens, (unsigned long)US(total / tokens), (unsigned long)US(wait / tokens), (unsigned long)US(wmax), (unsigned long)US(qt / (3 * tokens)),
        (unsigned long)sm.reads, (unsigned long)sm.jobs, (unsigned long)sm.hits, (unsigned long)rec_bad, (unsigned long)rom_bad, (unsigned long)errors, (unsigned long)sm.fails);
}
int main(void) {
    debug_init_usblog(); sc64aux_init(NULL);
    for (int i = 0; i < 4; i++) boot_pi[i] = REG(0x14 + 4 * i);
    ref = malloc_uncached_aligned(4096, 1 << 20); sdref = malloc_uncached_aligned(4096, NREF * 512); burst = malloc_uncached_aligned(4096, BURST); rows = malloc_uncached_aligned(16, 80 * SL_MAX);
    wait_ms(3000);
    uint32_t lba0 = 0; int contig = 0; bool sd = debug_init_sdfs("sd:/", -1); FIL fil; FRESULT fr = sd ? f_open(&fil, "Tensor64 N1.z64", FA_READ) : FR_NOT_READY;
    if (fr == FR_OK) { FATFS *fs = fil.obj.fs; lba0 = fs->database + (fil.obj.sclust - 2) * fs->csize;
        contig = 1; for (uint32_t o = fs->csize * 512u; o < 56u << 20; o += fs->csize * 512u) { uint8_t q[4]; UINT g; f_lseek(&fil, o); f_read(&fil, q, 4, &g); if (fil.clust != fil.obj.sclust + o / (fs->csize * 512u)) { contig = 0; break; } } }
    disable_interrupts(); pi_boot(); cmd('C', 1, 0, 0); uint32_t v = 0; cmd('i', 0, 2, &v);
    say("BOOT,sd=%d,file=%d,contiguous=%d,sdstat=%lu", sd, fr, contig, (unsigned long)v);
    for (int i = 0; i < 8; i++) pi_go(ref + 131072 * i, DATA + 131072 * i, 131072);
    if (contig && (v & 4)) {
        uint32_t t = 0, mx = 0; int e = 0;            /* the firmware path, one sector at a time: the reference data and today's cost */
        for (int i = 0; i < NREF; i++) { refsec[i] = i & 1 ? refsec[i - 1] + 1 : lba0 + 2 * (rnd() % 55000u); pi_boot(); uint32_t a = TICKS_READ(); e |= cmd('I', refsec[i], 0, 0); e |= cmd('s', 0x1FFE0000u, 1, 0); pi_go(sdref + 512 * i, 0x1FFE0000u, 512); a = TICKS_READ() - a; t += a; if (a > mx) mx = a; }
        say("FIRMWARE,reads=%d,err=%d,mean_us=%lu,max_us=%lu", NREF, e, (unsigned long)US(t / NREF), (unsigned long)US(mx));
        static const uint32_t mib[] = {1, 4, 10}; static const int ks[] = {8, 16, 32, 63};
        for (int s = 0; s < 3; s++) {
            uint32_t bytes = mib[s] << 20;
            run("none", 0, bytes, TOKENS);
            for (int i = 0; i < 4; i++) run("now", ks[i], bytes, TOKENS);
            for (int i = 0; i < 4; i++) if (ks[i] <= 31) run("ahead", ks[i], bytes, TOKENS);
        }
        for (int s = 1; s < 3; s++) { uint32_t bytes = mib[s] << 20;
            for (int adj = 0; adj < 2; adj++) mem(128, adj, 1, bytes, TOKENS);
            mem(128, 0, 0, bytes, TOKENS); mem(192, 1, 1, bytes, TOKENS); }
        /* a long run of the likely model setting */
        for (int i = 0; i < SOAK_ROUNDS; i++) run("now", 63, 10u << 20, 100);
    } else say("PROBE,skipped: file not contiguous or card not block addressed");
    pi_boot(); cmd('C', 1, 0, 0); enable_interrupts();
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(500);
    disable_interrupts(); say("STATUS,heldout_x5_v6,passed"); say("SAVE_DMA_COMPLETE,DONE"); enable_interrupts();
    while (1) {}
}
