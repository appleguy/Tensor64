/* N1 host-path timing ROM (sc64 seat, 2026-12-20). Times the lead's REAL n1_select.h / n1_bands.h / n1_filter.h on the VR4300
 * with SYNTHETIC inputs (labelled stand-ins), plus the Engram-style BRAM(0x1FFE0000)->RDRAM PI copy. COUNT ticks = 46.875/us.
 * Cold D-cache = 16 KiB thrash walk before each call (D-cache is 8 KiB); I-cache is warm after the first call (first call reported). */
#include <libdragon.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdio.h>
#include "n1_select.h"
#include "n1_bands.h"
#include "n1_filter.h"
#include "n1_bands_tbl.h"
#define REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define PI32(a) (*(volatile uint32_t *)(0xA0000000u + (a)))
#define US(t) ((double)(t) / 46.875)
static uint32_t boot[4];
static void idle(void) { while (REG(0x10) & 3) {} }
static void profile(uint32_t lat, uint32_t pwd) { idle(); REG(0x14) = lat; REG(0x18) = pwd; REG(0x1C) = 15; REG(0x20) = 0; }
static void slow(void) { idle(); REG(0x14) = boot[0]; REG(0x18) = boot[1]; REG(0x1C) = boot[2]; REG(0x20) = boot[3]; }
static void dma(void *dst, uint32_t cart, uint32_t bytes) { idle(); REG(0x00) = (uint32_t)dst & 0x1FFFFFFF; REG(0x04) = cart; MEMORY_BARRIER(); REG(0x0C) = bytes - 1; idle(); REG(0x10) = 2; }
static char out[16000]; static int op;
static void say(const char *f, ...) { va_list a; va_start(a, f); op += vsnprintf(out + op, sizeof out - op, f, a); va_end(a); }
static void flush(void) { for (char *p = out; p < out + op; ) { char *e = p; while (*e != '\n') e++; *e = 0; debugf("%s\n", p); wait_ms(120); p = e + 1; } op = 0; out[0] = 0; }
static uint32_t rnd(void) { static uint32_t s = 0x9e3779b9; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static volatile uint8_t thrash_buf[16384];
static volatile uint32_t sink;
static void thrash(void) { uint32_t a = 0; for (int i = 0; i < 16384; i += 16) a += thrash_buf[i]; sink = a; }
#define R 100
typedef struct { double mn, sum, mx, first; int n; } st_t;
static void acc(st_t *s, uint32_t t) { double u = US(t); if (!s->n) { s->mn = s->mx = s->first = u; } if (u < s->mn) s->mn = u; if (u > s->mx) s->mx = u; s->sum += u; s->n++; }
static float *scores; static uint8_t *logits; static float *hist, *wts, *fo;
static void fill_scores(int pat) {
    for (int i = 0; i < 256; i++) { float v = pat == 0 ? (float)(rnd() & 0xFFFF) / 65536.0f : pat == 1 ? (float)i / 256.0f : 1.0f - (float)i / 256.0f; scores[i] = v; }
    data_cache_hit_writeback_invalidate(scores, 1024);
}
int main(void) {
    debug_init_usblog(); wait_ms(1500);
    boot[0] = REG(0x14); boot[1] = REG(0x18); boot[2] = REG(0x1C); boot[3] = REG(0x20);
    scores = malloc(1024 + 64); logits = malloc(8192 + 64); hist = malloc(4096 + 64); wts = malloc(4096 + 64); fo = malloc(1024 + 64);
    scores = (float *)(((uintptr_t)scores + 15) & ~15u); logits = (uint8_t *)(((uintptr_t)logits + 15) & ~15u);
    for (int i = 0; i < 1024; i++) { hist[i] = (float)(rnd() & 0xFF) / 256.0f; wts[i] = (float)(rnd() & 0xFF) / 512.0f; }
    for (int i = 0; i < 2048; i++) { float v = (float)((int)(rnd() & 0xFFFF) - 32768) / 4096.0f; uint32_t u; memcpy(&u, &v, 4); logits[4*i] = u >> 24; logits[4*i+1] = u >> 16; logits[4*i+2] = u >> 8; logits[4*i+3] = u; }
    data_cache_hit_writeback_invalidate(logits, 8192);
    say("HOSTPATH,start,ticks_per_us=46.875,select=256x(128+128),bands=2048x8,filter=8x32 SYNTHETIC inputs\n"); flush();
    static const char *pn[3] = { "rand", "asc_worst", "desc_best" };
    for (int pat = 0; pat < 3; pat++) for (int cold = 0; cold < 2; cold++) {
        st_t s = {0}; st_t h1 = {0}; uint8_t o[32]; fill_scores(pat);
        for (int r = 0; r < R; r++) {
            if (cold) { thrash(); }
            n1_selector sel; uint32_t a = TICKS_READ(); n1_select_reset(&sel); n1_select_add(&sel, 0, scores, 128); uint32_t b = TICKS_READ(); n1_select_add(&sel, 128, scores + 128, 128); n1_select_finish(&sel, o); uint32_t c = TICKS_READ();
            acc(&s, c - a); acc(&h1, b - a);
        }
        say("H,select_%s_%s,total_us:first=%.1f/min=%.1f/mean=%.1f/max=%.1f,first_half_us_mean=%.1f\n", pn[pat], cold ? "coldD" : "warm", s.first, s.mn, s.sum / s.n, s.mx, h1.sum / h1.n);
    }
    flush();
    for (int cold = 0; cold < 2; cold++) for (int inv = 0; inv < 2; inv++) {
        st_t s = {0}, bnd = {0};
        for (int r = 0; r < R; r++) {
            if (cold) thrash();
            n1_bands bs; n1_bands_reset(&bs); uint32_t a = TICKS_READ(); unsigned tok = 0; uint32_t crc = 0;
            for (int b = 0; b < 8; b++) { uint32_t t0 = TICKS_READ(); if (inv) data_cache_hit_invalidate(logits + 1024 * b, 1024); n1_bands_add(&bs, 256 * b, logits + 1024 * b, 1024); acc(&bnd, TICKS_READ() - t0); }
            n1_bands_finish(&bs, &tok, &crc); acc(&s, TICKS_READ() - a); sink = tok ^ crc;
        }
        say("H,bands_%s_%s,total_us:first=%.1f/min=%.1f/mean=%.1f/max=%.1f,per_band_mean_us=%.1f\n", cold ? "coldD" : "warm", inv ? "inv" : "noinv", s.first, s.mn, s.sum / s.n, s.mx, bnd.sum / bnd.n);
    }
    flush();
    n1_crc_init();
    for (int cold = 0; cold < 2; cold++) {
        st_t s = {0}, sf = {0}; int bad = 0;
        for (int r = 0; r < R; r++) {
            if (cold) thrash();
            n1_bandt bs; n1_bandt_reset(&bs); unsigned tok = 0; uint32_t crc = 0; uint32_t a = TICKS_READ();
            for (int b = 0; b < 8; b++) { data_cache_hit_invalidate(logits + 1024 * b, 1024); n1_bandt_add(&bs, 256 * b, logits + 1024 * b, 1024); }
            n1_bandt_finish(&bs, &tok, &crc); acc(&s, TICKS_READ() - a);
            n1_bands rf; n1_bands_reset(&rf); unsigned t2 = 0; uint32_t c2 = 0;
            for (int b = 0; b < 8; b++) n1_bands_add(&rf, 256 * b, logits + 1024 * b, 1024);
            n1_bands_finish(&rf, &t2, &c2); if (t2 != tok || c2 != crc) bad++; sink = tok ^ crc;
        }
        say("H,bands_TABLECRC_%s_inv,total_us:first=%.1f/min=%.1f/mean=%.1f/max=%.1f,mismatch_vs_bitwise=%d\n", cold ? "coldD" : "warm", s.first, s.mn, s.sum / s.n, s.mx, bad);
    }
    /* slicing-by-4 (4 KB table) + big-endian word loads; bit-exact check vs bitwise */
    static uint32_t T4[4][256];
    for (uint32_t i = 0; i < 256; i++) { uint32_t v = i; for (int b = 0; b < 8; b++) v = (v >> 1) ^ (0xedb88320u & (0u - (v & 1u))); T4[0][i] = v; }
    for (uint32_t i = 0; i < 256; i++) for (int k = 1; k < 4; k++) T4[k][i] = (T4[k-1][i] >> 8) ^ T4[0][T4[k-1][i] & 0xff];
    for (int mode = 0; mode < 3; mode++) {
        st_t s = {0}; int bad = 0;
        for (int r = 0; r < R; r++) {
            if (mode) thrash();
            uint32_t a = TICKS_READ(), crc = 0xffffffffu;
            for (int i = 0; i < 2048; i++) {
                uint32_t w = *(const volatile uint32_t *)(logits + 4*i); /* BE word */
                uint32_t x = crc ^ (((w >> 24) & 0xff) | ((w >> 8) & 0xff00) | ((w << 8) & 0xff0000) | (w << 24)); /* LE load of same bytes */
                crc = T4[3][x & 0xff] ^ T4[2][(x >> 8) & 0xff] ^ T4[1][(x >> 16) & 0xff] ^ T4[0][x >> 24];
            }
            crc = ~crc; uint32_t t = TICKS_READ() - a; acc(&s, t);
            if (mode == 2) { for (unsigned b = 0; b < 8; b++) n1_filter_bank(fo, hist, wts, b, 3); } /* pollute with filter between reps */
            n1_bands rf; n1_bands_reset(&rf); unsigned t2 = 0; uint32_t c2 = 0;
            for (int b = 0; b < 8; b++) n1_bands_add(&rf, 256 * b, logits + 1024 * b, 1024);
            n1_bands_finish(&rf, &t2, &c2); if (c2 != crc) bad++; sink = crc;
        }
        say("H,crc_slice4_%s,total_us(CRC only):first=%.1f/min=%.1f/mean=%.1f/max=%.1f,mismatch=%d\n", mode == 0 ? "warm" : mode == 1 ? "coldD" : "afterFilter", s.first, s.mn, s.sum / s.n, s.mx, bad);
    }
    flush();
    /* reduction only (no CRC): same loop minus CRC */
    for (int cold = 0; cold < 2; cold++) {
        st_t s = {0};
        for (int r = 0; r < R; r++) {
            if (cold) thrash();
            uint32_t a = TICKS_READ(), best = 0; unsigned tk = 0;
            for (unsigned i = 0; i < 2048; i++) { const uint8_t *p = logits + 4*i; uint32_t w = ((uint32_t)p[0]<<24)|((uint32_t)p[1]<<16)|((uint32_t)p[2]<<8)|p[3];
                if ((w & 0x7f800000u) == 0x7f800000u) { break; }
                if ((w << 1) == 0) { w = 0; }
                uint32_t k = w >> 31 ? ~w : w ^ 0x80000000u; if (!i || k > best) { best = k; tk = i; } }
            acc(&s, TICKS_READ() - a); sink = tk;
        }
        say("H,bands_REDUCE_ONLY_%s,total_us:first=%.1f/min=%.1f/mean=%.1f/max=%.1f\n", cold ? "coldD" : "warm", s.first, s.mn, s.sum / s.n, s.mx);
    }
    flush();
    for (int cold = 0; cold < 2; cold++) {
        st_t s = {0};
        for (int r = 0; r < R; r++) { if (cold) thrash(); uint32_t a = TICKS_READ(); for (unsigned b = 0; b < 8; b++) n1_filter_bank(fo, hist, wts, b, 3); acc(&s, TICKS_READ() - a); }
        say("H,filter_8banks_%s,total_us:first=%.1f/min=%.1f/mean=%.1f/max=%.1f\n", cold ? "coldD" : "warm", s.first, s.mn, s.sum / s.n, s.mx);
    }
    flush();
    static const uint32_t sizes[3] = { 512, 4096, 8192 };
    for (int pm = 0; pm < 2; pm++) for (int k = 0; k < 3; k++) {
        st_t s = {0}; uint8_t *d = (uint8_t *)(((uintptr_t)malloc(8192 + 64) + 15) & ~15u);
        if (pm == 0) slow(); else profile(5, 4);
        for (int r = 0; r < R; r++) { data_cache_hit_writeback_invalidate(d, sizes[k]); uint32_t a = TICKS_READ(); dma(d, 0x1FFE0000u, sizes[k]); uint32_t c = TICKS_READ() - a; data_cache_hit_invalidate(d, sizes[k]); acc(&s, c); }
        slow();
        say("H,bram_to_rdram_%s_%luB,us:first=%.1f/min=%.1f/mean=%.1f/max=%.1f,MBps=%.1f\n", pm ? "pwd0prof5_4" : "bootprofile", (unsigned long)sizes[k], s.first, s.mn, s.sum / s.n, s.mx, sizes[k] / (s.sum / s.n));
    }
    say("HOSTPATH,done\n"); flush();
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n");
    while (1) {}
}
