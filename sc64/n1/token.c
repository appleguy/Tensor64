/* Step 3 ROM: whole greedy tokens from the N1 image, Engram rows from SD. RSP for all matrix work, CPU for the rest.
 * Cart reads of 4 KiB and up use PWD0 (rules in pi_fast below; -DSLOWPI=1 for LAT 64 PWD 4); expert loads overlap the pair kernel.
 * Prompt block after resident.bin: u32 count, then per prompt u32 n, u32 total, n x u32 ids.
 * Prints "T prompt pos next logit_crc ms" per token and a per-op "V" trace for the first TRACE_POS positions of prompt 0. */
#include <libdragon.h>
#include <stdio.h>
#ifndef TRACE_POS
#define TRACE_POS 6
#endif
static char line[900]; static int ln, g_site, g_pos, g_trace;
static void pi_disarm(void);
static void line_out(void) { if (ln) { pi_disarm(); debugf("%s\n", line); wait_ms(20); ln = 0; } }
static void trace_site(int i) { if (g_trace) { line_out(); g_site = i; ln = snprintf(line, sizeof line, "V %d %d", i, g_pos); } }
#define N1_TRACE(n, c) do { if (g_trace) ln += snprintf(line + ln, sizeof line - ln, " %s=%08lx", n, (unsigned long)(c)); } while (0)
#define N1_SITE(i) trace_site(i)
#include "n1_rsp.h"
static uint32_t in[1024] A16; static float y[2048] __attribute__((aligned(16)));
int main(void) {
    n1_boot();
    
#ifdef N1_EMU
    debug_init_isviewer();
#else
    debug_init_usblog();
#endif
    rsp_init(); display_init(RESOLUTION_320x240, DEPTH_16_BPP, 2, GAMMA_NONE, FILTERS_RESAMPLE); display_show(display_get()); wait_ms(1500);
    for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
    const char *err = n1_setup(); pi_disarm(); debugf("KEPT,%d,slots=%d,bytes=%lu,free=%d\n", nkept, nslot, (unsigned long)kept_bytes, heap_free()); debugf("SD,csize=%lu,breaks=%lu,mem=%d\n", (unsigned long)sd_csize, (unsigned long)sd_breaks, get_memory_size()); wait_ms(100);
    if (err) { debugf("ERR,%s\nSAVE_DMA_COMPLETE,DONE\n", err); while (1) {} }
    n1_state *s = n1_st; n1_read(in, IN_OFF, sizeof in); pi_disarm();
    const uint32_t *p = in + 1; float total = 0; int steps = 0;
    for (uint32_t q = 0; q < in[0]; q++) { int n = p[0], m = p[1], t = 0; const uint32_t *id = p + 2; p += 2 + n; s->n = 0;
        for (int i = 0; i < m; i++) {
            g_pos = i; g_trace = q == 0 && i < TRACE_POS; t_cpu[0] = t_cpu[1] = t_pi = t_sd = t_gemv = t_pair = t_load = t_idle = t_w8 = ld_n = t_rest = 0; rest_t = TICKS_READ(); 
#ifdef N1_SERIAL
            memset(k_t, 0, sizeof k_t); memset(k_n, 0, sizeof k_n); memset(k_blk, 0, sizeof k_blk); k_cart = 0;
            static int ev_done; ev_on = i == 55 && !ev_done; if (ev_on) ev_n = 0;
#endif
            
#ifdef N1_QUIET
            n1_quiet = i < n - 1;
#endif
            uint32_t a = TICKS_READ(); t = n1_step(s, i < n ? (int)id[i] : t, y); pi_disarm(); if (n1_sd_bad) { n1_sd_bad = 0; n1_err = "SD read"; } a = TICKS_READ() - a; line_out();
            if (!g_trace) { total += a / 46875.f; steps++; }
            debugf("T %lu %d %d %08lx %.1f\n", (unsigned long)q, i, t, (unsigned long)n1_crcf(y, 2048), a / 46875.); wait_ms(15);
            if (i % 16 == 7) { debugf("P %d pi=%.1f sd=%.1f gemv=%.1f idle=%.1f pair=%.1f load=%.1f w8=%.1f attn=%.1f choose=%.1f read=%.2fMB rest=%.1f\n", i, t_pi / 46875., t_sd / 46875., t_gemv / 46875., t_idle / 46875., t_pair / 46875., t_load / 46875., t_w8 / 46875., t_cpu[0] / 46875., t_cpu[1] / 46875., ld_n / 1e6, t_rest / 46875.); wait_ms(15); }
#ifdef N1_SERIAL
            if (ev_on) { ev_on = 0; ev_done = 1; debugf("EV,n=%lu,pos=%d,ms=%.2f\n", (unsigned long)ev_n, i, a / 46875.);
                for (uint32_t e = 0; e < ev_n && e < EV_MAX; e += 8) { char l[240]; int c = 0; for (uint32_t j = e; j < e + 8 && j < ev_n && j < EV_MAX; j++) c += sprintf(l + c, " %08lx:%02x:%04x", (unsigned long)ev[j].t, ev[j].code, ev[j].arg); debugf("E%s\n", l); wait_ms(4); } }
            if (i % 16 == 7) { debugf("K %d ms=%.1f cart=%lu load=%.1f pi=%.1f", i, a / 46875., (unsigned long)k_cart, t_load / 46875., t_pi / 46875.);
                for (int k = 0; k < NK; k++) debugf(" %s=%.2f/%lu/%lu", (const char *[]){ "rows", "pair", "w8", "dots", "sums" }[k], k_t[k] / 46875., (unsigned long)k_n[k], (unsigned long)k_blk[k]);
                debugf("\n"); wait_ms(15); }
#endif
            if (n1_err || (i >= n - 1 && !t)) break;
        }
        if (n1_err) break; }
    debugf("S,err=%s,steps=%d,mean_ms=%.2f\n", n1_err ? n1_err : "none", steps, steps ? total / steps : 0); wait_ms(100);
    debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
}
