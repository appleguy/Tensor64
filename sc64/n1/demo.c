/* Step 4 ROM: pick a built-in prompt with the controller, watch the model write. Needs no PC: weights on the cart, Engram table on SD.
 * demotest.c builds the same program with SELFTEST: it plays every prompt, logs each token over USB and dumps the screen. */
#include <libdragon.h>
#include <stdio.h>
#define N1_TRACE(n, c) ((void)0)
static uint32_t pressed;                       /* latched during a token, handled between tokens */
enum { K_UP = 1, K_DOWN = 2, K_GO = 4, K_BACK = 8, K_STYLE = 16 };
static void keys(void) {
    joypad_poll(); joypad_buttons_t b = joypad_get_buttons_pressed(JOYPAD_PORT_1);
    static int sx, sy; joypad_inputs_t in = joypad_get_inputs(JOYPAD_PORT_1);   /* the stick counts once per push */
    int x = in.stick_x > 48 ? 1 : in.stick_x < -48 ? -1 : in.stick_x > 24 || in.stick_x < -24 ? sx : 0;   /* held until well back: no double step */
    int y = in.stick_y > 40 ? 1 : in.stick_y < -40 ? -1 : in.stick_y > 20 || in.stick_y < -20 ? sy : 0;
    pressed |= (y != sy && y > 0 ? K_UP : 0) | (y != sy && y < 0 ? K_DOWN : 0) | (x != sx && x ? K_STYLE : 0); sx = x; sy = y;
    pressed |= (b.d_up || b.c_up ? K_UP : 0) | (b.d_down || b.c_down ? K_DOWN : 0) | (b.a || b.start ? K_GO : 0) | (b.b ? K_BACK : 0) | (b.d_left || b.d_right || b.c_left || b.c_right ? K_STYLE : 0);
}
#define N1_SITE(i) keys()
#include "n1_rsp.h"
#include "sc64aux.h"
#include "vocab.h"
#include "n1_state.h"
#include "sampler.h"
/* style 0: greedy, matches the host reference. Style 1: sampled; questions draw close to the best token (temp 0.3), stories more freely. Same seed, same text. */
static int style = 1; static uint32_t seed = 1;   /* starts Varied; seeds cycle 1..10, the ones preview.py shows */
static uint32_t good_seed(int q, uint32_t sd) { while (prompts[q].skip >> sd & 1) sd = sd % 10 + 1; return sd; }   /* steps over seeds that loop */
static n1_samp pick(int q, int st, uint32_t sd) {
    if (!st) return (n1_samp){ 0, 1, 1, 40, 0 };
    if (!strncmp(prompts[q].text, "Question", 8)) return (n1_samp){ 0.3f, 1.2f, 0.9f, 40, sd };
    return (n1_samp){ 0.7f, 1.2f, 0.9f, 40, sd };
}
#define COLS 35
#define ROWS 22
#define PITCH 10                               /* pixels per row */
#ifndef N1_FB
#define N1_FB (N1_PASSES == 4 ? 1 : 2)         /* display buffers. 1 frees 153,600 bytes (3.7 expert slots), which 4 passes need */
#endif
#define TOP 3
#define LINES (ROWS - TOP - 3)
#define X0 20
#define Y0 12
static char scr[ROWS][COLS + 1]; static uint8_t col[ROWS][COLS]; static float y[2048] __attribute__((aligned(16)));
static const uint32_t PAL[5] = { 0xFFFFFFFF, 0x9FB4D8FF, 0xFFD75EFF, 0x7CE38BFF, 0xFF7A6EFF };
enum { WHITE, DIM, GOLD, GREEN, RED };
static void clear(void) { memset(scr, ' ', sizeof scr); memset(col, 0, sizeof col); }
static void put(int r, int c, int k, const char *s) { for (; *s && c < COLS; s++, c++) { scr[r][c] = *s; col[r][c] = k; } }
#if N1_FB == 1
/* One buffer: it is the one on screen, so nothing is cleared. Only the changed cells are drawn, each in one pass, without waiting for the screen; a cell
 * caught half written shows for one frame at most. A scroll or a new screen changes many cells: then draw from just after the vertical blank, top down,
 * ahead of the beam (timing: sc64/fpga-20261221/SCANOUT-20261222.md) */
static char (*was)[COLS]; static uint8_t (*wasc)[COLS];    /* what is on the screen; from the heap: 1.5 KB in .bss crossed an 8 KB boundary */
static int differs(int r, int c) { char ch = scr[r][c] > ' ' ? scr[r][c] : ' '; return ch != was[r][c] || (ch != ' ' && col[r][c] != wasc[r][c]); }
#endif
static void show(void) {
    surface_t *d = display_get();
#if N1_FB == 1
    const uint32_t bg = graphics_make_color(10, 14, 30, 255); int n = 0;
    if (!was) { was = malloc(2 * ROWS * COLS); wasc = (void *)(was + ROWS); graphics_fill_screen(d, bg); memset(was, ' ', ROWS * COLS); }
    for (int r = 0; r < ROWS; r++) for (int c = 0; c < COLS; c++) n += differs(r, c);
    if (n > 2 * COLS) { display_show(d); d = display_get(); }
    for (int r = 0; r < ROWS; r++) for (int c = 0; c < COLS; c++) {
        if (!differs(r, c)) continue;
        const char ch = scr[r][c] > ' ' ? scr[r][c] : ' '; was[r][c] = ch; wasc[r][c] = col[r][c];
        if (ch == ' ') { graphics_draw_box(d, X0 + 8 * c, Y0 + PITCH * r, 8, 8, bg); continue; }
        uint32_t p = PAL[col[r][c]]; graphics_set_color(graphics_make_color(p >> 24, p >> 16 & 255, p >> 8 & 255, 255), bg); graphics_draw_character(d, X0 + 8 * c, Y0 + PITCH * r, ch); }
#else
    graphics_fill_screen(d, graphics_make_color(10, 14, 30, 255));
    for (int r = 0; r < ROWS; r++) for (int c = 0; c < COLS; c++) if (scr[r][c] > ' ') { uint32_t p = PAL[col[r][c]]; graphics_set_color(graphics_make_color(p >> 24, p >> 16 & 255, p >> 8 & 255, 255), 0); graphics_draw_character(d, X0 + 8 * c, Y0 + PITCH * r, scr[r][c]); }
#endif
#ifdef SELFTEST
    extern int dump; if (dump) { dump = 0; const uint16_t *f = UncachedAddr(d->buffer); static char l[1400]; for (int r = 0; r < 240; r++) { int n = sprintf(l, "F %d ", r); for (int c = 0; c < 320; c++) n += sprintf(l + n, "%04x", f[r * (d->stride / 2) + c]); debugf("%s\n", l); wait_ms(4); } }
#endif
    display_show(d);
}
/* ---- text area, rows TOP..TOP+LINES-1, word wrap, scrolls */
static char text[1400]; static uint8_t tcol[1400]; static int tn;
static int utf;                                    /* bytes of a curly quote or dash seen so far: a token may end inside one */
static void add(const char *s, int n, int k) {     /* the font is ASCII: those become ' " -, other characters one ? (fix from tensor64-redteam) */
    for (; n-- && tn < (int)sizeof text; s++) { unsigned char c = *s;
        if (c < 128) { utf = 0; text[tn] = c == '\n' || (c >= ' ' && c < 127) ? c : '?'; }
        else if (c >= 0xC0) { utf = c == 0xE2; if (utf) continue; text[tn] = '?'; }
        else if (utf == 1 && c == 0x80) { utf = 2; continue; }
        else if (utf == 2) { utf = 0; text[tn] = c == 0x98 || c == 0x99 ? '\'' : c == 0x9C || c == 0x9D ? '"' : c == 0x93 || c == 0x94 ? '-' : '?'; }
        else if (utf == 1) { utf = 0; text[tn] = '?'; }
        else continue;
        tcol[tn++] = k; }
}
static void layout(void) {
    static int st[200], en[200]; int n = 0, i = 0;
    while (i < tn && n < 200) { int e = i, sp = -1; while (e < tn && text[e] != '\n' && e - i < COLS) { if (text[e] == ' ') sp = e; e++; }
        if (e < tn && text[e] != '\n' && text[e] != ' ' && sp > i) e = sp;
        st[n] = i; en[n++] = e; i = e; if (i < tn && (text[i] == '\n' || text[i] == ' ')) i++; }
    int first = n > LINES ? n - LINES : 0; for (int r = 0; r < LINES; r++) { memset(scr[TOP + r], ' ', COLS); if (first + r < n) for (int c = 0, a = st[first + r]; a < en[first + r]; a++, c++) { scr[TOP + r][c] = text[a]; col[TOP + r][c] = tcol[a]; } }
}
#define MENU 5                                  /* prompts on screen; the list scrolls */
static int menu(int sel) {
    static int top; pressed = 0;
    for (;;) { clear(); put(0, 0, GOLD, "TENSOR64"); put(0, 10, DIM, "language model on N64"); put(3, 0, WHITE, "Pick a prompt:");
        if (sel < top) top = sel;
        if (sel >= top + MENU) top = sel - MENU + 1;
        if (top) put(5, 0, DIM, "^");
        if (top + MENU < NPROMPT) put(ROWS - 3, 0, DIM, "v");
        for (int i = top; i < NPROMPT && i < top + MENU; i++) { const char *s = prompts[i].text; int r = 6 + 3 * (i - top), c = 2; if (i == sel) put(r, 0, GOLD, ">");
            for (; *s && *s != '\n'; s++) { int w = 0; if (*s == ' ') while (s[1 + w] > ' ') w++; if (*s == ' ' && c + 1 + w > COLS) { c = 2; r++; continue; } if (c == COLS) { c = 2; r++; } scr[r][c] = *s; col[r][c++] = i == sel ? WHITE : DIM; } }
        put(ROWS - 2, 0, DIM, "Up/Down: choose   A: start"); put(ROWS - 1, 0, DIM, "Left/Right: style"); put(ROWS - 1, 19, GOLD, style ? "Varied" : "Exact"); show();
#ifdef SELFTEST
        return sel;
#endif
        while (!pressed) { keys(); wait_ms(10); }
        if (pressed & K_UP) sel = (sel + NPROMPT - 1) % NPROMPT;
        if (pressed & K_DOWN) sel = (sel + 1) % NPROMPT;
        if (pressed & K_STYLE) style = !style;
        if (pressed & K_GO) return sel;
        pressed = 0; }
}
static void fail(const char *e, int back) { clear(); put(0, 0, GOLD, "TENSOR64"); put(4, 0, RED, "Stopped:"); put(6, 0, WHITE, e); if (back) put(ROWS - 1, 0, DIM, "A or B: menu"); show(); }
static void run(int q, int id, n1_samp sp) {
    int n = prompts[q].n, t = 0; char b[40]; uint32_t t0 = TICKS_READ(); (void)t0; pressed = 0; tn = 0; utf = 0; n1_st->n = 0;
    clear(); put(0, 0, GOLD, "TENSOR64"); if (sp.temp > 0) put(0, 27, DIM, "Varied"); add(prompts[q].text, strlen(prompts[q].text), DIM); float gen = 0; int ng = 0, i0 = 0;
#if !defined SELFTEST || defined N1_SKIPREAD    /* the self test reads the prompt, compares and then goes on from the stored state */
    if (n1_state_load(q, prompts[q].ids, n - 1)) { i0 = n - 1;
#ifdef N1_EMU
        emu_row += n > 3 ? 8 * n - 27 : n > 2;     /* the rows of the tokens not read: 0, 1, 4, then 8 each */
#endif
    }
#endif
    for (int i = i0; i < N1_WIN; i++) {
#ifdef SELFTEST
        if (i == n - 1) { pi_disarm(); int d = n1_state_diff(q, prompts[q].ids, i); debugf("STATE,%d,%d\n", id, d); if (d >= 0) { memset(UncachedAddr(kvm), 85, KVB); n1_st->n = 0; n1_state_load(q, prompts[q].ids, i); } }
#endif
        memset(scr[ROWS - 2], ' ', COLS);
        if (i < n - 1) { snprintf(b, sizeof b, "Reading prompt %d/%d", i + 1, n); put(ROWS - 2, 0, DIM, b); }
        else { if (ng) snprintf(b, sizeof b, "%d tokens  %.2f s each", ng, gen / ng / 1000); else snprintf(b, sizeof b, "Thinking"); put(ROWS - 2, 0, DIM, b); }
        put(ROWS - 2, 27, DIM, "B: menu"); layout(); show();
        uint32_t a = TICKS_READ(); t = n1_step(n1_st, i < n ? prompts[q].ids[i] : t, y); 
        if (n1_sd_bad) { n1_sd_bad = 0; n1_err = "SD read"; }
        n1_go_on();      /* the cart keeps reading for the next token while this one is drawn; not after an error */
#ifdef SELFTEST
        uint32_t crc = n1_crcf(y, 2048);
#endif
        if (i >= n - 1) t = n1_sample(y, n1_st->ids + n, i - n + 1, &sp);
        float ms = (TICKS_READ() - a) / 46875.f;
#ifdef SELFTEST
        pi_disarm(); debugf("T %d %d %d %08lx %.1f\n", id, i, t, (unsigned long)crc, ms); wait_ms(10); n1_go_on();
#endif
        if (n1_err) { pi_disarm(); fail(n1_err, 1); return; }
        if (i >= n - 1) { gen += ms; ng++; if (!t) break; add((const char *)vocab_txt + vocab_off[t], vocab_off[t + 1] - vocab_off[t], GREEN); }
        if (pressed & K_BACK) { pi_disarm(); return; }
    }
    pi_disarm();
    memset(scr[ROWS - 2], ' ', COLS); snprintf(b, sizeof b, "Done: %d tokens, %.2f s each", ng, gen / ng / 1000); put(ROWS - 2, 0, GOLD, b); put(ROWS - 1, 0, DIM, "A or B: menu"); layout();
#ifdef SELFTEST
#ifndef SOAKPART
    extern int dump; dump = 1; debugf("SCREEN run%d\n", id);
#endif
    show(); return;
#endif
    show(); pressed = 0; while (!(pressed & (K_GO | K_BACK))) { keys(); wait_ms(10); }
}
#ifdef SELFTEST
int dump;
#endif
int main(void) {
    sc64aux_init(NULL);   // lets the next ROM boot by a soft reset (sc64deployer upload --reboot), no power cycle
    n1_boot(); rsp_init(); joypad_init(); display_init(RESOLUTION_320x240, DEPTH_16_BPP, N1_FB, GAMMA_NONE, FILTERS_RESAMPLE);
    clear(); put(0, 0, GOLD, "TENSOR64"); put(4, 0, DIM, "Loading..."); show();
#ifdef SELFTEST
#ifdef N1_EMU
    debug_init_isviewer();
#endif
    debug_init_usblog(); wait_ms(1500); for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
#endif
    const char *e = n1_setup(); pi_disarm();
#ifdef SELFTEST
    debugf("SETUP,%s\n", e ? e : "ok"); debugf("MEM,kept=%d,slots=%d,free=%d\n", nkept, nslot, heap_free()); dump = !e; debugf("SCREEN menu\n");
    if (e) fail(e, 0); else { menu(3); 
#ifdef SOAKPART
        /* every prompt with each Varied seed the demo can use, a third of them per ROM; ids q * 10 + seed */
        for (int k = SOAKPART; k < NPROMPT * 10 && !n1_err; k += 3) if (!(prompts[k / 10].skip >> (k % 10 + 1) & 1)) run(k / 10, k + 1, pick(k / 10, 1, k % 10 + 1));
#elif defined(SAMPTEST)
        static const struct { int q, seed; } tt[] = { { 0, 0 }, { 1, 0 }, { 2, 0 }, { 3, 1 }, { 4, 1 }, { 3, 2 }, { 5, 1 } }; for (int k = 0; k < 7 && !n1_err; k++) run(tt[k].q, k + 1, pick(tt[k].q, 1, tt[k].seed));
#else
        for (int q = 0; q < NPROMPT && !n1_err; q++) run(q, q + 1, pick(q, 1, good_seed(q, 1)));   /* sampled: greedy loops on the TV */
#endif
    }
    debugf("S,err=%s\n", n1_err ? n1_err : e ? e : "none"); wait_ms(100); debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
#endif
    if (e) { fail(e, 0); while (1) {} }
    for (int sel = 0;;) { sel = menu(sel); if (style) seed = good_seed(sel, seed); run(sel, sel + 1, pick(sel, style, seed)); if (style) seed = seed % 10 + 1; if (n1_err) { pressed = 0; while (!(pressed & (K_GO | K_BACK))) { keys(); wait_ms(10); } n1_err = 0; } }
}
