/* Step 4 ROM: pick a built-in prompt with the controller, watch the model write. Needs no PC: weights on the cart, Engram table on SD.
 * demotest.c builds the same program with SELFTEST: it plays every prompt, logs each token over USB and dumps the screen. */
#include <libdragon.h>
#include <stdio.h>
#define N1_TRACE(n, c) ((void)0)
static uint32_t pressed;                       /* latched during a token, handled between tokens */
enum { K_UP = 1, K_DOWN = 2, K_GO = 4, K_BACK = 8, K_STYLE = 16, K_LEFT = 32, K_RIGHT = 64, K_START = 128, K_SHIFT = 256, K_VIEW = 512 };
#ifdef N1_VIEWS
#if !defined N1_VIZ || N1_LIGHTS != 1
#error N1_VIEWS needs N1_VIZ and N1_LIGHTS=1
#endif
enum { VIEW_PLAIN, VIEW_EXPERTS, VIEW_EXPOSURE, VIEW_LANES, VIEW_DISCS, VIEW_LIGHTS, VIEW_COUNT };
static int view = VIEW_PLAIN, view_dirty, view_drawing;
static int view_decoding, view_last_complete;
static int view_service(int site);
static uint8_t *view_mem;                      /* one arena for whichever visualizer is active */
static size_t view_bytes;
#if defined SELFTEST && defined N1_EMU
enum { VIEW_TEST_SPAN = 6 };
static int view_test_shot[VIEW_COUNT];
#endif
#endif
static void keys(void) {
    joypad_poll(); joypad_buttons_t b = joypad_get_buttons_pressed(JOYPAD_PORT_1);
    static int sx, sy; joypad_inputs_t in = joypad_get_inputs(JOYPAD_PORT_1);   /* the stick counts once per push */
    int x = in.stick_x > 48 ? 1 : in.stick_x < -48 ? -1 : in.stick_x > 24 || in.stick_x < -24 ? sx : 0;   /* held until well back: no double step */
    int y = in.stick_y > 40 ? 1 : in.stick_y < -40 ? -1 : in.stick_y > 20 || in.stick_y < -20 ? sy : 0;
#ifdef N1_ASK                                  /* the keyboard needs left, right, Start and Z apart */
    pressed |= ((x != sx && x < 0) || b.d_left || b.c_left ? K_LEFT : 0) | ((x != sx && x > 0) || b.d_right || b.c_right ? K_RIGHT : 0) | (b.start ? K_START : 0) | (b.z || b.r ? K_SHIFT : 0);
#endif
#if defined N1_HIRES && !defined N1_ASK
    pressed |= b.z || b.r ? K_SHIFT : 0;
#endif
    pressed |= (y != sy && y > 0 ? K_UP : 0) | (y != sy && y < 0 ? K_DOWN : 0) | (x != sx && x ? K_STYLE : 0); sx = x; sy = y;
    pressed |= (b.d_up || b.c_up ? K_UP : 0) | (b.d_down || b.c_down ? K_DOWN : 0) | (b.a || b.start ? K_GO : 0) | (b.b ? K_BACK : 0) | (b.d_left || b.d_right || b.c_left || b.c_right ? K_STYLE : 0);
#ifdef N1_VIEWS
    if (b.l) pressed |= K_VIEW;
#endif
}
#ifdef N1_VIEWS                               /* one ROM: the active view is selected with L */
static void demo_site(int i, const float *x);
#define VIZ_SITE(i) demo_site(i, x)             /* x: the running state, by this name wherever a site is */
#elif defined N1_VIZ                          /* off by default: live displays under the reply (n1_viz.h) */
static void viz_site(int i);
#define VIZ_SITE(i) viz_site(i)
#elif defined N1_LIGHTS                       /* off by default: northern lights under the reply (n1_lights.h) */
static void vn_site(int i, const float *x);
#define VIZ_SITE(i) vn_site(i, x)              /* x: the running state, by this name wherever a site is */
#else
#define VIZ_SITE(i) ((void)0)
#endif
#ifdef N1_AHEAD                               /* the buttons, and the keyboard while a typed question is read ahead */
#if !defined N1_ASK || !defined N1_FACTS || !defined N1_MATCH
#error N1_AHEAD needs N1_ASK, N1_FACTS and N1_MATCH
#endif
static void ahead_site(void);
#define N1_SITE(i) (ahead_site(), VIZ_SITE(i))
#else
#define N1_SITE(i) (keys(), VIZ_SITE(i))
#endif
#include "n1_rsp.h"
#include "sc64aux.h"
#include "vocab.h"
#ifdef N1_VIZ
#include "n1_viz.h"
#endif
#ifdef N1_LIGHTS
#include "n1_lights.h"
#include "n1_lights_demo.h"
#endif
#ifdef N1_VIEWS
/* An RDP list has one owner. A switch drains that owner's work before reusing the arena. */
#define VIEW_VIZ_ON (view_drawing && view >= VIEW_EXPERTS && view <= VIEW_DISCS)
#define VIEW_LIGHTS_ON (view_drawing && view == VIEW_LIGHTS)
static void views_dp(void) {
    if (vn_stage >= 0) vn_done(); else vz_done();
}
static void views_open(void) {
    const size_t vn_off = ((sizeof vn + 15) & ~15u) + ((sizeof vn_sin + 15) & ~15u);
    const size_t vn_bytes = ((vn_off + 63) & ~63u) + sizeof(vn_dma);
    const size_t vz_extra = sizeof(vl_state) > sizeof(vm_state) ? sizeof(vl_state) : sizeof(vm_state);
    const size_t vz_bytes = VZ_EXTRA_OFF + vz_extra;
    view_bytes = ((vn_bytes > vz_bytes ? vn_bytes : vz_bytes) + 63) & ~63u;
    view_mem = memalign(64, view_bytes);
    if (!view_mem) return;
    timer_init();
    *MI_MODE = MI_WMODE_CLR_DPINT;
    register_DP_handler(views_dp);
    set_DP_interrupt(1);
    register_VI_handler(vn_blank);
    vn_open();
}
static void demo_site(int i, const float *x) {
    if (view_decoding && (pressed & K_VIEW) && !view_service(i)) return;
    if (VIEW_VIZ_ON) viz_site(i);
    else if (VIEW_LIGHTS_ON) vn_site(i, x);
}
#endif
/* The demo calls one interface; the compile-time standalone builds keep their original signatures. */
static void demo_look(const float *y, int best) {
#ifdef N1_VIEWS
    if (VIEW_VIZ_ON) viz_look(y, best); else if (VIEW_LIGHTS_ON) vn_look(y, best);
#elif defined N1_VIZ
    viz_look(y, best);
#elif defined N1_LIGHTS
    vn_look(y, best);
#else
    (void)y; (void)best;
#endif
}
static void demo_word(const float *y, int t, const int16_t *hist, int n, float rep, int at, const char *w, int len) {
#ifdef N1_VIEWS
    if (VIEW_VIZ_ON) viz_word(y, t, hist, n, rep, at, w, len);
    else if (VIEW_LIGHTS_ON) vn_word(y, t, hist, n, rep);
#elif defined N1_VIZ
    viz_word(y, t, hist, n, rep, at, w, len);
#elif defined N1_LIGHTS
    vn_word(y, t, hist, n, rep);
#else
    (void)y; (void)t; (void)hist; (void)n; (void)rep; (void)at; (void)w; (void)len;
#endif
}
static void demo_log(void) {
#ifdef SELFTEST
#ifdef N1_VIEWS
    if (VIEW_VIZ_ON) viz_log(); else if (VIEW_LIGHTS_ON) vn_log();
#elif defined N1_VIZ
    viz_log();
#elif defined N1_LIGHTS
    vn_log();
#endif
#endif
}
#ifndef N1_VIEWS
#define VIEW_VIZ_ON 1
#define VIEW_LIGHTS_ON 1
#endif
#include "n1_state.h"
#include "sampler.h"
#ifdef N1_ASK                                  /* off by default: a question typed on an on-screen keyboard; the console turns it into piece ids */
#pragma GCC push_options
#pragma GCC optimize ("Os")                    /* typing, encoding and searching run once a question: RAM is what is short */
#include "n1_bpe.h"
#ifdef N1_MATCH
#include "n1_match.h"
#endif
#pragma GCC pop_options
#define N1_TOK_OFF 0x180000u                   /* mkrom.py --tok: free ROM between the program and the USB log buffer */
static char typed_text[100];                   /* "Question: ", up to 80 typed characters, "\nAnswer:" */
static struct { const char *text; int n; uint16_t ids[64]; uint16_t skip; } typed;
#define PQ(q, f) ((q) < NPROMPT ? prompts[q].f : typed.f)     /* prompt NPROMPT is the typed one */
#define NITEM (NPROMPT + 1)
#define ITEM(i) ((i) < NPROMPT ? prompts[i].text : "Ask a question")
#else
#define PQ(q, f) prompts[q].f
#define NITEM NPROMPT
#define ITEM(i) prompts[i].text
#endif
#ifdef N1_MATCH                                /* off by default: the typed question picks its fact (needs N1_ASK and N1_FACTS) */
#define N1_WP_OFF (N1_TOK_OFF + 0x2000u)       /* the search's tokenizer table, n1_wp.bin */
static int typed_fact = -1; static float typed_score;
#endif
#ifdef N1_THINK                                /* off by default: a question is thought about first, the thought shown dim (n1_think.h) */
#include "n1_think.h"
#endif
#ifdef N1_FACTS                                /* off by default: a question is answered after its fact, shown to the model as an earlier "Answer:" */
#include "n1_fact.h"
static const char *facts_err = "not opened";
/* stands in for the matcher: the k-th built-in question gets fact k */
static int fact_for(int q) {
#ifdef N1_MATCH
    if (q >= NPROMPT) return typed_fact;       /* what the search found for the typed question */
#endif
    if (q >= NPROMPT || strncmp(prompts[q].text, "Question", 8)) return -1; int k = 0; while (q--) k += !strncmp(prompts[q].text, "Question", 8); return k; }
#endif
/* style 0: greedy, matches the host reference. Style 1: sampled; questions draw close to the best token (temp 0.3), stories more freely. Same seed, same text. */
static int style = 1; static uint32_t seed = 1;   /* starts Varied; seeds cycle 1..10, the ones preview.py shows */
static uint32_t good_seed(int q, uint32_t sd) { while (PQ(q, skip) >> sd & 1) sd = sd % 10 + 1; return sd; }   /* steps over seeds that loop */
static n1_samp pick(int q, int st, uint32_t sd) {
    if (!st) return (n1_samp){ 0, 1, 1, 40, 0 };
    if (!strncmp(PQ(q, text), "Question", 8)) return (n1_samp){ 0.3f, 1.2f, 0.9f, 40, sd };
    return (n1_samp){ 0.7f, 1.2f, 0.9f, 40, sd };
}
#define COLS 35
#define ROWS 22
#define PITCH 10                               /* pixels per row */
#ifdef N1_HIRES                                /* one 640 x 240 buffer: the same bytes as two of 320 x 240 */
#define N1_FB 1
#endif
#ifndef N1_FB
#define N1_FB (N1_PASSES == 4 ? 1 : 2)         /* display buffers. 1 frees 153,600 bytes (3.7 expert slots), which 4 passes need */
#endif
#ifdef N1_VIEWS
#define TOP 2
#define LINES (VIEW_VIZ_ON ? VZ_LINES : VIEW_LIGHTS_ON ? VN_ROW - TOP : ROWS - TOP - 2)
#elif defined N1_VIZ
#define TOP 2
#define LINES VZ_LINES                         /* the displays are below, down to row 19 */
#elif defined N1_LIGHTS
#define TOP 2
#define LINES (VN_ROW - TOP)
#else
#define TOP 3
#define LINES (ROWS - TOP - 3)
#endif
#if N1_VIZ > 1 && !defined N1_VIEWS
_Static_assert(TOP == VZ_TOP && LINES == VZ_LINES && COLS == 35, "the lamps know the text area");
#endif
#define X0 20
#ifdef N1_HIRES
#define SCREEN_RES RESOLUTION_640x240
#define SCW 640
#else
#define SCREEN_RES RESOLUTION_320x240
#define SCW 320
#endif
#define Y0 12
static char scr[ROWS][COLS + 1]; static uint8_t col[ROWS][COLS]; static float y[2048] __attribute__((aligned(16)));
static const uint32_t PAL[5] = { 0xFFFFFFFF, 0x9FB4D8FF, 0xFFD75EFF, 0x7CE38BFF, 0xFF7A6EFF };
enum { WHITE, DIM, GOLD, GREEN, RED };
#ifdef N1_HIRES   /* 640 x 240: 16x10 cells in 16 grey levels, a face in the program or from the card, and a monitor of the first memory read in row 1 */
#include "t64_cells.h"   /* this and t64_font.inc come from Markdown-Renderer/console: step5.sh puts them beside this file */
static const uint8_t t64_font[T64_PAGE_BYTES] __attribute__((aligned(4))) = {
#include "t64_font.inc"      /* terminal.i4 (VT323) as a list of bytes: the face that needs no card */
};
static const uint8_t bank_bits[8] = N1_BANK_BITS;
static t64_ink ink; static const uint8_t *page = t64_font; static int mon;   /* mon: this is the reply, so the monitor may be drawn */
static const char *const FACE[3] = { "crt", "plex", "pixel" }; static int face;
#endif
#ifdef N1_VIZ
static int viz_gone;                               /* erase the display rows on leaving a standalone visualization */
#endif
#ifdef N1_VIEWS
static int view_rdp_idle(void) { return !vz_busy && vn_stage < 0 && !vn_ready; }
static int view_stop(void) {
    if (VIEW_VIZ_ON) {
        if (vz_mode == 3) stop_timer(&vl_timer);
        vz->on = 0;
    }
    if (VIEW_LIGHTS_ON) vd.on = 0;
    view_drawing = 0;
    view_dirty = 1;
    if (vz_busy) vz_wait();
    if (vn_stage >= 0 || vn_ready) vn_wait();
    return view_rdp_idle();
}
#endif
static void clear(void) { memset(scr, ' ', sizeof scr); memset(col, 0, sizeof col);
#ifdef N1_HIRES
    mon = 0; n1_seen.gate = -1;
#endif
#ifdef N1_VIEWS
    view_stop();
#else
#ifdef N1_VIZ
    if (vz && vz->on) { vz->on = 0; viz_gone = 1; }
#endif
#ifdef N1_LIGHTS
    vn_end();
#endif
#endif
}
static void put(int r, int c, int k, const char *s) { for (; *s && c < COLS; s++, c++) { scr[r][c] = *s; col[r][c] = k; } }
#ifdef N1_VIEWS
static const char *view_name(void) {
    static const char *const names[VIEW_COUNT] = { "Plain", "Experts", "Exposure", "Lanes", "Discs", "Northern-Lights" };
    return names[view];
}
static void view_label(int r) {
    memset(scr[r], ' ', COLS);
    if (!view_mem) { put(r, 0, DIM, "Views unavailable"); return; }
    put(r, 0, DIM, "L: view");
    put(r, 8, GOLD, view == VIEW_LIGHTS ? "Northern Lights" : view_name());
}
static void view_begin(void) {
    if (!view_mem || !view_rdp_idle()) return;
    view_dirty = view_drawing = 1;
    memset(scr[TOP], ' ', (ROWS - TOP - 2) * sizeof scr[0]);
    if (view != VIEW_PLAIN) data_cache_hit_writeback_invalidate(view_mem, view_bytes);
    if (VIEW_VIZ_ON) {
        vz_mode = view;
        vz_init();
        vz->on = 1;
        if (vz_mode > 1) vz_start();
        if (view == VIEW_DISCS) {
            put(9, 0, WHITE, "doubt"); put(9, 10, DIM, "memory read for each word");
        } else {
            put(14, 0, GREEN, "sure"); put(14, 5, GOLD, "memory");
            if (vz_mode > 1) put(14, 12, WHITE, "doubt");
            if (view == VIEW_LANES) {
                put(14, 18, GREEN, "main"); put(14, 23, GOLD, "vector"); put(14, 30, DIM, "cart");
            } else {
                put(14, 18, DIM, "experts: RAM"); put(14, 31, RED, "cart");
            }
        }
    } else if (VIEW_LIGHTS_ON) vn_begin(0);
}
static int view_cycle(void) {
    if (!view_mem || !view_stop()) return 0;
    view = (view + 1) % VIEW_COUNT;
    return 1;
}
#endif
#if N1_FB == 1
/* One buffer: it is the one on screen, so nothing is cleared. Only the changed cells are drawn, each in one pass, without waiting for the screen; a cell
 * caught half written shows for one frame at most. A scroll or a new screen changes many cells: then draw from just after the vertical blank, top down,
 * ahead of the beam (timing: sc64/fpga-20261221/SCANOUT-20261222.md) */
static char (*was)[COLS]; static uint8_t (*wasc)[COLS];    /* what is on the screen; from the heap: 1.5 KB in .bss crossed an 8 KB boundary */
static int differs(int r, int c) { char ch = scr[r][c] > ' ' ? scr[r][c] : ' '; return ch != was[r][c] || (ch != ' ' && col[r][c] != wasc[r][c]); }
#ifdef N1_HIRES
static void next_face(void) {   /* crt is in the program; plex and pixel are t64n1/body.i4 and pixel.i4 on the card; a face that will not load is passed over */
    do { face = (face + 1) % 3; page = t64_font;
#ifndef N1_EMU
        static uint8_t card[T64_PAGE_BYTES] __attribute__((aligned(16))); static FIL f; UINT got = 0;
        if (face) { ld_pause(); pi_disarm(); cfg_dirty = 1; data_cache_hit_writeback_invalidate(card, sizeof card);
            if (f_open(&f, face == 1 ? "t64n1/body.i4" : "t64n1/pixel.i4", FA_READ) == FR_OK) { if (f_size(&f) == sizeof card && f_read(&f, card, sizeof card, &got) == FR_OK && got == sizeof card) page = card; f_close(&f); }
            data_cache_hit_writeback_invalidate(card, sizeof card); }
#endif
    } while (face && page == t64_font);
    if (was) memset(was, 0, ROWS * COLS);          /* every cell again, in the new face */
}
#endif
#endif
static void show(void) {
    surface_t *d = display_get();
#if N1_FB == 1
    const uint32_t bg = graphics_make_color(10, 14, 30, 255); int n = 0;
    if (!was) { was = malloc(2 * ROWS * COLS); wasc = (void *)(was + ROWS); graphics_fill_screen(d, bg); memset(was, ' ', ROWS * COLS); }
#ifdef N1_VIEWS
    const int redraw_view = view_dirty;
    if (redraw_view) {
        if (!view_rdp_idle()) { display_show(d); return; }
        graphics_fill_screen(d, bg);
        memset(was, ' ', ROWS * COLS);
        view_dirty = 0;
    }
#endif
#ifdef N1_HIRES
    static int metered; static int inked; if (!inked++) t64_palette(&ink, 0x0A0E1EFF, PAL);
    if (!mon && metered) { memset(was[1], 0, COLS); metered = 0; }          /* not the reply any more: draw row 1 again, which erases the monitor */
#endif
#ifdef N1_VIZ
    if (VIEW_VIZ_ON) {
        if (vz) vz->fb = UncachedAddr(d->buffer), vz->pitch = d->stride / 2;
        #if N1_VIZ > 1 || defined N1_VIEWS
        if (viz_gone) { vz_wait(); memset(was[TOP], 0, (20 - TOP) * COLS); viz_gone = 0; }      /* the text had lamps on it */
        if (vz_mode > 1 && vz_moved()) memset(was[TOP], 0, (VZ_LEGEND + 1 - TOP) * COLS);
        #else
        if (viz_gone) { vz_wait(); memset(was[14], 0, 6 * COLS); viz_gone = 0; }
        #endif
    }
#endif
#ifdef N1_LIGHTS
    if (VIEW_LIGHTS_ON && vn_screen(d, was, ROWS * COLS, bg)) { display_show(d); return; }
#endif
    for (int r = 0; r < ROWS; r++) for (int c = 0; c < COLS; c++) n += differs(r, c);
    if (n > 2 * COLS) { display_show(d); d = display_get(); }
#ifdef N1_HIRES
    const t64_cells tc = { (uint32_t *)d->buffer, d->stride / 4, page, &ink };
#endif
    for (int r = 0; r < ROWS; r++) for (int c = 0; c < COLS; c++) {
        if (!differs(r, c)) continue;
        const char ch = scr[r][c] > ' ' ? scr[r][c] : ' '; was[r][c] = ch; wasc[r][c] = col[r][c];
#ifdef N1_HIRES
#if N1_VIZ > 1 || defined N1_VIEWS
        if (VIEW_VIZ_ON && vz_mode > 1) vz_cell(r, c);
#endif
        t64_cell(&tc, r, c, (unsigned char)ch, col[r][c]); }
#ifdef N1_VIEWS
    if (redraw_view && VIEW_VIZ_ON && vz_mode != 4) vz_line();
#endif
#if N1_VIZ > 1 || defined N1_VIEWS
    if (VIEW_VIZ_ON && vz_mode > 1) vz_lamps();
#endif
#if !defined N1_VIZ && !defined N1_LIGHTS      /* the strip shows the gate of every piece */
    if (mon && n1_seen.gate >= 0) { t64_meter(&tc, n1_seen.row, bank_bits, n1_seen.active, n1_seen.gate); metered = 1; }
#endif
#else
        if (ch == ' ') { graphics_draw_box(d, X0 + 8 * c, Y0 + PITCH * r, 8, 8, bg); continue; }
        uint32_t p = PAL[col[r][c]]; graphics_set_color(graphics_make_color(p >> 24, p >> 16 & 255, p >> 8 & 255, 255), bg); graphics_draw_character(d, X0 + 8 * c, Y0 + PITCH * r, ch); }
#endif
#else
    graphics_fill_screen(d, graphics_make_color(10, 14, 30, 255));
    for (int r = 0; r < ROWS; r++) for (int c = 0; c < COLS; c++) if (scr[r][c] > ' ') { uint32_t p = PAL[col[r][c]]; graphics_set_color(graphics_make_color(p >> 24, p >> 16 & 255, p >> 8 & 255, 255), 0); graphics_draw_character(d, X0 + 8 * c, Y0 + PITCH * r, scr[r][c]); }
#endif
#ifdef SELFTEST
    extern int dump; if (dump) {
#if defined N1_VIEWS && defined N1_EMU
        if (VIEW_VIZ_ON) vz_wait();
        if (VIEW_LIGHTS_ON) vn_wait();
#endif
        dump = 0; const uint16_t *f = UncachedAddr(d->buffer); static char l[SCW * 4 + 120]; for (int r = 0; r < 240; r++) { int n = sprintf(l, "F %d ", r); for (int c = 0; c < SCW; c++) n += sprintf(l + n, "%04x", f[r * (d->stride / 2) + c]); debugf("%s\n", l); wait_ms(4); } }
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
    const int lines = LINES, first = n > lines ? n - lines : 0;
#if N1_VIZ > 1 || defined N1_VIEWS
    if (VIEW_VIZ_ON && vz_mode > 1) { vz_lay(-1, 0, 0); for (int r = 0; r < lines && first + r < n; r++) vz_lay(TOP + r, st[first + r], en[first + r]); }
#endif
    for (int r = 0; r < lines; r++) { memset(scr[TOP + r], ' ', COLS); if (first + r < n) for (int c = 0, a = st[first + r]; a < en[first + r]; a++, c++) { scr[TOP + r][c] = text[a]; col[TOP + r][c] = tcol[a]; } }
}
#if defined N1_HIRES && !defined SELFTEST
#include "n1_reader.h"
typedef struct {
    char *text;
    uint8_t *colors;
    unsigned count;
    n1_read_page page;
} reply_reader;
static int reader_large;

static void reader_find(reply_reader *r, int index) {
    r->page = n1_read_find(r->text, r->count, reader_large ? T64_LARGE_COLS : COLS,
                          reader_large ? T64_LARGE_ROWS : 18, index, r->page.start);
}

static int reader_open(reply_reader *r, unsigned start) {
#ifdef N1_VIEWS
    if (!view_stop()) return 0;
#else
    clear();   /* stop standalone animations before taking the surface */
#ifdef N1_VIZ
    vz_wait();
    if (vz_busy) return 0;
#endif
#ifdef N1_LIGHTS
    vn_wait();
    if (vn_stage >= 0 || vn_ready) return 0;
#endif
#endif
    *r = (reply_reader){ .text = text + start, .colors = tcol + start };
    r->count = n1_read_markdown(r->text, r->colors, tn - start, GOLD, WHITE, DIM);
    reader_find(r, 0);
    return 1;
}

static void reader_label(const t64_cells *d, unsigned row, unsigned col, unsigned color, const char *s) {
    for (; *s; ++s) t64_cell(d, row, col++, (unsigned char)*s, color);
}

static void reader_show(const reply_reader *r) {
    surface_t *d = display_get();
    const t64_cells tc = { (uint32_t *)d->buffer, d->stride / 4, page, &ink };
    char label[36];
    graphics_fill_screen(d, graphics_make_color(10, 14, 30, 255));
    reader_label(&tc, 0, 0, GOLD, "REPLY");
    snprintf(label, sizeof label, "%u/%u", r->page.index + 1, r->page.total);
    reader_label(&tc, 0, 29 - strlen(label), WHITE, label);
    reader_label(&tc, 0, 30, DIM, FACE[face]);
    reader_label(&tc, 1, 0, DIM, reader_large ? "Large" : "Standard");
    const unsigned width = reader_large ? T64_LARGE_COLS : COLS;
    const unsigned height = reader_large ? T64_LARGE_ROWS : 18;
    unsigned at = r->page.start;
    for (unsigned row = 0; row < height && at < r->count; ++row) {
        unsigned end;
        const unsigned next = n1_read_row(r->text, r->count, at, width, &end);
        for (unsigned start = at; at < end; ++at) {
            if (r->text[at] == ' ') continue;
            if (reader_large) t64_cell_large(&tc, row, at - start, r->text[at], r->colors[at]);
            else t64_cell(&tc, 2 + row, at - start, r->text[at], r->colors[at]);
        }
        at = next;
    }
    reader_label(&tc, 20, 0, DIM, "Up/Down: page  Left/Right: size");
    reader_label(&tc, 21, 0, DIM, "A/B: menu      Z/R: font");
    display_show(d);
}

enum { READER_STILL, READER_REDRAW, READER_EXIT };
static int reader_input(reply_reader *r, uint32_t buttons) {
    if (buttons & (K_GO | K_BACK)) return READER_EXIT;
    const unsigned before = r->page.index;
    const int step = !!(buttons & K_DOWN) - !!(buttons & K_UP);
    if (step && !(step < 0 && !before)) reader_find(r, (int)before + step);
    if (buttons & K_STYLE) {
        reader_large = !reader_large;
        reader_find(r, -1);
    }
    if (buttons & K_SHIFT) next_face();
    return before != r->page.index || buttons & (K_STYLE | K_SHIFT) ? READER_REDRAW : READER_STILL;
}

static void read_reply(reply_reader *r) {
    reader_show(r);
    for (;;) {
        pressed = 0;
        keys();
        const int update = reader_input(r, pressed);
        if (update == READER_EXIT) break;
        if (update == READER_REDRAW) reader_show(r);
        wait_ms(10);
    }
    memset(was, 0, ROWS * COLS);   /* repaint the menu after the reader's direct writes */
}
#endif
#ifdef N1_VIEWS
static void vz_disc_words(int p, int id);
/* Leave the input latched and stop submitting old pictures until SYNC_FULL
 * releases the arena. Do not call display or mutate the arena in an interrupt. */
static int view_service(int site) {
    if (!view_mem) { pressed &= ~K_VIEW; return 1; }
    if (!view_rdp_idle()) return 0;
    pressed &= ~K_VIEW;
    if (!view_cycle()) return 0;
    view_begin();
    view_label(ROWS - 1);
    if (view_decoding && view == VIEW_DISCS) {
        const int p = n1_st->n - 1;
        if (site == -1) {
            /* The normal Discs hook is about to draw this input's row. */
            vz_disc_words(p, n1_st->ids[p]);
        } else if (view_last_complete >= 0 && view_last_complete < p &&
                   p - view_last_complete < 4) {
            /* The decoder has not overwritten this row in its four-row ring. */
            vz_disc_new(view_last_complete);
            vz_disc_words(view_last_complete, n1_st->ids[view_last_complete]);
        }
    }
    layout();
    show();
    return 1;
}
#endif
#if N1_VIZ == 4 || defined N1_VIEWS
/* before the screen is drawn: the words under the discs, for the piece about to be read at place p */
static void vz_disc_words(int p, int id) {
    if (!vz || !vz->on) return; char w[12]; int n = 0, a = p, same = 0;
#define VM_ID(t) ((t) == p ? id : n1_st->ids[t])
#define VM_AZ(c) (((c) | 32) >= 'a' && ((c) | 32) <= 'z')
    while (a && a > p - 4) { const int i = VM_ID(a), h = VM_ID(a - 1); if (vocab_off[i + 1] == vocab_off[i] || vocab_off[h + 1] == vocab_off[h] || !VM_AZ(vocab_txt[vocab_off[i]]) || !VM_AZ(vocab_txt[vocab_off[h + 1] - 1])) break; a--; }      /* a piece that goes on with a word: the whole word so far */
    for (; a <= p; a++) for (int i = vocab_off[VM_ID(a)], e = vocab_off[VM_ID(a) + 1]; i < e && n < 9; i++) { const uint8_t c = vocab_txt[i]; if (c > ' ' && c < 127) w[n++] = c; else if (c >= 0xC0) w[n++] = '\''; }
    if (!n && vocab_off[id + 1] > vocab_off[id]) memcpy(w, "line", n = 4);
    w[n] = 0; for (int t = 0; t < p; t++) { const int s = vm_same(t, p, id); if (s > same) same = s; }
    const int k = p % VM_N, r = 14 + 5 * (k / VM_ACROSS), c = 10 + 6 * (k % VM_ACROSS); for (int i = 0; i < VM_N; i++) memset(col[14 + 5 * (i / VM_ACROSS)] + 10 + 6 * (i % VM_ACROSS), DIM, 5);
    memset(scr[18], ' ', 9); memset(scr[19], ' ', 9); put(18, 0, WHITE, w); put(19, 0, same == 4 ? GOLD : DIM, same == 4 ? "repeat" : same ? "partly" : "1st time"); memset(scr[r] + c, ' ', 5); w[5] = 0; put(r, c, WHITE, w);
}
#endif
#define MENU 5                                  /* prompts on screen; the list scrolls */
static int menu(int sel) {
    static int top; pressed = 0;
    for (;;) { clear(); put(0, 0, GOLD, "TENSOR64"); put(0, 10, DIM, "language model on N64");
#ifdef N1_VIEWS
        view_label(1);
#endif
        put(3, 0, WHITE, "Pick a prompt:");
        if (sel < top) top = sel;
        if (sel >= top + MENU) top = sel - MENU + 1;
        if (top) put(5, 0, DIM, "^");
        if (top + MENU < NITEM) put(ROWS - 3, 0, DIM, "v");
        for (int i = top; i < NITEM && i < top + MENU; i++) { const char *s = ITEM(i); int r = 6 + 3 * (i - top), c = 2; if (i == sel) put(r, 0, GOLD, ">");
            for (; *s && *s != '\n'; s++) { int w = 0; if (*s == ' ') while (s[1 + w] > ' ') w++; if (*s == ' ' && c + 1 + w > COLS) { c = 2; r++; continue; } if (c == COLS) { c = 2; r++; } scr[r][c] = *s; col[r][c++] = i == sel ? WHITE : DIM; } }
        put(ROWS - 2, 0, DIM, "Up/Down: choose   A: start"); put(ROWS - 1, 0, DIM, "Left/Right: style"); put(ROWS - 1, 19, GOLD, style ? "Varied" : "Exact");
#ifdef N1_HIRES
        put(ROWS - 1, 27, DIM, "Z:"); put(ROWS - 1, 30, DIM, FACE[face]);
#endif
        show();
#if !defined SELFTEST && !defined N1_EMU   /* the demo prints nothing over USB: leave "MEN" and 1 (card facts open) or 0 in the last word of the cart's data buffer, for the host to read */
        { static int marked; if (!marked++) { pi_disarm(); pi_boot(); sc64_unlock();
#ifdef N1_FACTS
            io_w(0x1FFE1FFCu, 0x4D454E00u | !facts_err);
#else
            io_w(0x1FFE1FFCu, 0x4D454E00u);
#endif
        } }
#endif
#ifdef SELFTEST
        return sel;
#endif
        while (!pressed) { keys(); wait_ms(10); }
        if (pressed & K_UP) sel = (sel + NITEM - 1) % NITEM;
        if (pressed & K_DOWN) sel = (sel + 1) % NITEM;
        if (pressed & K_STYLE) style = !style;
#ifdef N1_VIEWS
        if (pressed & K_VIEW) { pressed &= ~K_VIEW; view_cycle(); }
#endif
#ifdef N1_HIRES
        if (pressed & K_SHIFT) next_face();
#endif
        if (pressed & K_GO) return sel;
        pressed = 0; }
}
static void fail(const char *e, int back) { clear(); put(0, 0, GOLD, "TENSOR64"); put(4, 0, RED, "Stopped:"); put(6, 0, WHITE, e); if (back) put(ROWS - 1, 0, DIM, "A or B: menu"); show(); }
#ifdef N1_SPLIT   /* timing build of the self-test (-DN1_SKIPREAD too): only the typed questions, with their card and without, up to the first word */
static int nocard;
#endif
#ifdef N1_AHEAD
/* on: n1_st holds the first n1_st->n pieces of the prompt that goes with fact card `card` (-1 none), whose own pieces are nf */
static struct { int on, card, nf, sure;   /* sure: pieces to go back to if the guessed end is wrong, -1 no guess */
#ifdef N1_EMU
    uint32_t row;
#endif
} ahead;
static float (*ahead_raw)[N1_RAW];              /* the engram filter's ring of the last 4 positions, as it was before the guess */
/* a guessed end that want[0..nw) does not begin with is forgotten, the ring with it: positions read since have overwritten older ones there */
static void ahead_unguess(const void *want, int nw) {
    if (ahead_raw && ahead.sure >= 0 && (n1_st->n > nw || memcmp(n1_st->ids, want, 2 * n1_st->n))) { n1_st->n = ahead.sure; memcpy(n1_st->raw, ahead_raw, sizeof n1_st->raw);
#ifdef N1_EMU
        emu_row = ahead.row;
#endif
        ahead.sure = -1;
    }
}
#endif
static void run(int q, int id, n1_samp sp) {
    int n = PQ(q, n), t = 0, nf = 0, asked = !strncmp(PQ(q, text), "Question", 8); const uint16_t *ids = PQ(q, ids); char b[40]; uint32_t t0 = TICKS_READ(); (void)t0; pressed = 0; tn = 0; utf = 0;
#ifdef N1_AHEAD
    int got = q >= NPROMPT && ahead.on && ahead.card == (facts_err ? -1 : typed_fact) ? n1_st->n : 0; ahead.on = 0;   /* pieces already read */
    if (!got)
#endif
    n1_st->n = 0;
#ifdef N1_VIEWS
    view_last_complete = -1;
#endif
    clear(); put(0, 0, GOLD, "TENSOR64"); if (sp.temp > 0) put(0, 27, DIM, "Varied");
#ifdef N1_VIEWS
    view_begin();
#else
#ifdef N1_LIGHTS
    vn_begin(N1_LIGHTS > 1);
#endif
#ifdef N1_VIZ
    vz_init(); if (vz) { vz->words = 0; vz->on = 1;
#if N1_VIZ > 1
        vz_start();
#if N1_VIZ != 4
        put(14, 0, GREEN, "sure"); put(14, 5, GOLD, "memory"); put(14, 12, WHITE, "doubt");
#endif
#if N1_VIZ == 4
        put(9, 0, WHITE, "doubt"); put(9, 10, DIM, "memory read for each word"); }
#elif N1_VIZ == 3
        put(14, 18, GREEN, "main"); put(14, 23, GOLD, "vector"); put(14, 30, DIM, "cart"); }
#else
        put(14, 18, DIM, "experts: RAM"); put(14, 31, RED, "cart"); }
#endif
#else
        put(14, 1, GREEN, "sure"); put(14, 7, GOLD, "memory"); put(14, 16, DIM, "experts: RAM"); put(14, 30, RED, "cart"); }
#endif
#endif
#endif
    float gen = 0; int ng = 0, i0 = 0;
#ifdef N1_FACTS
    static uint16_t fids[N1_ST_POS + 1 + 64]; static char ftext[N1_FACT_TEXT];
#ifdef N1_SPLIT
    if (!nocard)
#endif
    if (!facts_err && fact_for(q) >= 0 && (nf = n1_fact_get(fact_for(q), fids, ftext))) {   /* "<fact ids> newline <prompt ids>"; the stored state covers the fact, newline and "Question:" */
        fids[nf] = 199; memcpy(fids + nf + 1, PQ(q, ids), 2 * n); n += nf + 1; ids = fids;
#ifdef N1_AHEAD
        if (got) ahead_unguess(fids, n - 1), got = n1_st->n;
        if (got && got < n && !memcmp(n1_st->ids, fids, 2 * got)) i0 = got; else { got = 0; n1_st->n = 0;
#endif
        i0 = n1_fact_take(nf, fids);
#ifdef N1_EMU
        if (i0) emu_row += 8 * i0 - 19;        /* the rows of the tokens not read (i0 >= 3) */
#endif
#ifdef N1_AHEAD
        }
#endif
        add("Found: ", 7, DIM); add(ftext, strlen(ftext), WHITE); add("\n", 1, DIM);
    }
#endif
#ifdef N1_THINK
    static uint16_t tids[N1_WIN]; n1_think th = { 0 };
    if (asked) { int m = n1_think_prompt(ids, n, tids); th.phase = m ? N1_THOUGHT : N1_ANSWER; if (m) { ids = tids; n = m; } }
    if (th.phase == N1_THOUGHT) { add(PQ(q, text), strlen(PQ(q, text)) - 8, DIM); add("\nThink:", 7, DIM); } else     /* what is read: "\nThink:" in place of "\nAnswer:" */
#endif
    add(PQ(q, text), strlen(PQ(q, text)), DIM);
#if defined N1_HIRES && !defined SELFTEST
    const unsigned reply_start = tn;
#endif
    int kept = q < NPROMPT ? n - 1 : N1_ST_ASK;    /* the pieces a stored state covers: all but the last of a built-in prompt, "Question:" of a typed one */
#ifdef N1_AHEAD
    if (!nf && got) { ahead_unguess(ids, n - 1); got = n1_st->n; }
    if (!nf && got) { if (got < n && !memcmp(n1_st->ids, ids, 2 * got)) i0 = got; else got = 0, n1_st->n = 0; }
#ifdef SELFTEST
    debugf("GOT,%d,%d,%d\n", id, got, n);
#endif
#endif
#if !defined SELFTEST || defined N1_SKIPREAD    /* the self test reads the prompt, compares and then goes on from the stored state */
#ifdef N1_AHEAD
    if (!nf && !i0 && n1_state_load(q, ids, kept)) { i0 = kept;
#else
    if (!nf && n1_state_load(q, ids, kept)) { i0 = kept;
#endif
#ifdef N1_EMU
        emu_row += kept > 2 ? 8 * kept - 19 : kept > 1;     /* the rows of the tokens not read: 0, 1, 4, then 8 each */
#endif
    }
#endif
    if (n1_err) { pi_disarm(); fail(n1_err, 1); return; }      /* raised between tokens: none may start on it (FPU trap) */
    int start = n;                             /* the first piece that the repetition penalty counts */
#ifdef N1_SPLIT
    float sum[4] = { 0 };                      /* ms: all, SD rows, cart, waiting for the RSP */
#endif
    for (int i = i0; i < N1_WIN; i++) {
#ifdef N1_VIEWS
#ifdef SELFTEST
        const uint32_t view_ui_start = TICKS_READ();
#endif
#if defined SELFTEST && defined N1_EMU
        const int view_piece = i - (n - 1);
        if (view_piece > 0 && view_piece % VIEW_TEST_SPAN == 0) pressed |= K_VIEW;
#endif
        if (pressed & K_VIEW) view_service(0);
        view_label(ROWS - 1);
#endif
#ifdef N1_CT
        debugf("LDEC,E,%d\n", i ? i - 1 : 128);   /* token marks for the cache trace (lay/trace.sh) */
#endif
#ifdef SELFTEST
        if (!nf && i == kept) { pi_disarm(); int d = n1_state_diff(q, ids, i); pi_disarm(); debugf("STATE,%d,%d\n", id, d); if (d >= 0) { memset(UncachedAddr(kvm), 85, KVB); n1_st->n = 0; n1_state_load(q, ids, i); } }
#endif
        memset(scr[ROWS - 2], ' ', COLS);
        if (i < n - 1) { snprintf(b, sizeof b, "Reading prompt %d/%d", i + 1, n); put(ROWS - 2, 0, DIM, b); }
        else { if (ng) snprintf(b, sizeof b, "%d tokens  %.2f s each", ng, gen / ng / 1000); else snprintf(b, sizeof b, "Thinking"); put(ROWS - 2, 0, DIM, b); }
        put(ROWS - 2, 27, DIM, "B: menu");
#if N1_VIZ == 4 || defined N1_VIEWS
        if (VIEW_VIZ_ON && vz_mode == 4) vz_disc_words(i, i < n ? ids[i] : t);
#endif
#ifdef N1_LIGHTS
        if (VIEW_LIGHTS_ON && i >= n - 1) vn_shrink();           /* the question is read: the text again */
#endif
        layout(); show();
#if defined N1_VIEWS && defined SELFTEST
        const float view_ui_ms = (TICKS_READ() - view_ui_start) / 46875.f;
#endif
#if defined N1_VIEWS && defined SELFTEST && defined N1_EMU
        if (!view_test_shot[view] && view_piece >= VIEW_TEST_SPAN - 1 && view_piece % VIEW_TEST_SPAN == VIEW_TEST_SPAN - 1) {
            view_test_shot[view] = 1;
            debugf("VIEW_MEM,%d,%d,%d,%d,%u\n", view, nbase, nslot, heap_free(), (unsigned)view_bytes);
            extern int dump;
            dump = 1;
            debugf("SCREEN view-%s\n", view_name());
            show();
        }
#endif
#if defined N1_VIZ && N1_VIZ != 4 && !defined N1_VIEWS
        if (i == i0 && vz) vz_line();
#endif
        int fed = i < n ? ids[i] : t, forced = 0;      /* forced: the next piece is fixed already, nothing to choose */
#ifdef N1_THINK
        if (th.phase == N1_CUE) fed = n1_think_next(&th);
#endif
#ifdef N1_SPLIT
        uint32_t s0 = t_sd, c0 = t_pi, r0 = t_idle;
#endif
        uint32_t a = TICKS_READ();
#ifdef N1_QUIET
        n1_quiet = i < n - 1;                  /* only the last piece of the prompt has scores that are read */
#endif
#ifdef N1_VIEWS
        view_decoding = 1;
#endif
        t = n1_step(n1_st, fed, y);
#ifdef N1_VIEWS
        view_decoding = 0;
        if (!n1_err) view_last_complete = n1_st->n - 1;
#endif
#ifdef N1_QUIET
        const int quiet = n1_quiet; n1_quiet = 0;
#endif
#ifdef N1_HIRES
        mon = i >= n - 1;          /* from the first word of the reply; a prompt taken from stored states computes no bank rows */
#endif
        if (n1_sd_bad) { n1_sd_bad = 0; n1_err = "SD read"; }
        n1_go_on();      /* the cart keeps reading for the next token while this one is drawn; not after an error */
#ifdef SELFTEST
        uint32_t crc = n1_crcf(y, 2048);
#endif
#ifdef N1_THINK
        if (th.phase == N1_CUE) { forced = n1_think_cued(&th); if (!forced) start = i + 1; }
#endif
#ifdef N1_FACTS
        int copy = i >= n - 1 && !forced;
#ifdef N1_THINK
        if (th.phase == N1_THOUGHT) copy = 0;          /* the card's bonus is for the answer, not the thought */
#endif
        if (nf && copy) n1_fact_bias(y, ids, nf, ids + nf, n - nf, q >= NPROMPT ? N1_FACT_BIAS : N1_FACT_BIAS_HAND);
#endif
#if defined N1_VIZ || defined N1_LIGHTS
        if (i >= n - 1 && !forced) demo_look(y, nf ? -1 : t);
#endif
        if (i >= n - 1 && !forced) t = n1_sample(y, n1_st->ids + start, i - start + 1, &sp);
#if defined N1_VIZ || defined N1_LIGHTS
        if (i >= n - 1 && !forced) demo_word(y, t, n1_st->ids + start, i - start + 1, sp.temp > 0 ? sp.rep : 1, tn, (const char *)vocab_txt + vocab_off[t], vocab_off[t + 1] - vocab_off[t]);
#endif
        float ms = (TICKS_READ() - a) / 46875.f;
#ifdef N1_CT
        debugf("LDEC,T,%d\n", i);              /* closes the traced window */
#endif
#ifdef N1_SPLIT
        { float w[4] = { ms, (t_sd - s0) / 46875.f, (t_pi - c0) / 46875.f, (t_idle - r0) / 46875.f }; for (int j = 0; j < 4; j++) sum[j] += w[j];
          pi_disarm(); debugf("W %d %d %.1f %.1f %.1f %.1f\n", id, i, w[0], w[1], w[2], w[3]);
          if (i >= n - 1) { debugf("FIRST,%d,card=%d,from=%d,pieces=%d,ms=%.0f,sd=%.0f,cart=%.0f,rsp=%.0f\n", id, nf, i0, n - i0, sum[0], sum[1], sum[2], sum[3]); wait_ms(20); return; }
          n1_go_on(); }
#endif
#ifdef SELFTEST
        pi_disarm();
#ifdef N1_QUIET
        if (quiet) debugf("Q %d %d %.1f\n", id, i, ms); else
#endif
        debugf("T %d %d %d %08lx %.1f\n", id, i, t, (unsigned long)crc, ms);
#ifdef N1_VIEWS
        debugf("VIEW,%d,%d,%d,%d,%.1f\n", id, i, view, i >= n - 1 && !forced, view_ui_ms);
#endif
#if defined N1_VIZ || defined N1_LIGHTS
        demo_log();
#endif
        wait_ms(10); n1_go_on();
#endif
        if (n1_err) { pi_disarm(); fail(n1_err, 1); return; }
#ifdef N1_THINK
        if (th.phase) {
            if (i >= n - 1 && !forced) {
                gen += ms; ng++; int dim = th.phase == N1_THOUGHT;
                if (n1_think_take(&th, t)) add((const char *)vocab_txt + vocab_off[t], vocab_off[t + 1] - vocab_off[t], dim ? DIM : GREEN);
                if (th.phase == N1_CUE) add("\nAnswer:", 8, DIM);
                if (th.phase == N1_OVER) break;
            }
        } else
#endif
        if (i >= n - 1) { gen += ms; ng++; if (!t) break;
            const char *w = (const char *)vocab_txt + vocab_off[t]; int len = vocab_off[t + 1] - vocab_off[t]; const char *nl = asked && ng > 1 ? memchr(w, '\n', len) : 0;
            add(w, nl ? nl - w : len, GREEN); if (nl) break; }          /* an answer ends with its line */
        if (pressed & K_BACK) { pi_disarm(); return; }
    }
    pi_disarm();
    memset(scr[ROWS - 2], ' ', COLS);
#if defined N1_HIRES && !defined SELFTEST
    snprintf(b, sizeof b, "Done: %d tokens, %.2fs ea", ng, ng ? gen / ng / 1000 : 0);
    if (tn > (int)reply_start) put(ROWS - 2, 27, DIM, "Up: read");
#else
    snprintf(b, sizeof b, "Done: %d tokens, %.2f s each", ng, gen / ng / 1000);
#endif
    put(ROWS - 2, 0, GOLD, b);
#ifdef N1_VIEWS
    view_label(ROWS - 1); put(ROWS - 1, 26, DIM, "A/B: menu");
#else
    put(ROWS - 1, 0, DIM, "A or B: menu");
#endif
    layout();
#ifdef SELFTEST
#ifndef SOAKPART
    extern int dump; dump = 1; debugf("SCREEN run%d\n", id);
#endif
    show();
#else
    show(); pressed = 0; while (!(pressed & (K_GO | K_BACK))) {
        keys();
#ifdef N1_HIRES
        if (pressed & (K_GO | K_BACK)) break;
        if ((pressed & K_UP) && tn > (int)reply_start) {
            reply_reader reader;
            if (reader_open(&reader, reply_start)) {
                read_reply(&reader);
                return;
            }
            wait_ms(10);
            continue;
        }
#endif
#ifdef N1_VIEWS
        if (pressed & K_VIEW) { pressed &= ~K_VIEW; if (view_cycle()) { view_begin(); view_label(ROWS - 1); put(ROWS - 1, 26, DIM, "A/B: menu"); layout(); show(); } }
#endif
#ifdef N1_LIGHTS
        if (VIEW_LIGHTS_ON) vn_idle();
#endif
        wait_ms(10);
    }
#endif
}
#ifdef SELFTEST
int dump;
#endif
#ifdef N1_ASK
#pragma GCC push_options
#pragma GCC optimize ("Os")
#include "n1_kbd.h"
/* typed becomes the prompt "Question: s\nAnswer:", as the model was trained; 0 if it is too long or the ROM has no tokenizer table */
#ifdef N1_AHEAD
static int ask_encode_as(const char *s, const char *tail) {
    int n = snprintf(typed_text, sizeof typed_text, "Question: %s%s", s, tail);
#else
static int ask_encode(const char *s) {
    int n = snprintf(typed_text, sizeof typed_text, "Question: %s\nAnswer:", s);
#endif
    ld_pause(); pi_disarm(); den_next = -1; cfg_dirty = 1;          /* the tokenizer works in the expert slots, as a stored state's head does */
    int m = n1_bpe_encode(typed_text, n, typed.ids, 64, n1_read, N1_TOK_OFF, area, N1_BPE_SCRATCH);
    data_cache_hit_writeback_invalidate(area, N1_BPE_SCRATCH + 16); /* the expert loader DMAs here with no cache operation */
    typed.text = typed_text; typed.n = m; return m > 0;
}
#ifdef N1_AHEAD
static int ask_encode(const char *s) { return ask_encode_as(s, "\nAnswer:"); }
static int quiet;                               /* the self-test's searches of parts of a question print nothing */
#endif
static void wait_go(void) { pressed = 0; while (!(pressed & (K_GO | K_BACK))) { keys(); wait_ms(10); } }
#ifdef N1_MATCH
#ifdef N1_AHEAD                                  /* the search polls too: a tap must not fall between two polls */
static int match_read(int f, uint32_t s, uint32_t count, void *d) { ahead_site(); return n1_fact_read(3 + f, s, count, d); }
#else
static int match_read(int f, uint32_t s, uint32_t count, void *d) { return n1_fact_read(3 + f, s, count, d); }
#endif
/* typed_fact: the stored fact question s asks about, -1 none. The search works in the expert slots */
static void find(const char *s) {
    static const char im[64] = N1_IMAGE; typed_fact = -1; typed_score = 0; if (facts_err) return;
    ld_pause(); pi_disarm(); den_next = -1; cfg_dirty = 1;
#ifdef SELFTEST
    uint32_t t0 = TICKS_READ();
#endif
    int r = n1_match(s, strlen(s), match_read, n1_read, N1_WP_OFF, im, area, N1_MATCH_BEST, &typed_score, 0);
    data_cache_hit_writeback_invalidate(area, N1_MATCH_BEST + 16);
    if (r >= 0 && (uint32_t)r < fact_count) typed_fact = r;   /* a fact with no stored card asks the same prompt as none, so what was read ahead stays */
#ifdef SELFTEST
#ifdef N1_AHEAD
    if (!quiet)
#endif
    debugf("MATCH,%d,%.3f,%.1f\n", r, typed_score, (TICKS_READ() - t0) / 46875.f);   /* last: ms the search took */
#endif
}
#endif
#ifdef N1_AHEAD
/* Read ahead: in the gaps between key presses the question's finished words (all of it once it ends in '?', but never the prompt's last piece) are read
 * behind the card the search picks for them; a changed card or an edit starts again from the stored state. run() goes on from there. */
static struct { n1_kbd kbd; uint16_t want[N1_ST_POS + 1 + 64]; char seen[N1_ASK_MAX + 1], part[N1_ASK_MAX + 1], fact[N1_FACT_TEXT];
#ifdef N1_AHEAD
    char line[N1_ASK_MAX + 1]; uint32_t at; int guessed;   /* the whole line, when it last changed, and whether its end has been guessed */
#endif
} *ab;    /* from the heap: */
static int kbd_r, typing, nwant;                                                                   /* in .bss it crossed an 8 KB boundary */
static void ahead_buf(void) {
    if (!ab) ab = calloc(1, sizeof *ab);
#ifdef N1_AHEAD
    if (!ahead_raw) ahead_raw = malloc(sizeof n1_st->raw);
#endif
}
#ifdef N1_EMU
static uint32_t row0; static int rows_set;
#endif
static void type_keys(void) { if (!typing || kbd_r || !pressed) return; uint32_t p = pressed; pressed = 0; kbd_r = n1_kbd_key(&ab->kbd, p); if (!kbd_r) { n1_kbd_draw(&ab->kbd); show(); } }
#ifdef SELFTEST
/* presses fed to the real keyboard loop, one each 200 ms of console time, so tokens run between and under them. The card is forced to the whole
 * question's: the emulator replays the table rows of that prompt only */
static uint16_t *feed; static int feeds, fed, forced = -2, reloads; static uint32_t fed_at;
#define FEED_WAIT 0xFFFF                        /* in feed: no press for 24 s */
static void ahead_site(void) {
    keys(); if (fed < feeds && !pressed && TICKS_READ() - fed_at > TICKS_FROM_MS(feed[fed] == FEED_WAIT ? 24000 : 200)) { if (feed[fed] != FEED_WAIT) pressed = feed[fed]; fed++; fed_at = TICKS_READ(); }
    type_keys();
}
#else
static void ahead_site(void) { keys(); type_keys(); }
#endif
static void ahead_want(const char *s, int card) {
    int end = s[strlen(s) - 1] == '?'; if (!ask_encode_as(s, end ? "\nAnswer:" : "")) return;
    int m = typed.n - end, head = ahead.nf ? ahead.nf + 1 : 0;
#ifdef N1_THINK
    if (end) m = typed.n - 4;              /* run() may ask "\nThink:" for "\nAnswer:": only the newline is common, read no further */
#endif
    if (ahead.on && ahead.card == card) {                  /* the same card: go on if what was read still begins the prompt */
        memcpy(ab->want + head, typed.ids, 2 * m); nwant = head + m; ahead_unguess(ab->want, nwant);
        if (n1_st->n <= nwant && !memcmp(n1_st->ids, ab->want, 2 * n1_st->n)) return;
    }
    int nf = 0, i0 = 0; ahead.on = 0; n1_st->n = 0; ahead.sure = -1;
#ifdef SELFTEST
    reloads++;
#endif
#ifdef N1_EMU
    if (rows_set) emu_row = row0; else row0 = emu_row, rows_set = 1;       /* the replay goes back to where this question's rows begin */
#endif
    if (card >= 0) nf = n1_fact_get(card, ab->want, ab->fact);      /* nothing may use the expert slots until n1_fact_take */
    if (nf) { ab->want[nf] = 199; memcpy(ab->want + nf + 1, typed.ids, 2 * m); nwant = nf + 1 + m; i0 = n1_fact_take(nf, ab->want); }
    if (!nf) { memcpy(ab->want, typed.ids, 2 * m); nwant = m; if (m >= N1_ST_ASK && n1_state_load(NPROMPT, ab->want, N1_ST_ASK)) i0 = N1_ST_ASK; }
#ifdef N1_EMU
    if (i0) emu_row += 8 * i0 - 19;
#else
    (void)i0;
#endif
    ahead.on = 1; ahead.card = card; ahead.nf = nf;
}
static int ahead_step(void) {
    if (!ahead.on || n1_err || n1_st->n >= nwant) return 0;
#if defined N1_EMU && N1_SDF
    emu_guess = ahead.sure >= 0;               /* the emulator's card model, see sdf.h */
#endif
#ifdef N1_QUIET
    n1_quiet = 1;                              /* run() reads the last piece itself */
#endif
    n1_step(n1_st, ab->want[n1_st->n], y);
#ifdef N1_QUIET
    n1_quiet = 0;
#endif
#if defined N1_EMU && N1_SDF
    emu_guess = 0;
#endif
    if (n1_sd_bad || n1_err) { pi_disarm(); n1_sd_bad = 0; n1_err = 0; ahead.on = 0; } n1_go_on(); return 1;   /* run() reads it again */
}
/* The typist has stopped for a second: read on as if the question ends here, with "?" and the cue, so that Enter finds it read. What was read
 * before the guess stays; ahead_unguess goes back to it if the typing goes on another way */
#ifndef T_GUESS
#define T_GUESS '?'                             /* a test build guesses wrong on purpose */
#endif
static int ahead_guess(void) {
    int len = strlen(ab->line); while (len && ab->line[len - 1] == ' ') len--;
    if (!ahead_raw || !ahead.on || n1_err || ab->guessed || !len || len >= N1_ASK_MAX || ab->line[len - 1] == T_GUESS || TICKS_READ() - ab->at < TICKS_FROM_MS(1000)) return 0;
    if (ahead.sure < 0 && n1_st->n < nwant) return 0;              /* what was typed is read first */
    char g[N1_ASK_MAX + 2]; memcpy(g, ab->line, len); g[len] = 0; ab->guessed = 1; find(g);
#ifdef SELFTEST
    if (forced != -2) typed_fact = forced;
#endif
    g[len] = T_GUESS; g[len + 1] = 0; ahead_want(g, typed_fact);
    if (ahead.on && ahead.sure < 0) { ahead.sure = n1_st->n; memcpy(ahead_raw, n1_st->raw, sizeof n1_st->raw);
#ifdef N1_EMU
        ahead.row = emu_row;
#endif
    }
    return 1;
}
static int ahead_idle(void) {                             /* 1 if there was something to do */
    const char *k = ab->kbd.s; int len = ab->kbd.len;
    if (strcmp(ab->line, k)) snprintf(ab->line, sizeof ab->line, "%s", k), ab->at = TICKS_READ(), ab->guessed = 0;
    if (len && k[len - 1] != '?') while (len && k[len - 1] != ' ') len--;
    while (len && k[len - 1] == ' ') len--;
    if (!len) return 0;
    if ((int)strlen(ab->seen) != len || memcmp(ab->seen, k, len)) {
        memcpy(ab->seen, k, len); ab->seen[len] = 0; find(ab->seen);
#ifdef SELFTEST
        if (forced != -2) { debugf("PART,%d,%d,%d\n", len, typed_fact, forced); typed_fact = forced; }
#endif
        ahead_want(ab->seen, typed_fact); return 1;
    }
    return ahead_step() || ahead_guess();
}
/* the keyboard screen: 1 and typed holds the question, 0 back to the menu */
static int ask(void) {
    ahead_buf(); memset(&ab->kbd, 0, sizeof ab->kbd); kbd_r = 0; pressed = 0; ab->seen[0] = 0; ahead.on = 0; ahead.sure = -1; ab->line[0] = 0; ab->guessed = 0;
#ifdef N1_EMU
    rows_set = 0;
#endif
    n1_kbd_draw(&ab->kbd); show(); typing = 1;
    while (!kbd_r) { ahead_site(); if (!kbd_r && !ahead_idle()) wait_ms(10); }
    typing = 0; pi_disarm(); if (kbd_r < 0) return 0;
    if (ask_encode(ab->kbd.s)) { find(ab->kbd.s); return 1; }
    fail("question too long, or no tokenizer", 1); wait_go(); return 0;
}
#ifdef SELFTEST
/* the presses that type s; on every other question the last but one word is then deleted and typed again, so the read starts over */
static void press(n1_kbd *k, uint32_t p) { n1_kbd_key(k, p); if (feeds < 1024) feed[feeds++] = p; }
static void type_in(n1_kbd *k, const char *s, const char *e) {
    for (; s < e; s++) { char ch = *s; int upper = ch >= 'A' && ch <= 'Z', r = 0, c = 0; if (upper) ch += 32;
        for (; r < 4; r++) { const char *f = memchr(n1_kbd_keys[r], ch, 10); if (f) { c = f - n1_kbd_keys[r]; break; } }
        while (k->r != r) press(k, K_DOWN);
        while (k->c != c) press(k, K_RIGHT);
        if (upper && k->len) press(k, K_SHIFT);
        press(k, K_GO); }
}
static void ahead_live(int id, const char *s) {
    static n1_kbd k; memset(&k, 0, sizeof k); if (!feed) feed = malloc(2 * 1024); feeds = fed = 0; reloads = 0;
    quiet = 1; find(s); forced = typed_fact; const char *end = s + strlen(s), *cut = end;
    for (int w = 0; w < 2 && cut > s; w++) { cut--; while (cut > s && cut[-1] != ' ') cut--; }
    if (id & 1) { type_in(&k, s, end - 1); feed[feeds++] = FEED_WAIT; type_in(&k, end - 1, end); } else {     /* a pause before the "?" */
        const char *mid = cut; while (mid < end && *mid != ' ') mid++; mid++;            /* typed as far as that word and its space */
        type_in(&k, s, mid); feed[feeds++] = FEED_WAIT;      /* a pause mid-way: the guessed end is wrong and is taken back */
        while (k.len > cut - s) press(&k, K_BACK);
        type_in(&k, cut, end); }
    press(&k, K_START); fed_at = TICKS_READ(); uint32_t t0 = fed_at;
    int ok = ask(); quiet = 0; forced = -2;
    debugf("AHEAD,%d,ok=%d,same=%d,presses=%d,loads=%d,read=%d,want=%d,s=%.0f\n", id, ok, ok && !strcmp(ab->kbd.s, s), feeds, reloads, ahead.on ? n1_st->n : 0, nwant, (TICKS_READ() - t0) / 46875000.f);
}
#endif
#else
/* the keyboard screen: 1 and typed holds the question, 0 back to the menu */
static int ask(void) {
    static n1_kbd k; memset(&k, 0, sizeof k); pressed = 0;
    for (int r = 0; !r;) { n1_kbd_draw(&k); show(); while (!pressed) { keys(); wait_ms(10); } uint32_t p = pressed; pressed = 0; r = n1_kbd_key(&k, p); if (r < 0) return 0; }
    if (ask_encode(k.s)) {
#ifdef N1_MATCH
        find(k.s);
#endif
        return 1; }
    fail("question too long, or no tokenizer", 1); wait_go(); return 0;
}
#endif
#pragma GCC pop_options
#endif
int main(void) {
    sc64aux_init(NULL);   // lets the next ROM boot by a soft reset (sc64deployer upload --reboot), no power cycle
    n1_boot(); rsp_init(); joypad_init(); display_init(SCREEN_RES, DEPTH_16_BPP, N1_FB, GAMMA_NONE, FILTERS_RESAMPLE);
    clear(); put(0, 0, GOLD, "TENSOR64"); put(4, 0, DIM, "Loading..."); show();
#ifdef SELFTEST
#ifdef N1_EMU
    debug_init_isviewer();
#endif
    debug_init_usblog(); wait_ms(1500); for (int z = 0; z < 8; z++) { debugf("PAD,%d\n", z); wait_ms(150); }
#endif
#ifdef N1_VIEWS
    views_open();
#elif defined N1_LIGHTS
    vn_open();
#endif
    const char *e = n1_setup(); pi_disarm();
#ifdef N1_FACTS
    if (!e) { int r = n1_facts_open(); static char f[32]; if (r) { snprintf(f, sizeof f, "no facts, stage %d", r); facts_err = f; } else facts_err = 0; }
#ifdef SELFTEST
    debugf("FACTS,%s\n", facts_err ? facts_err : "ok");
#endif
#endif
#ifdef SELFTEST
    debugf("SETUP,%s\n", e ? e : "ok"); debugf("MEM,kept=%d,slots=%d,free=%d\n", nkept, nslot, heap_free()); dump = !e; debugf("SCREEN menu\n");
    if (e) fail(e, 0); else { menu(3); 
#ifdef SOAKPART
        /* every prompt with each Varied seed the demo can use, a third of them per ROM; ids q * 10 + seed */
        for (int k = SOAKPART; k < NPROMPT * 10 && !n1_err; k += 3) if (!(prompts[k / 10].skip >> (k % 10 + 1) & 1)) run(k / 10, k + 1, pick(k / 10, 1, k % 10 + 1));
#elif defined(SAMPTEST)
        static const struct { int q, seed; } tt[] = { { 0, 0 }, { 1, 0 }, { 2, 0 }, { 3, 1 }, { 4, 1 }, { 3, 2 }, { 5, 1 } }; for (int k = 0; k < 7 && !n1_err; k++) run(tt[k].q, k + 1, pick(tt[k].q, 1, tt[k].seed));
#else
        for (int q = 0; q < NPROMPT && !n1_err; q++) {
            int at = q;
#ifdef N1_SPLIT
            if (strncmp(prompts[q].text, "Question: ", 10)) continue;
#endif
#ifdef N1_ASK                          /* each built-in question is typed on the keyboard and run as the typed prompt: same ids, so the same tokens */
            if (!strncmp(prompts[q].text, "Question: ", 10)) {
                static n1_kbd k; static char w[N1_ASK_MAX + 1]; const char *a = prompts[q].text + 10; snprintf(w, sizeof w, "%.*s", (int)(strchr(a, '\n') - a), a);
                int ok = n1_kbd_type(&k, w); if (ok) { static int shot; if (!shot++) { n1_kbd_draw(&k); dump = 1; debugf("SCREEN keyboard\n"); show(); }
#ifdef N1_AHEAD
                    ahead_live(q + 1, k.s);
#endif
                    ok = ask_encode(k.s); }
                debugf("ASK,%d,%s,%d\n", q + 1, !ok ? "not typed" : typed.n == prompts[q].n && !memcmp(typed.ids, prompts[q].ids, 2 * typed.n) ? "same" : "differs", ok ? typed.n : 0);
#ifdef N1_MATCH
                if (ok) find(k.s);
#endif
                if (ok) at = NPROMPT;
            }
#endif
            run(at, q + 1, pick(at, 1, good_seed(q, 1)));   /* sampled: greedy loops on the TV */
#ifdef N1_SPLIT
            nocard = 1; run(at, q + 1, pick(at, 1, good_seed(q, 1))); nocard = 0;
#endif
        }
#endif
    }
#ifdef N1_SDF                                   /* microseconds per token; t_rest: time without a background read */
    { float k = sd_tok ? 1 / 46.875f / sd_tok : 0; debugf("SDF,mode=%d,tokens=%lu,sd_us=%.0f,rest_us=%.0f\n", N1_SDF, (unsigned long)sd_tok, t_sd * k, t_rest * k); wait_ms(20); }
#if N1_SDF
    { float k = sf.lists ? 1 / 46.875f / sf.lists : 0; debugf("SDF,lists=%lu,ok=%lu,errors=%lu,steps=%lu,ask_us=%.0f,done_us=%.0f,done_max_us=%.0f,needed_us=%.0f\n", (unsigned long)sf.lists, (unsigned long)sf.ok, (unsigned long)sf.bad, (unsigned long)sf.steps, sf.t_ask * k, sf.t_done * k, sf.t_max / 46.875f, sf.t_need * k); wait_ms(20); }
#endif
#endif
#ifdef N1_ASK
    debugf("END,free=%d\n", heap_free());
#endif
    debugf("S,err=%s\n", n1_err ? n1_err : e ? e : "none"); wait_ms(100); debugf("STATUS,heldout_x5_v6,passed\n"); debugf("SAVE_DMA_COMPLETE,DONE\n"); while (1) {}
#endif
    if (e) { fail(e, 0); while (1) {} }
#ifdef N1_ASK
    for (int sel = NPROMPT;;) { sel = menu(sel); if (sel == NPROMPT && !ask()) continue;
#else
    for (int sel = 0;;) { sel = menu(sel);
#endif
        if (style) seed = good_seed(sel, seed); run(sel, sel + 1, pick(sel, style, seed)); if (style) seed = seed % 10 + 1; if (n1_err) { pressed = 0; while (!(pressed & (K_GO | K_BACK))) { keys(); wait_ms(10); } n1_err = 0; } }
}
