/* n1_viz.h: two live displays under the reply (-DN1_VIZ, needs N1_HIRES). They only read what the decoder already holds.
 *   strip: one column per written piece. Up: the model's probability of the piece it wrote. Down: the gate of the memory table's read behind it.
 *   board: every expert, 256 a layer in two lines of 128. The 32 of each visit light up by where they came from (RAM, or the cartridge: read ahead or
 *          on demand) and fade. A cell holds its class and the visit that lit it; only the palette moves, so the fade costs no cell writes.
 * -DN1_VIZ=2 changes the board into a long exposure and adds the lamps:
 *   board: every pick mixes 1/8 of its colour into its expert's point (blue: was in RAM; browns and oranges: from the cartridge), and all of it fades by 1/32 a piece, so
 *          a point's brightness is how often the last thirty or so pieces used it and its colour where it came from. The picks of a layer's last visit stand out until its next one.
 *   lamps: an amber glow on each written piece, as strong as the model's doubt before it: (1 - the sum of all p^2)^2. Nothing is lit when it was sure.
 * -DN1_VIZ=3 is 2 with three lanes in place of the board: the CPU, the RSP and the cartridge, one column per millisecond of the piece, blank where that part waits.
 *   A timer looks at all three once a millisecond. The upper six lines are the piece being computed, over what is left of the one before; the lower two are the average of the last pieces.
 *   RSP: orange for the experts, gold for everything else.
 * -DN1_VIZ=4 is 2 with "the shape of a memory" in place of the strip and the board; the reply has 7 lines. One disc for each of the last eight pieces and the newest one large: the 256
 *   numbers that piece read from the memory table, as they came (raw, before the filter). Middle: the row found by the last 2 pieces; around it three by the last 3; outside four by
 *   the last 4. Blue is above zero, red below, bright is large: the colour is the top byte of the number as binary16. -DN1_VIZ_MIRROR=1 (default) draws a quarter and mirrors it four
 *   ways, 0 shows each number once. A frame: the same last 4 pieces were read before, so the same memory; dark: only the last 2 or 3 were.
 * The board is drawn by the RDP from a list the CPU sends itself: the decoder owns the RSP, so rspq and rdpq cannot run. Nothing here waits: with the RDP
 * still busy an update is left out, and the next one shows it. Busy means a list was sent and its SYNC_FULL interrupt has not come: not DP_STATUS, whose
 * busy bits stood set on the console before anything had been sent, so every update was left out and the wait on leaving a reply never ended. */
#ifndef N1_HIRES
#error N1_VIZ needs N1_HIRES
#endif
#include "t64_cells.h"
enum { VZ_X = 64, VZ_UP = 10, VZ_DOWN = 6, VZ_BASE = 12 + 10 * 15 + VZ_UP, VZ_BOARD = VZ_BASE + VZ_DOWN + 3, VZ_EXPERTS = N1_ROUTES * N1_PER };
_Static_assert(VZ_EXPERTS <= 256, "the board has 256 cells a layer");
_Static_assert(VZ_BOARD + 30 <= 12 + 10 * 20, "row 20 is the status line");
enum { VZ_DISCS_LINES = 7, VZ_DISCS_LEGEND = 9, VZ_BOARD_LINES = 11, VZ_BOARD_LEGEND = 14 };
#ifdef N1_VIEWS
static int vz_mode;
#else
#define vz_mode N1_VIZ
#endif
#define VZ_LINES (vz_mode == 4 ? VZ_DISCS_LINES : VZ_BOARD_LINES)
#define VZ_LEGEND (vz_mode == 4 ? VZ_DISCS_LEGEND : VZ_BOARD_LEGEND)
#if N1_VIZ > 1 || defined N1_VIEWS
enum { VZ_TOP = 2, VZ_LIST = 192, VZ_RUNS = 8, VZ_OFF = 255 };
typedef struct { int16_t at; uint8_t n, a, r, c, dr, dc; } vz_lamp;      /* text offset, characters, strength; where the layout has it and where it was drawn */
#endif
static struct {
#ifdef N1_VIEWS
    union {
#endif
#if N1_VIZ == 2 || defined N1_VIEWS
    uint32_t acc[5 * 256];                    /* one point per expert, aligned for the RDP */
#endif
#if N1_VIZ == 1 || defined N1_VIEWS
    struct {
        uint8_t cell[5 * 256];                /* class << 6 | visit % 64; class 3: unlit */
        uint16_t tlut[256], ramp[3][64];
    };
#endif
#ifdef N1_VIEWS
    };
#endif
#if N1_VIZ > 1 || defined N1_VIEWS
    uint8_t shape[256]; uint64_t list[VZ_LIST];
    vz_lamp lamp[129]; int full, runs; struct { uint8_t r, c, e; } run[VZ_RUNS]; float d;
#else
    uint64_t list[64];
#endif
    uint16_t unlit;
    uint16_t *fb; int pitch, on, words; uint32_t visit, skipped, ticks; float peak, sum, p, g;
} *vz __attribute__((unused));
#define VU(x) ((uint64_t)(x))
#if N1_VIZ == 1 || defined N1_VIEWS
static _Alignas(16) uint64_t vz_expert_cells[5][32];
static unsigned vz_expert_dirty;
#endif
static volatile int vz_busy;
static void vz_done(void) { vz_busy = 0; }
static void vz_wait(void) { const uint32_t t0 = TICKS_READ(); while (vz_busy && TICKS_READ() - t0 < TICKS_FROM_MS(5)) {} }   /* for an RDP that hangs */
static uint16_t vz_rgb(float r, float g, float b) { return (int)(r * 31 / 255 + .5f) << 11 | (int)(g * 31 / 255 + .5f) << 6 | (int)(b * 31 / 255 + .5f) << 1 | 1; }
static void vz_init(void) {
    const float u[3] = { 20, 28, 52 };
#ifdef N1_VIEWS
    if (!view_mem) return;
    vz = UncachedAddr(view_mem);                       /* reinitialized on every entry; the arena is shared with the lights */
#else
    if (vz) return;
    void *m = memalign(64, (sizeof *vz + 15) & ~15u); if (!m) return;
    data_cache_hit_writeback_invalidate(m, (sizeof *vz + 15) & ~15u); vz = UncachedAddr(m);
#endif
    memset(vz, 0, sizeof *vz);      /* seen by the RDP: never cached */
    vz->unlit = vz_rgb(u[0], u[1], u[2]);
#if N1_VIZ > 1 || defined N1_VIEWS
    if (vz_mode > 1) for (int t = 0; t < 16; t++) for (int s = 0; s < 16; s++) { float a = (s + .5f) / 16, b = ((t < 8 ? t : 15 - t) + .5f) / 6; if (b > 1) b = 1; vz->shape[16 * t + s] = (int)(255 * a * a * (3 - 2 * a) * b * b * (3 - 2 * b) + .5f); }
#endif
#if N1_VIZ == 1 || defined N1_VIEWS
    if (vz_mode == 1) {
        static const uint8_t c[3][3] = { { 90, 200, 255 }, { 190, 105, 40 }, { 255, 130, 50 } };
        memset(vz->cell, 0xC0, sizeof vz->cell);
        memset(vz_expert_cells, 0xC0, sizeof vz_expert_cells);
        vz_expert_dirty = 0;
        for (int k = 0; k < 3; k++) { float a = 1; for (int t = 0; t < 64; t++, a *= 0.88f) { float w = t ? 0 : 0.45f, v[3]; for (int i = 0; i < 3; i++) { float x = c[k][i] + (255 - c[k][i]) * w; v[i] = u[i] + (x - u[i]) * a; } vz->ramp[k][t] = vz_rgb(v[0], v[1], v[2]); } }
        for (int i = 0; i < 64; i++) vz->tlut[192 + i] = vz->unlit;
    }
#endif
#ifndef N1_VIEWS
    *MI_MODE = MI_WMODE_CLR_DPINT; register_DP_handler(vz_done); set_DP_interrupt(1);      /* only rdpq uses it otherwise */
#endif
#if defined SELFTEST && !defined N1_VIEWS
    debugf("VZDP,%03lx\n", (unsigned long)*DP_STATUS);      /* as found, before the first list */
#endif
}
/* the line that the columns stand on, over the full width: a reply can grow that far */
__attribute__((unused)) static void vz_line(void) { uint16_t *f = vz->fb + VZ_BASE * vz->pitch + VZ_X; for (int i = 0; i < 512; i++) f[i] = vz->unlit; }
#if N1_VIZ > 1 || defined N1_VIEWS
#define VZ_PIPE (0xE7ull << 56)
#define VZ_CC(c) (0xFCull << 56 | ((uint64_t)(c) & 0x00FFFFFFFFFFFFFFull))
#define VZ_SOM (0xEFull << 56 | SOM_CYCLE_1 | SOM_TF0_RGB | SOM_TF1_RGB | SOM_RGBDITHER_NONE | SOM_ALPHADITHER_NONE)
#define VZ_MIX (VZ_SOM | (RDPQ_BLENDER((IN_RGB, IN_ALPHA, MEMORY_RGB, INV_MUX_ALPHA)) & ~VU(1 << 15)) | SOM_BLENDING)      /* memory * (1 - alpha) + colour * alpha: cannot overflow */
#define VZ_BOX(op, x0, y0, x1, y1) (VU(op) << 56 | VU(4 * (x1)) << 44 | VU(4 * (y1)) << 32 | VU(4 * (x0)) << 12 | VU(4 * (y0)))
#define VZ_CLIP(x0, y0, x1, y1) VZ_BOX(0xED, x1, y1, x0, y0)      /* the scissor has its corners the other way round */
static void vz_send(uint64_t *q) {
    *q++ = 0xE9ull << 56; MEMORY_BARRIER(); vz_busy = 1;
    *DP_STATUS = DP_WSTATUS_RESET_XBUS_DMEM_DMA | DP_WSTATUS_RESET_FREEZE | DP_WSTATUS_RESET_FLUSH; *DP_START = PhysicalAddr(vz->list); *DP_END = PhysicalAddr(q);
}
static uint64_t *vz_screen(uint64_t *q) { *q++ = VZ_PIPE; *q++ = 0xFFull << 56 | VU(2) << 51 | VU(vz->pitch - 1) << 32 | PhysicalAddr(vz->fb); return q; }
#if N1_VIZ == 3 || defined N1_VIEWS
enum { VL_FULL = 40, VL_TIP = 63 };            /* 64 levels a colour: how brightly a busy millisecond shows, and the newest one */
typedef struct {
    uint8_t c[2][3][512]; uint16_t tlut[256];    /* colour << 6 | level: the piece being computed, the average */
    uint16_t avg[3][512]; uint8_t samples[512];
} vl_state;
#ifdef N1_VIEWS
enum { VZ_EXTRA_OFF = (sizeof *vz + 63) & ~63u };
#define vl (*(vl_state *)(view_mem + VZ_EXTRA_OFF))
static timer_link_t vl_timer;
#else
static vl_state vl A16;
static int vl_timed;
#endif
#ifdef SELFTEST
static int vl_busy[3], vl_ms; static uint8_t vl_log[512];
#endif
static volatile int vl_at; static uint32_t vl_t0; static int vl_drawn;
/* once a millisecond: bit 0 the CPU works, 1 the RSP runs, 2 it runs the experts, 3 the cartridge sends. Late (interrupts were off): the columns between get the same */
static void vl_tick(int late) {
    const uint32_t now = TICKS_READ(); (void)late; if (!vz->on || !vl_t0) return;
    const int w = n1_waits, s = (w ? 0 : 1) | (*SP_STATUS & SP_STATUS_HALTED ? 0 : uc == UC_PAIR ? 6 : 2) | (ld.busy || w == 2 ? 8 : 0); int x = (now - vl_t0) / 46875; if (x > 511) x = 511;
    int a = vl_at; while (a <= x) vl.samples[a++] = s; vl_at = a;
}
static void vz_lanes_on(void) {
    static const uint8_t c[4][3] = { { 90, 230, 130 }, { 255, 200, 80 }, { 255, 110, 40 }, { 110, 175, 255 } };
    vl_t0 = 0; vl_at = vl_drawn = 0;
#ifdef SELFTEST
    vl_ms = 0;
#endif
#ifndef N1_VIEWS
    if (!vl_timed) {
#endif
    for (int k = 0; k < 4; k++) for (int l = 0; l < 64; l++) { const float u[3] = { 20, 28, 52 }; float v[3], a = l < 48 ? l / 48.f : 1, w = l < 48 ? 0 : (l - 47) / 16.f; for (int i = 0; i < 3; i++) v[i] = u[i] + (c[k][i] - u[i]) * a, v[i] += (255 - v[i]) * w; vl.tlut[64 * k + l] = vz_rgb(v[0], v[1], v[2]); }
#ifdef N1_VIEWS
    start_timer(&vl_timer, 46875, TF_CONTINUOUS, vl_tick);
#else
        vl_timed = 1; timer_init(); new_timer(46875, TF_CONTINUOUS, vl_tick);
    }
#endif
    memset(vl.c, 0, sizeof vl.c); memset(vl.avg, 0, sizeof vl.avg); data_cache_hit_writeback(&vl, sizeof vl);
}
/* a piece starts: the one before goes into the average and stays as a shadow */
static void vz_lanes_new(void) {
    disable_interrupts(); const int n = vl_at; vl_at = 0; vl_t0 = TICKS_READ(); enable_interrupts();
    if (n > 1) { int b[3] = { 0 };
        for (int x = 0; x < 512; x++) { const int s = x < n ? vl.samples[x] : 0, on[3] = { s & 1, s >> 1 & 1, s >> 3 & 1 }, k[3] = { 0, 1 + (s >> 2 & 1), 3 };
            for (int l = 0; l < 3; l++) { b[l] += on[l]; int a = vl.avg[l][x]; a += ((on[l] ? 47 * 256 : 0) - a) / 8; vl.avg[l][x] = a; vl.c[1][l][x] = (l == 1 ? !on[1] && vl.c[1][1][x] >> 6 ? vl.c[1][1][x] >> 6 : k[1] : k[l]) << 6 | a >> 8; vl.c[0][l][x] = k[l] << 6 | (on[l] ? 12 : 0); } }
        data_cache_hit_writeback(vl.c, sizeof vl.c);
#ifdef SELFTEST
        for (int l = 0; l < 3; l++) vl_busy[l] = b[l]; vl_ms = n; memcpy(vl_log, vl.samples, 512);
#endif
    }
    vl_drawn = 0;
}
static void vz_lanes(void) {
    if (vz_busy) { vz->skipped++; return; }
    const int n = vl_at, first = vl_drawn ? vl_drawn - 1 : 0;       /* the last one drawn was the tip */
    for (int x = first; x < n; x++) { const int s = vl.samples[x], v = x == n - 1 ? VL_TIP : VL_FULL; vl.c[0][0][x] = s & 1 ? v : 0; vl.c[0][1][x] = s & 2 ? (s & 4 ? 128 : 64) | v : 0; vl.c[0][2][x] = s & 8 ? 192 | v : 0; }
    vl_drawn = n;
    /* Repaint the old tip and the new samples before the RDP reads the rows. */
    if (first < n) {
        for (int row = 0; row < 3; row++)
            data_cache_hit_writeback(vl.c[0][row] + first, n - first);
    }
    uint64_t *q = vz_screen(vz->list); *q++ = VZ_CLIP(VZ_X, VZ_BOARD, VZ_X + 512, VZ_BOARD + 30); *q++ = VZ_SOM | SOM_TLUT_RGBA16; *q++ = VZ_CC(RDPQ_COMBINER1((0, 0, 0, TEX0), (0, 0, 0, 1)));
    *q++ = 0xE6ull << 56; *q++ = 0xE8ull << 56; *q++ = 0xFDull << 56 | VU(2) << 51 | PhysicalAddr(vl.tlut); *q++ = 0xF5ull << 56 | VU(256) << 32 | VU(6) << 24; *q++ = 0xF0ull << 56 | VU(6) << 24 | (4 * 255) << 12;
    for (int k = 0; k < 2; k++) {
        *q++ = 0xE6ull << 56; *q++ = 0xE8ull << 56; *q++ = 0xFDull << 56 | VU(2) << 53 | VU(1) << 51 | VU(511) << 32 | PhysicalAddr(vl.c[k]);
        *q++ = 0xF5ull << 56 | VU(2) << 53 | VU(1) << 51 | VU(64) << 41 | VU(7) << 24; *q++ = 0xF4ull << 56 | VU(7) << 24 | (4 * 511) << 12 | 4 * 2;
        *q++ = 0xF5ull << 56 | VU(2) << 53 | VU(1) << 51 | VU(64) << 41; *q++ = 0xF2ull << 56 | (4 * 511) << 12 | 4 * 2;
        for (int l = 0; l < 3; l++) { const int y = VZ_BOARD + 10 * l + 6 * k; *q++ = VZ_BOX(0xE4, VZ_X, y, VZ_X + 512, y + (k ? 2 : 6)); *q++ = VU(32 * l) << 32 | 1024 << 16; }
        *q++ = VZ_PIPE; }
    vz_send(q);
}
#endif
#if N1_VIZ == 4 || defined N1_VIEWS
#ifndef N1_VIZ_MIRROR
#define N1_VIZ_MIRROR 1
#endif
#if N1_ROW_W != 32
#error the discs show eight rows of 32 numbers
#endif
enum { VM_N = 8, VM_ACROSS = 4, VM_W = 18, VM_PITCH = 24 };  /* discs kept; 256 cells make a disc 18 cells across, or a quarter of one with that radius */
typedef struct { uint8_t tex[VM_N][VM_W * VM_PITCH]; uint16_t tlut[256], at[256]; } vm_state;
#ifdef N1_VIEWS
#define vm (*(vm_state *)(view_mem + VZ_EXTRA_OFF))
#else
static vm_state vm A16;
#endif
static uint8_t vm_frame[VM_N + 1]; static int vm_p, vm_first, vm_due, vm_made;      /* frames on the screen (the last one: the large disc's); the piece shown, the first one of this reply, and whether a disc still has to be drawn */
static void vz_discs_on(void) {
#ifdef N1_VIEWS
    vm_made = 0;                               /* another view may have used the arena */
#endif
    if (!vm_made) { vm_made = 1; float d[VM_W * VM_W]; uint16_t o[VM_W * VM_W];
        for (int i = 0; i < VM_W * VM_W; i++) { const float c = N1_VIZ_MIRROR ? 0 : VM_W / 2, x = i % VM_W + .5f - c, y = i / VM_W + .5f - c, r = x * x + y * y; int j = i;      /* of two at the same distance the upper left one first */
            for (; j && d[j - 1] > r; j--) d[j] = d[j - 1], o[j] = o[j - 1]; d[j] = r; o[j] = i / VM_W * VM_PITCH + i % VM_W; }
        memcpy(vm.at, o, sizeof vm.at);
        for (int i = 0; i < 256; i++) { float m = ((i & 127) - 38) / 28.f; m = m < 0 ? 0 : m > 1 ? 1 : m; m *= m;      /* 38 to 66: about 0.002 to 3, where nearly all of the table's numbers are */
            vm.tlut[i] = i >> 7 ? vz_rgb(34 + 221 * m, 12 + 180 * m * m, 26 + 60 * m * m * m) : vz_rgb(10 + 60 * m * m, 14 + 170 * m, 40 + 215 * m); }
        vm.tlut[0] = t64_shade(0x0A0E1EFF, 0, 0); }
    memset(vm.tex, 0, sizeof vm.tex); data_cache_hit_writeback(&vm, sizeof vm); memset(vm_frame, 0, sizeof vm_frame); vm_first = -1; vm_due = 0;
}
/* the newest piece's rows are in: into its disc. raw: exact values of the 16-bit rows, so the top byte is the table's own */
static void vz_disc_new(int pos) {
    vm_p = pos; vm_due = 1; if (vm_first < 0) vm_first = vm_p; uint8_t *t = vm.tex[vm_p % VM_N]; const uint32_t *v = (const uint32_t *)n1_st->raw[vm_p & 3];
    for (int i = 0; i < 256; i++) { const uint32_t u = v[i]; const int e = (u >> 23 & 255) - 112; t[vm.at[i]] = (u >> 24 & 128) | (e > 30 ? 124 : e > 0 ? e << 2 | (u >> 21 & 3) : e > -2 ? (4 | (u >> 21 & 3)) >> (1 - e) : 0); }
    data_cache_hit_writeback(t, sizeof vm.tex[0]);
}
/* how many of the last pieces at q and at p are the same: 2, 3 or 4, else 0 */
static int vm_same(int q, int p, int id) { int n = 0; while (n < 4 && q - n >= 0 && n1_st->ids[q - n] == (n ? n1_st->ids[p - n] : id)) n++; return n < 2 ? 0 : n; }
static uint64_t *vm_box(uint64_t *q, int i, int k) {      /* a frame, 2 pixels and 1 line thick; the picture is twice as fine across as down */
    if (vm_frame[i] == k) return q; vm_frame[i] = k; const int big = i == VM_N, x = big ? 40 : 200 + 96 * (i % VM_ACROSS), y = big ? 112 : 112 + 50 * (i / VM_ACROSS), w = big ? 152 : 80, h = big ? 78 : 40; const uint32_t c = k == 4 ? vz_rgb(255, 200, 70) : k ? vz_rgb(120, 92, 40) : t64_shade(0x0A0E1EFF, 0, 0);
    *q++ = VZ_PIPE; *q++ = 0xF7ull << 56 | c << 16 | c; *q++ = VZ_BOX(0xF6, x, y, x + w - 1, y); *q++ = VZ_BOX(0xF6, x, y + h - 1, x + w - 1, y + h - 1); *q++ = VZ_BOX(0xF6, x, y, x + 1, y + h - 1); *q++ = VZ_BOX(0xF6, x + w - 2, y, x + w - 1, y + h - 1); return q;
}
static uint64_t *vm_disc(uint64_t *q, int x, int y, int h) {      /* h lines high, twice as many pixels wide */
#if N1_VIZ_MIRROR
    const int s = VM_W * 1024 / h, far = VM_W * 32 - 1; for (int k = 0; k < 4; k++) { const int r = k & 1, b = k >> 1; *q++ = VZ_BOX(0xE4, x + r * h, y + b * h / 2, x + (r + 1) * h, y + (b + 1) * h / 2);
        *q++ = VU(r ? 0 : far) << 48 | VU(b ? 0 : far) << 32 | VU((r ? s : -s) & 0xFFFF) << 16 | ((b ? 2 * s : -2 * s) & 0xFFFF); }
#else
    *q++ = VZ_BOX(0xE4, x, y, x + 2 * h, y + h); *q++ = VU(VM_W * 512 / h) << 16 | VM_W * 1024 / h;
#endif
    return q;
}
static void vz_discs(void) {
    if (vz_busy) { vz->skipped++; return; }      /* the next site tries again */
    vm_due = 0; const int k = vm_p % VM_N; uint64_t *q = vz_screen(vz->list); *q++ = VZ_CLIP(40, 112, 600, 202); *q++ = VZ_SOM | SOM_TLUT_RGBA16; *q++ = VZ_CC(RDPQ_COMBINER1((0, 0, 0, TEX0), (0, 0, 0, 1)));
    *q++ = 0xE6ull << 56; *q++ = 0xE8ull << 56; *q++ = 0xFDull << 56 | VU(2) << 51 | PhysicalAddr(vm.tlut); *q++ = 0xF5ull << 56 | VU(256) << 32 | VU(6) << 24; *q++ = 0xF0ull << 56 | VU(6) << 24 | (4 * 255) << 12;
    *q++ = 0xE6ull << 56; *q++ = 0xE8ull << 56; *q++ = 0xFDull << 56 | VU(2) << 53 | VU(1) << 51 | VU(VM_PITCH - 1) << 32 | PhysicalAddr(vm.tex[k]);
    *q++ = 0xF5ull << 56 | VU(2) << 53 | VU(1) << 51 | VU(VM_PITCH / 8) << 41 | VU(7) << 24; *q++ = 0xF4ull << 56 | VU(7) << 24 | (4 * (VM_PITCH - 1)) << 12 | 4 * (VM_W - 1);
    *q++ = 0xF5ull << 56 | VU(2) << 53 | VU(1) << 51 | VU(VM_PITCH / 8) << 41; *q++ = 0xF2ull << 56 | (4 * (VM_PITCH - 1)) << 12 | 4 * (VM_W - 1);
    q = vm_disc(q, 44, 115, 72); q = vm_disc(q, 204 + 96 * (k % VM_ACROSS), 114 + 50 * (k / VM_ACROSS), 36);
    *q++ = VZ_PIPE; *q++ = 0xEFull << 56 | SOM_CYCLE_FILL; int top = 0;
    for (int t = 0; t < vm_p; t++) { const int s = vm_same(t, vm_p, n1_st->ids[vm_p]); if (s > top) top = s; if (t > vm_p - VM_N && t >= vm_first) q = vm_box(q, t % VM_N, s); }
    q = vm_box(q, k, 0); q = vm_box(q, VM_N, top); vz_send(q);
}
#endif
/* a new reply: nothing exposed, no lamps but the one on the label */
static void vz_start(void) {
    vz_wait();
#if N1_VIZ == 3 || defined N1_VIEWS
    if (vz_mode == 3) vz_lanes_on();
#endif
#if N1_VIZ == 4 || defined N1_VIEWS
    if (vz_mode == 4) vz_discs_on();
#endif
#if N1_VIZ == 2 || defined N1_VIEWS
    if (vz_mode == 2) for (int i = 0; i < 5 * 256; i++) vz->acc[i] = 0x141C34FF;
#endif
    memset(vz->lamp, 0, sizeof vz->lamp); vz->lamp[128] = (vz_lamp){ 0, 5, 128, VZ_LEGEND, vz_mode == 4 ? 0 : 12, VZ_OFF, 0 }; vz->full = 1; vz->runs = 0;
}
#if N1_VIZ == 2 || defined N1_VIEWS
/* the layer as exposed so far, its new picks on top, and then those into the exposure: the list never reads what it wrote itself */
static void vz_board(int L, int fade, const uint8_t *id, const uint8_t *from) {
    static const uint32_t c[3] = { 0x1890FF20, 0xB8601020, 0xFF780820 }, now[3] = { 0xB0F0FFE0, 0xE0B080E0, 0xFFE0A0E0 };
    if (vz_busy) { vz->skipped++; return; }
    uint64_t *q = vz_screen(vz->list); const int y = VZ_BOARD + 6 * L;
    *q++ = VZ_CLIP(VZ_X, y, VZ_X + 512, y + 5); *q++ = VZ_SOM; *q++ = VZ_CC(RDPQ_COMBINER1((0, 0, 0, TEX0), (0, 0, 0, 1)));
    *q++ = 0xE6ull << 56; *q++ = 0xE8ull << 56; *q++ = 0xFDull << 56 | VU(3) << 51 | VU(127) << 32 | PhysicalAddr(vz->acc + 256 * L);
    *q++ = 0xF5ull << 56 | VU(3) << 51 | VU(32) << 41 | VU(7) << 24; *q++ = 0xF4ull << 56 | VU(7) << 24 | (4 * 127) << 12 | 4;
    *q++ = 0xF5ull << 56 | VU(3) << 51 | VU(32) << 41; *q++ = 0xF2ull << 56 | (4 * 127) << 12 | 4;
    *q++ = VZ_BOX(0xE4, VZ_X, y, VZ_X + 512, y + 5); *q++ = 256 << 16 | 1024 * 2 / 5;
    *q++ = VZ_PIPE; *q++ = VZ_MIX; *q++ = VZ_CC(RDPQ_COMBINER1((0, 0, 0, PRIM), (0, 0, 0, PRIM)));
    for (int k = 0; k < 3; k++) { *q++ = VZ_PIPE; *q++ = 0xFAull << 56 | now[k]; for (int n = 0; n < N1_TOPK; n++) if (from[n] == k) { int x = VZ_X + 4 * (id[n] & 127), v = id[n] >> 7; *q++ = VZ_BOX(0xF6, x, y + 3 * v, x + 4, y + 3 + 2 * v); } }
    *q++ = VZ_PIPE; *q++ = 0xFFull << 56 | VU(3) << 51 | VU(127) << 32 | PhysicalAddr(vz->acc); *q++ = VZ_CLIP(0, 0, 128, 10);
    if (fade) *q++ = 0xFAull << 56 | 0x141C3408, *q++ = VZ_BOX(0xF6, 0, 2 * L, 128, 2 * L + 2);
    for (int k = 0; k < 3; k++) { *q++ = VZ_PIPE; *q++ = 0xFAull << 56 | c[k]; for (int n = 0; n < N1_TOPK; n++) if (from[n] == k) { int x = id[n] & 127, v = 2 * L + (id[n] >> 7); *q++ = VZ_BOX(0xF6, x, v, x + 1, v + 1); } }
    vz_send(q);
}
#endif
/* the layout tells which text offsets each row holds (row < 0: it starts) */
static void vz_lay(int row, int st, int en) {
    if (!vz || !vz->on) return;
    for (int i = 0; i < vz->words; i++) { vz_lamp *l = vz->lamp + i; if (row < 0) l->r = VZ_OFF; else if (l->a && l->at >= st && l->at < en) l->r = row, l->c = l->at - st; }
}
/* before the cells are drawn: 1 when a lamp is no longer where it was drawn, or a new reply starts: then every row of the text is drawn again, and every lamp (runs -1) */
static int vz_moved(void) {
    if (!vz || !vz->on) return 0;
    int full = vz->full; vz->runs = 0; for (int i = 0; i < vz->words; i++) { vz_lamp *l = vz->lamp + i; if (l->dr != VZ_OFF && l->a && (l->r != l->dr || l->c != l->dc)) full = 1; }
    if (full) {
        for (int i = 0; i < vz->words; i++) vz->lamp[i].dr = VZ_OFF;
        vz->lamp[128].dr = VZ_OFF;
    }
    vz->full = 0; if (full) vz->runs = -1; return full;
}
/* a cell that was drawn: it covered the edge of a lamp beside it */
static void vz_cell(int r, int c) {
    if (!vz || !vz->on || vz->runs < 0 || r < VZ_TOP || r > VZ_LEGEND) return;
    int n = vz->runs; if (n && vz->run[n - 1].r == r && vz->run[n - 1].e == c) { vz->run[n - 1].e = c + 1; return; }
    if (n < VZ_RUNS) vz->run[n].r = r, vz->run[n].c = c, vz->run[n].e = c + 1, vz->runs = n + 1; else vz->full = 1;      /* next time everything */
}
static uint64_t *vz_glow(uint64_t *q, const vz_lamp *l, int r, int c) {
    const int x = 40 + 16 * c - 8, y = 12 + 10 * r - 3, m = x + 16 * l->n;
    *q++ = VZ_PIPE; *q++ = 0xFAull << 56 | 0xFFA02000u | l->a;
    *q++ = VZ_BOX(0xE4, x, y, m, y + 16); *q++ = 1024 << 16 | 1024;      /* the soft end, then its last column to the other end */
    *q++ = VZ_BOX(0xE4, m, y, m + 16, y + 16); *q++ = VU(15 * 32) << 48 | VU(0x10000 - 1024) << 16 | 1024; return q;
}
static uint64_t *vz_lamps_on(void) {
    uint64_t *q = vz_screen(vz->list); *q++ = VZ_MIX; *q++ = VZ_CC(RDPQ_COMBINER1((0, 0, 0, PRIM), (TEX0, 0, PRIM, 0)));
    *q++ = 0xE6ull << 56; *q++ = 0xE8ull << 56; *q++ = 0xFDull << 56 | VU(4) << 53 | VU(1) << 51 | VU(15) << 32 | PhysicalAddr(vz->shape);
    *q++ = 0xF5ull << 56 | VU(4) << 53 | VU(1) << 51 | VU(2) << 41 | VU(7) << 24; *q++ = 0xF4ull << 56 | VU(7) << 24 | (4 * 15) << 12 | 4 * 15;
    *q++ = 0xF5ull << 56 | VU(4) << 53 | VU(1) << 51 | VU(2) << 41 | 1u << 19 | 1u << 9; *q++ = 0xF2ull << 56 | (4 * 15) << 12 | 4 * 15; return q;
}
/* after the cells: the new lamps, and the edges of the others that the new cells covered */
static void vz_lamps(void) {
    if (!vz || !vz->on) return; const uint32_t t0 = TICKS_READ(); uint64_t *q = 0;
#define VZ_ROOM(n) if (!q || q > vz->list + VZ_LIST - 2 - (n)) { if (q) vz_send(q); vz_wait(); if (vz_busy) { vz->skipped++; vz->full = 1; return; } q = vz_lamps_on(); clip = 0; }
    const int words = vz->words;  /* the legend follows the active words in draw order */
    int clip = 0;
    for (int k = 0; k < vz->runs; k++) { const int r = vz->run[k].r, c = vz->run[k].c, e = vz->run[k].e; clip = 0;
        for (int i = 0; i <= words; i++) { const vz_lamp *l = vz->lamp + (i == words ? 128 : i); if (!l->a || l->dr == VZ_OFF || l->dr < r - 1 || l->dr > r + 1 || l->dc > e || l->dc + l->n < c) continue;
            VZ_ROOM(8) if (!clip) { *q++ = VZ_PIPE; *q++ = VZ_CLIP(40 + 16 * c, 12 + 10 * r, 40 + 16 * e, 22 + 10 * r); clip = 1; } q = vz_glow(q, l, l->dr, l->dc); } }
    clip = 0;
    for (int i = 0; i <= words; i++) { vz_lamp *l = vz->lamp + (i == words ? 128 : i); if (!l->a || l->dr != VZ_OFF || l->r == VZ_OFF) continue;
        VZ_ROOM(8) if (!clip) { *q++ = VZ_PIPE; *q++ = VZ_CLIP(40, 12 + 10 * VZ_TOP, 600, 22 + 10 * VZ_LEGEND); clip = 1; } q = vz_glow(q, l, l->r, l->c); l->dr = l->r; l->dc = l->c; }
    if (q) vz_send(q); vz->ticks += TICKS_READ() - t0;
}
/* the written piece's lamp: at which text offset it starts, and how many characters it shows */
static void vz_light(int at, const char *w, int len) {
    int n = 0; while (len && (*w == ' ' || *w == '\n')) w++, at++, len--;
    for (; len && *w != '\n'; w++, len--) n += (*w & 0xC0) != 0x80;
    while (n > 1 && w[-1] == ' ') w--, n--;
    int a = (int)(vz->d * vz->d * 128 + .5f); vz->lamp[vz->words] = (vz_lamp){ at, n, n && a >= 8 ? a : 0, VZ_OFF, 0, VZ_OFF, 0 };
}
#endif
#if N1_VIZ == 1 || defined N1_VIEWS
static void vz_draw(void) {
    if (vz_busy) { vz->skipped++; return; }
    /* The CPU keeps a private copy until SYNC_FULL releases the texture. */
    for (int layer = 0; layer < 5; layer++) {
        if (!(vz_expert_dirty & (1u << layer))) continue;
        void *texels = CachedAddr(vz->cell + 256 * layer);
        memcpy(texels, vz_expert_cells[layer], sizeof vz_expert_cells[layer]);
        data_cache_hit_writeback_invalidate(texels, sizeof vz_expert_cells[layer]);
    }
    vz_expert_dirty = 0;
    uint16_t *palette = CachedAddr(vz->tlut);
    const uint32_t visit = vz->visit;
    for (int k = 0; k < 3; k++) {
        const uint16_t *r = CachedAddr(vz->ramp[k]);
        uint32_t *o = (uint32_t *)(palette + 64 * k);
        for (int t = 0; t < 64; t += 2)
            *o++ = (uint32_t)r[(visit - t) & 63] << 16 | r[(visit - t - 1) & 63];
    }
    data_cache_hit_writeback_invalidate(palette, 3 * sizeof vz->ramp[0]);
    uint64_t *q = vz->list; const uint64_t pipe = 0xE7ull << 56, load = 0xE6ull << 56, tile = 0xE8ull << 56;
    *q++ = pipe; *q++ = 0xFFull << 56 | VU(2) << 51 | VU(vz->pitch - 1) << 32 | PhysicalAddr(vz->fb);
    *q++ = 0xEDull << 56 | VU(4 * 640) << 12 | 4 * 240;
    *q++ = 0xEFull << 56 | SOM_CYCLE_1 | SOM_TF0_RGB | SOM_TF1_RGB | SOM_RGBDITHER_NONE | SOM_ALPHADITHER_NONE | SOM_TLUT_RGBA16;
    *q++ = 0xFCull << 56 | (VU(8) << 52 | VU(16) << 47 | VU(7) << 44 | VU(7) << 41 | VU(8) << 37 | VU(16) << 32 | VU(8) << 28 | VU(8) << 24 | VU(7) << 21 | VU(7) << 18 | 1u << 15 | 7u << 12 | 1u << 9 | 1u << 6 | 7u << 3 | 1u);      /* the texture as it is */
    *q++ = load; *q++ = tile; *q++ = 0xFDull << 56 | VU(2) << 51 | PhysicalAddr(vz->tlut); *q++ = 0xF5ull << 56 | VU(256) << 32 | VU(6) << 24; *q++ = 0xF0ull << 56 | VU(6) << 24 | (4 * 255) << 12;
    *q++ = load; *q++ = tile; *q++ = 0xFDull << 56 | VU(4) << 53 | VU(1) << 51 | VU(127) << 32 | PhysicalAddr(vz->cell);
    *q++ = 0xF5ull << 56 | VU(4) << 53 | VU(1) << 51 | VU(16) << 41 | VU(7) << 24; *q++ = 0xF4ull << 56 | VU(7) << 24 | (4 * 127) << 12 | 4 * 9;
    *q++ = 0xF5ull << 56 | VU(2) << 53 | VU(1) << 51 | VU(16) << 41; *q++ = load; *q++ = 0xF2ull << 56 | (4 * 127) << 12 | 4 * 9;
    for (int L = 0; L < 5; L++) { int y = VZ_BOARD + 6 * L; *q++ = 0xE4ull << 56 | VU(4 * (VZ_X + 512)) << 44 | VU(4 * (y + 5)) << 32 | (4 * VZ_X) << 12 | 4 * y; *q++ = VU(64 * L) << 32 | 256 << 16 | 1024 * 2 / 5; }
    *q++ = 0xE9ull << 56; MEMORY_BARRIER(); vz_busy = 1;
    *DP_STATUS = DP_WSTATUS_RESET_XBUS_DMEM_DMA | DP_WSTATUS_RESET_FREEZE | DP_WSTATUS_RESET_FLUSH; *DP_START = PhysicalAddr(vz->list); *DP_END = PhysicalAddr(q);
}
#endif
/* called at every N1_SITE: at site s + 1 the loader still holds what it did for visit s */
static void viz_site(int i) {
    if (!vz || !vz->on) return;
    const uint32_t t0 = TICKS_READ();
#if N1_VIZ == 3 || defined N1_VIEWS
    if (vz_mode == 3) {
        if (i == -2) vz_lanes_new();
        if (i < 99) vz_lanes();
        vz->ticks += TICKS_READ() - t0;
        return;
    }
#endif
#if N1_VIZ == 4 || defined N1_VIEWS
    if (vz_mode == 4) {
        if (i == -1) vz_disc_new(n1_st->n - 1);              /* the second dense layer starts after reading the rows */
        if (vm_due) vz_discs();
        vz->ticks += TICKS_READ() - t0;
        return;
    }
#endif
#if N1_VIZ < 3 || defined N1_VIEWS
    if (i < 1 || i > N1_SITES) return;
    const int s = i - 1, L = s % 5;
#if N1_VIZ == 2 || defined N1_VIEWS
    if (vz_mode == 2) {
        uint8_t id[N1_TOPK], from[N1_TOPK]; for (int n = 0; n < N1_TOPK; n++) id[n] = ex.ids[s][ex.rank[n]], from[n] = !ex.item[n] ? 0 : ex.item[n] <= ex_cut ? 1 : 2;
        vz_board(L, s < 5, id, from);
    }
#endif
#if N1_VIZ == 1 || defined N1_VIEWS
    if (vz_mode == 1) {
        uint64_t *c = vz_expert_cells[L];
        const uint32_t v = ++vz->visit;
        const uint64_t visit_bytes = 0x0101010101010101ull * (0x80 | (v & 63));
        for (int j = 0; j < 32; j++) {
            const uint64_t cells = c[j];
            if (cells == 0xC0C0C0C0C0C0C0C0ull) continue;
            /* A guard bit keeps the subtraction within each byte. Ages wrap at 64. */
            const uint64_t ages = (visit_bytes - (cells & 0x3F3F3F3F3F3F3F3Full)) & 0x3F3F3F3F3F3F3F3Full;
            const uint64_t expired = (ages + 0x5151515151515151ull) & 0x8080808080808080ull;
            if (!expired) continue;
            const uint64_t mask = expired | (expired - (expired >> 7));
            c[j] = (cells & ~mask) | (mask & 0xC0C0C0C0C0C0C0C0ull);
        }
        for (int n = 0; n < N1_TOPK; n++) { int k = !ex.item[n] ? 0 : ex.item[n] <= ex_cut ? 1 : 2; ((uint8_t *)c)[ex.ids[s][ex.rank[n]]] = k << 6 | (v & 63); }
        vz_expert_dirty |= 1u << L;
        vz_draw();
    }
#endif
    vz->ticks += TICKS_READ() - t0;
#endif
}
/* before the sampler changes y: its largest value and the sum of e^(y - largest); what is more than 8 below adds under 2%. best: where the largest is, -1 not known (a fact card changed y) */
static void viz_look(const float *y, int best) {
    if (!vz) return; const uint32_t t0 = TICKS_READ(); float m = y[best < 0 ? 0 : best], t = 0, t2 = 0; if (best < 0) for (int i = 1; i < 2048; i++) if (y[i] > m) m = y[i];
    const float lo = m - 8.f; for (int i = 0; i < 2048; i++) if (y[i] > lo) { float e = n1_exp(y[i] - m); t += e; t2 += e * e; } vz->peak = m; vz->sum = t;
#if N1_VIZ > 1 || defined N1_VIEWS
    vz->d = 1 - t2 / (t * t);
#endif
    (void)t2; vz->ticks += TICKS_READ() - t0;
}
/* the written piece: y after the sampler, whose repetition penalty is taken off again */
static void viz_word(const float *y, int t, const int16_t *hist, int n, float rep, int at, const char *w, int len) {
    if (!vz || !vz->on || vz->words >= 128) return; const uint32_t t0 = TICKS_READ();
#if N1_VIZ > 1 || defined N1_VIEWS
    if (vz_mode > 1) vz_light(at, w, len);
#else
    (void)at; (void)w; (void)len;
#endif
    float v = y[t]; if (rep != 1.f) for (int i = 0; i < n; i++) if (hist[i] == t) { v = v > 0 ? v * rep : v / rep; break; }
    float p = n1_exp(v - vz->peak) / vz->sum, g = n1_seen.gate < 0 ? 0 : n1_seen.gate; if (p > 1) p = 1; vz->p = p; vz->g = g;
    if (vz_mode == 4) {
        vz->words++;
    } else {
    int up = (int)(p * VZ_UP + .5f), down = (int)(g * VZ_DOWN + .5f); if (!up) up = 1;
    const uint16_t bg = t64_shade(0x0A0E1EFF, 0, 0); uint16_t *f = vz->fb + (VZ_BASE - VZ_UP) * vz->pitch + VZ_X + 4 * vz->words++;
    for (int y = VZ_UP; y > -VZ_DOWN - 1; y--, f += vz->pitch) { uint16_t c = y > 0 ? y <= up ? vz_rgb(60 + 6 * y, 150 + 7 * y, 80 + 6 * y) : bg : !y ? vz->unlit : -y <= down ? vz_rgb(255, 215 + 6 * y, 94 + 6 * y) : bg; f[0] = f[1] = f[2] = c; f[3] = y ? bg : c; }
    }
    vz->ticks += TICKS_READ() - t0;
}
#ifdef SELFTEST   /* called with the PI free */
static void viz_log(void) {
#if N1_VIZ > 1 || defined N1_VIEWS
    if (vz_mode > 1 && vz && vz->on && vz->words) debugf("VZD %d d=%.4f a=%d n=%d\n", vz->words, vz->d, vz->lamp[vz->words - 1].a, vz->lamp[vz->words - 1].n);
#endif
#if N1_VIZ == 3 || defined N1_VIEWS
    if (vz_mode == 3 && vz && vz->on && vl_ms) debugf("VZL %d %d %d %d\n", vl_ms, vl_busy[0], vl_busy[1], vl_busy[2]);      /* of the piece before: samples, and of them busy */
#ifdef VL_LOG
    if (vz_mode == 3 && vz && vz->on && vl_ms) { static char h[513]; for (int i = 0; i < 512; i++) h[i] = i < vl_ms ? 'A' + vl_log[i] : '-'; h[512] = 0; debugf("VLS %s\n", h); }
#endif
#endif
    if (vz && vz->on && vz->words) debugf("VZ %d p=%.4f gate=%.4f skipped=%lu us=%.0f\n", vz->words, vz->p, vz->g, (unsigned long)vz->skipped, vz->ticks / 46.875f), vz->ticks = 0; }
#endif
