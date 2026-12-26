/* n1_lights.h: "Northern Lights", a full-width live picture for 640 x 240, 16 bit, one frame buffer, drawn by the RDP from lists the CPU writes (the RSP is never used).
 * Everything that shines is data the decoder already holds:
 *   curtains  three strips of 512 raw numbers, one byte each, the brightness of 512 rays: the scores of the 2,048 pieces (far, violet; the strongest of each four), the
 *             row numbers read from the memory table (middle, blue; 256, mirrored) and the running state (front, green). New values flow in over about eight frames.
 *   stars     every expert has a place in the sky. Those of the last 15 visits shine, the newest white; fading: blue = was in RAM, orange = came from the cartridge.
 *   trees     one spruce per written piece, 5 pixels apart: 128 pieces fill the shore. Its height is the probability of that piece.
 *   lantern   where the next tree will stand.
 *   water     the two front curtains upside down; the dark ripples are 256 raw bytes of the newest expert's weights.
 * The sway of the curtains is decoration (three sines); so are the colours of sky and water.
 * No second buffer and no copy: the picture is painted behind the beam, in three bands from the top. vn_frame() writes the lists (main program), vn_kick() starts them from an
 * interrupt when the beam is at line VN_LINE (vn_blank does that); each list's SYNC_FULL interrupt starts the next one. A frame that is not ready, or still being drawn, is left out. */
#ifndef N1_LIGHTS_H
#define N1_LIGHTS_H
#include <malloc.h>
#include <string.h>
#include <math.h>
enum { VN_SEGS = 20, VN_SEGW = 640 / VN_SEGS, VN_VISITS = 15, VN_PICKS = 32, VN_TREES = 128, VN_LAYERS = 3, VN_MIRRORS = 2, VN_GROW = 4 };
#pragma GCC push_options
#pragma GCC optimize ("Os")      /* 25 KB of program or less in place of an expert: only what runs often is built for speed */
#define VNU(x) ((uint64_t)(x))
#define VN_PIPE (0xE7ull << 56)
#define VN_LOAD (0xE6ull << 56)
#define VN_TILE (0xE8ull << 56)
#define VN_FULL (0xE9ull << 56)
#define VN_CC(c) (0xFCull << 56 | (VNU(c) & 0x00FFFFFFFFFFFFFFull))
#define VN_BASE (0xEFull << 56 | SOM_TF0_RGB | SOM_TF1_RGB | SOM_ALPHADITHER_NONE)
#define VN_FILL (VN_BASE | SOM_CYCLE_FILL)
#define VN_SHADE (VN_BASE | SOM_CYCLE_1 | SOM_RGBDITHER_BAYER)
#define VN_FLAT (VN_BASE | SOM_CYCLE_1 | SOM_RGBDITHER_NONE)
#define VN_OVER (1ull << 22 | 1ull << 20 | SOM_BLENDING | SOM_READ_ENABLE)      /* colour * a + memory * (1 - a): cannot overflow */
#define VN_MIX1 (VN_BASE | SOM_CYCLE_1 | SOM_SAMPLE_BILINEAR | SOM_RGBDITHER_BAYER | VN_OVER)
#define VN_MIX2 (VN_BASE | SOM_CYCLE_2 | SOM_SAMPLE_BILINEAR | SOM_RGBDITHER_BAYER | 3ull << 26 | 2ull << 18 | 1ull << 20 | SOM_BLENDING | SOM_READ_ENABLE)      /* first pass: nothing; second: the same mix */
#define VN_RAYS VN_CC(RDPQ_COMBINER2((0, 0, 0, TEX1), (TEX0, 0, TEX1, 0), (0, 0, 0, COMBINED), (COMBINED, 0, PRIM, 0)))      /* colour by height; alpha = ray * height * layer */
#define VN_STAIN VN_CC(RDPQ_COMBINER1((0, 0, 0, PRIM), (TEX0, 0, PRIM, 0)))
#define VN_BOX(op, x0, y0, x1, y1) (VNU(op) << 56 | VNU(4 * (x1)) << 44 | VNU(4 * (y1)) << 32 | VNU(4 * (x0)) << 12 | VNU(4 * (y0)))
#define VN_CLIP(x0, y0, x1, y1) VN_BOX(0xED, x1, y1, x0, y0)
#define VN_PRIM(rgba) (0xFAull << 56 | (uint32_t)(rgba))
#define VN_IMAGE(fmt, size, w, p) (0xFDull << 56 | VNU(fmt) << 53 | VNU(size) << 51 | VNU((w) - 1) << 32 | PhysicalAddr(p))
#define VN_SET(fmt, size, line, tmem, tile, low) (0xF5ull << 56 | VNU(fmt) << 53 | VNU(size) << 51 | VNU(line) << 41 | VNU(tmem) << 32 | VNU(tile) << 24 | (low))
#define VN_AREA(op, tile, w, h) (VNU(op) << 56 | VNU(tile) << 24 | VNU(4 * ((w) - 1)) << 12 | VNU(4 * ((h) - 1)))
enum { VN_CURTAIN_W = 14 + 12 * VN_SEGS, VN_STAR_W = VN_PICKS + 4, VN_TREE_W = 4,
       VN_SKY_W = 32 + VN_VISITS * VN_STAR_W, VN_LIGHT_W = 6 + VN_LAYERS * VN_CURTAIN_W, VN_LOW_W = 24, VN_SHORE_W = 72 + VN_MIRRORS * VN_CURTAIN_W + VN_TREES * (VN_TREE_W + 1) };
typedef struct {
    uint32_t ramp[VN_LAYERS][64][2]; uint8_t ray[VN_LAYERS][512], ripple[256], glow[256];
    uint64_t sky[VN_SKY_W], light[VN_LIGHT_W], low[VN_LOW_W], shore[VN_SHORE_W];
} vn_dma;                                               /* what the RDP reads: uncached */
typedef struct {
    uint64_t want[VN_LAYERS][64];                       /* where the rays are going */
    vn_dma *d; uint16_t *fb; int pitch, y0, y1, hz, cut, visit, trees, grow; uint32_t age[VN_VISITS]; uint8_t ram[VN_VISITS];
    uint64_t *seg[VN_LAYERS], *mir[VN_MIRRORS], *star, *tree, *streak, *lamp, *rip, *prim[VN_LAYERS], *mprim[VN_MIRRORS]; float p[VN_TREES]; int flare[VN_LAYERS], mean[VN_LAYERS];
    struct { uint32_t from, to; } job[5]; uint32_t ph[VN_LAYERS][6], ms; uint32_t frames, skipped, ticks, t_kick, t_draw;
} vn_state_t;
#ifdef N1_VIEWS
/* The combined demo puts the state, sine table and uncached DMA lists in one arena. Only the active view uses it. */
static vn_state_t *vn_state;
#define vn (*vn_state)
static int16_t (*vn_sin_state)[257];
#define vn_sin (*vn_sin_state)
#else
static vn_state_t vn __attribute__((aligned(16)));
static int16_t vn_sin[257];
#endif
static volatile int vn_stage = -1, vn_ready;            /* the list being drawn, -1 none; a frame is written and waits for the beam */
/* a sine, +-16384; 2^32 is a whole turn, so a phase that runs for hours wraps by itself */
static inline int vn_wave(uint32_t ph) { const int i = ph >> 24, a = vn_sin[i]; return a + ((vn_sin[i + 1] - a) * (int)(ph >> 16 & 255) >> 8); }
#define VN_TURN(x) ((uint32_t)(int64_t)((x) * 4294967296.))
#define VN_MS(hz) ((uint32_t)(int64_t)((hz) * 4294967.296))      /* turns a second, as phase a millisecond */
/* hem, height and sway in 1/256 of the sky's height; fold in rays; rays a segment; speed in 1/256; opacity; colours: top, middle, hem */
static const struct { int16_t base, high, sway, fold, dens, rate, a; uint32_t top, mid, low; } VN_L[VN_LAYERS] = {
    { 125, 132, 20, 26, 14, 156, 200, 0x4818B0, 0xC028C0, 0xFF5088 }, { 172, 150, 26, 34, 12, 212, 225, 0x4018C0, 0x1078F0, 0x40F0FF }, { 215, 190, 31, 44, 10, 256, 250, 0x7020C8, 0x08D870, 0x98FF78 } };
#define VN_LINE_TICKS 2979      /* a line of an NTSC picture, 63.56 us */
#ifdef VN_LOG
static uint16_t vn_log[5]; static uint32_t vn_px[4];      /* the line of the beam as each list starts; pixels: written, mixed with one texture, with two, the last in the first band */
#define VN_PX(i, w, h) (vn_px[i] += (w) * (h))
#else
#define VN_PX(i, w, h) ((void)0)
#endif
static void vn_send(int s) { if (s < 0) return; vn_stage = s; MEMORY_BARRIER();
#ifdef VN_LOG
    vn_log[s] = *(volatile uint32_t *)0xA4400010 >> 1;
#endif
    *DP_STATUS = DP_WSTATUS_RESET_XBUS_DMEM_DMA | DP_WSTATUS_RESET_FREEZE | DP_WSTATUS_RESET_FLUSH; *DP_START = vn.job[s].from; *DP_END = vn.job[s].to; }
static timer_link_t vn_t[2];      /* not new_timer: that allocates, and these start in interrupts */
static void vn_later(int o) { (void)o; if (vn_stage >= 0) vn_send(vn_stage); }
/* SYNC_FULL: the next list. The second band and the water wait until the beam has left them, should the RDP be faster than the beam */
static void vn_done(void) {
    if (vn_stage < 0) return; if (vn_stage == 4) { vn_stage = -1; vn.t_draw = TICKS_READ() - vn.t_kick; vn.frames++; return; }
    const int s = ++vn_stage, wait = s == 2 ? vn.hz - vn.cut : s == 4 ? vn.y1 - vn.cut : 0, left = wait * VN_LINE_TICKS - (int)(TICKS_READ() - vn.t_kick);
    if (wait && left > 500) start_timer(&vn_t[0], left, TF_ONE_SHOT, vn_later); else vn_send(s); }
/* from an interrupt, with the beam at VN_LINE: it has left the first band */
#define VN_LINE (vn.cut)
static void vn_kick(void) { if (!vn_ready || vn_stage >= 0) return; vn_ready = 0; vn.t_kick = TICKS_READ(); vn_send(0); }
static int vn_mix8(int a, int b, float w) { return (int)(a + (b - a) * w + .5f); }
static uint32_t vn_mixc(uint32_t a, uint32_t b, float w) { return (uint32_t)vn_mix8(a >> 16 & 255, b >> 16 & 255, w) << 24 | vn_mix8(a >> 8 & 255, b >> 8 & 255, w) << 16 | vn_mix8(a & 255, b & 255, w) << 8; }
/* register_VI_handler(vn_blank), after timer_init and vn_init: the interrupt comes at the vertical blank, 17.5 lines before the top of the picture (NTSC) */
static void vn_beam(int o) { (void)o; vn_kick(); }
static void vn_blank(void) { if (vn_ready && vn_stage < 0) start_timer(&vn_t[1], (VN_LINE + 18) * VN_LINE_TICKS, TF_ONE_SHOT, vn_beam); }
/* a rectangle with any affine colour or texture: a "triangle" whose sides are upright. k: 2 texture, 4 shade */
static uint64_t *vn_quad(uint64_t *q, int k, int x0, int y0, int x1, int y1) {
    *q++ = VNU(8 | k) << 56 | 1ull << 55 | VNU(4 * y1) << 32 | VNU(4 * y1) << 16 | VNU(4 * y0); *q++ = VNU(x1) << 48; *q++ = VNU(x0) << 48; *q++ = VNU(x1) << 48; return q; }
#define VN_HI(v) (VNU((v)[0] >> 16 & 0xFFFF) << 48 | VNU((v)[1] >> 16 & 0xFFFF) << 32 | VNU((v)[2] >> 16 & 0xFFFF) << 16)
#define VN_LO(v) (VNU((v)[0] & 0xFFFF) << 48 | VNU((v)[1] & 0xFFFF) << 32 | VNU((v)[2] & 0xFFFF) << 16)
/* sky or water behind everything: colour a at line ya to b at yb */
static uint64_t *vn_back(uint64_t *q, int y0, int y1, uint32_t a, int ya, uint32_t b, int yb) {
    *q++ = VN_PIPE; *q++ = VN_SHADE; *q++ = VN_CC(RDPQ_COMBINER1((0, 0, 0, SHADE), (0, 0, 0, 1))); q = vn_quad(q, 4, 0, y0, 640, y1); int32_t c[3], d[3];
    for (int i = 0; i < 3; i++) { const int s = 16 - 8 * i, u = a >> s & 255, v = b >> s & 255; d[i] = (v - u) * 65536 / (yb - ya); c[i] = (u << 16) + d[i] * (y0 - ya); }
    *q++ = VN_HI(c) | 255; *q++ = 0; *q++ = VN_LO(c); *q++ = 0; *q++ = VN_HI(d); *q++ = VN_HI(d); *q++ = VN_LO(d); *q++ = VN_LO(d); return q; }
static int vn_tall(int k) { return VN_L[k].high * (vn.hz - vn.y0) >> 8; }
static int vn_slope(int k) { return (64 << 13) / vn_tall(k); }      /* colour rows a line, 13 fraction bits: 64 over the height */
/* one curtain, in the sky or in the water: its rays and its colours into TMEM, then its segments */
static uint64_t *vn_hang(uint64_t *q, int k, int wat, uint64_t **prim, uint64_t **seg) {
    vn_dma *d = vn.d; *q++ = VN_LOAD; *q++ = VN_TILE; *q++ = VN_IMAGE(4, 1, 512, d->ray[k]); *q++ = VN_SET(4, 1, 64, 0, 7, 0); *q++ = VN_AREA(0xF4, 7, 512, 1);
    *q++ = VN_LOAD; *q++ = VN_IMAGE(0, 3, 2, d->ramp[k]); *q++ = VN_SET(0, 3, 1, 64, 6, 0); *q++ = VN_AREA(0xF4, 6, 2, 64);
    *q++ = VN_SET(4, 1, 64, 0, 0, 1u << 19 | 9u << 4); *q++ = VN_AREA(0xF2, 0, 512, 1); *q++ = VN_SET(0, 3, 1, 64, 1, 1u << 19 | 1u << 9); *q++ = VN_AREA(0xF2, 1, 2, 64);
    *prim = q; *q++ = VN_PRIM(0xFFFFFFFF); *seg = q; const int dt = vn_slope(k) * (wat ? -512 : 256); const int32_t dy[3] = { 0, dt, 0 };
    for (int i = 0; i < VN_SEGS; i++) { q = vn_quad(q, 2, i * VN_SEGW, 0, (i + 1) * VN_SEGW, 0); memset(q, 0, 32); q[4] = q[5] = VN_HI(dy); q[6] = q[7] = VN_LO(dy); q += 8; } return q; }      /* vn_frame writes words 0 and 4 to 7 of each */
/* the fixed parts of all lists, for a picture from line y0 to y1 of this buffer. Not while a frame is drawn. 0: a list is too long */
static int vn_scene(uint16_t *fb, int pitch, int y0, int y1) {
    vn_dma *d = vn.d; const int h = y1 - y0, hz = y0 + h * 7 / 10, cut = y0 + h * 21 / 50; vn.fb = fb; vn.pitch = pitch; vn.y0 = y0; vn.y1 = y1; vn.hz = hz; vn.cut = cut; vn_ready = 0; memset(vn.age, 0, sizeof vn.age);
    uint64_t *q = d->sky; int ok = 1;
    *q++ = VN_PIPE; *q++ = 0xFFull << 56 | VNU(2) << 51 | VNU(pitch - 1) << 32 | PhysicalAddr(fb); *q++ = VN_CLIP(0, y0, 640, cut); q = vn_back(q, y0, cut, 0x05061A, y0, 0x0C2A40, hz);
    *q++ = VN_PIPE; *q++ = VN_FILL; vn.star = q; memset(q, 0, 8 * VN_VISITS * VN_STAR_W); q += VN_VISITS * VN_STAR_W; *q++ = VN_FULL; vn.job[0].from = PhysicalAddr(d->sky); vn.job[0].to = PhysicalAddr(q); ok &= q <= d->sky + VN_SKY_W;
    q = d->light; *q++ = VN_PIPE; *q++ = VN_MIX2; *q++ = VN_RAYS; for (int k = 0; k < VN_LAYERS; k++) q = vn_hang(q, k, 0, vn.prim + k, vn.seg + k);
    *q++ = VN_FULL; vn.job[1].from = vn.job[3].from = PhysicalAddr(d->light); vn.job[1].to = vn.job[3].to = PhysicalAddr(q); ok &= q <= d->light + VN_LIGHT_W;      /* sent twice: the scissor of the list before it stays */
    q = d->low; *q++ = VN_PIPE; *q++ = VN_CLIP(0, cut, 640, hz); q = vn_back(q, cut, hz, 0x05061A, y0, 0x0C2A40, hz); *q++ = VN_FULL; vn.job[2].from = PhysicalAddr(d->low); vn.job[2].to = PhysicalAddr(q); ok &= q <= d->low + VN_LOW_W;
    /* the last list: water, the curtains in it, ripples, trees, lantern */
    q = d->shore; *q++ = VN_PIPE; *q++ = VN_CLIP(0, y0, 640, y1); q = vn_back(q, hz, y1, 0x0A2438, hz, 0x03040E, y1); *q++ = VN_PIPE; *q++ = VN_MIX2; *q++ = VN_RAYS;
    for (int k = 0; k < VN_MIRRORS; k++) q = vn_hang(q, VN_LAYERS - VN_MIRRORS + k, 1, vn.mprim + k, vn.mir + k);
    *q++ = VN_PIPE; *q++ = VN_FLAT | VN_OVER; *q++ = VN_CC(RDPQ_COMBINER1((0, 0, 0, PRIM), (0, 0, 0, PRIM))); *q++ = VN_PRIM(0x02060EB0); vn.streak = q; memset(q, 0, 8 * VN_TREES); q += VN_TREES;
    *q++ = VN_PIPE; *q++ = VN_MIX1; *q++ = VN_STAIN; *q++ = VN_LOAD; *q++ = VN_TILE; *q++ = VN_IMAGE(4, 1, 4, d->ripple); *q++ = VN_SET(4, 1, 1, 0, 7, 0); *q++ = VN_AREA(0xF4, 7, 4, 64);
    *q++ = VN_SET(4, 1, 1, 0, 0, 6u << 14 | 2u << 4); *q++ = VN_AREA(0xF2, 0, 4, 64); *q++ = VN_PRIM(0x02040CC0); vn.rip = q; memset(q, 0, 32); q += 4;
    *q++ = VN_PIPE; *q++ = VN_FLAT; *q++ = VN_CC(RDPQ_COMBINER1((0, 0, 0, PRIM), (0, 0, 0, 1))); *q++ = VN_PRIM(0x02060CFF); *q++ = VN_BOX(0xF6, 0, hz - 1, 640, hz + 1); vn.tree = q; memset(q, 0, 8 * VN_TREES * VN_TREE_W); q += VN_TREES * VN_TREE_W;
    *q++ = VN_PIPE; *q++ = VN_MIX1; *q++ = VN_STAIN; *q++ = VN_LOAD; *q++ = VN_TILE; *q++ = VN_IMAGE(4, 1, 16, d->glow); *q++ = VN_SET(4, 1, 2, 0, 7, 0); *q++ = VN_AREA(0xF4, 7, 16, 16);
    *q++ = VN_SET(4, 1, 2, 0, 0, 1u << 19 | 1u << 9); *q++ = VN_AREA(0xF2, 0, 16, 16); vn.lamp = q; memset(q, 0, 48); q += 6; *q++ = VN_FULL; vn.job[4].from = PhysicalAddr(d->shore); vn.job[4].to = PhysicalAddr(q);
    return ok && q <= d->shore + VN_SHORE_W;
}
static int vn_init(void) {
#ifdef N1_VIEWS
    if (!view_mem) return 0;
    vn_state = (vn_state_t *)view_mem;
    size_t off = ((sizeof vn + 15) & ~15u) + ((sizeof vn_sin + 15) & ~15u);
    vn_sin_state = (int16_t (*)[257])(view_mem + ((sizeof vn + 15) & ~15u));
    uint8_t *m = view_mem + ((off + 63) & ~63u);
#else
    void *m = memalign(64, sizeof(vn_dma)); if (!m) return 0;
#endif
    data_cache_hit_writeback_invalidate(m, sizeof(vn_dma)); memset(&vn, 0, sizeof vn); for (int k = 0; k < VN_LAYERS; k++) vn.ph[k][0] = k * VN_TURN(.31), vn.ph[k][1] = k * VN_TURN(.17), vn.ph[k][3] = k * VN_TURN(.4), vn.mean[k] = 124 * 16; vn.d = UncachedAddr(m); memset(vn.d, 0, sizeof(vn_dma));
    { float a = 0, b = 16384; for (int i = 0; i < 257; i++) { vn_sin[i] = (int)a; const float t = a * .99969882f + b * .02454123f; b = b * .99969882f - a * .02454123f; a = t; } }      /* turned by 1/256 each time: sinf would add 5 KB of library */
    for (int k = 0; k < VN_LAYERS; k++) for (int i = 0; i < 64; i++) {      /* row 0: the top of the rays, 57 the hem, 63: below it */
        const float u = i / 57.f; const uint32_t c = u < .72f ? vn_mixc(VN_L[k].top, VN_L[k].mid, u / .72f) : vn_mixc(VN_L[k].mid, VN_L[k].low, u > 1 ? 1 : (u - .72f) / .28f);
        const float a = i > 57 ? (63 - i) / 6.f : u * u * (.35f + .65f * u); vn.d->ramp[k][i][0] = vn.d->ramp[k][i][1] = c | (int)(a * 255); }
    for (int i = 0; i < 256; i++) { const float x = (i % 16 - 7.5f) / 7.5f, y = (i / 16 - 7.5f) / 7.5f, r = 1 - sqrtf(x * x + y * y); ((volatile uint8_t *)vn.d->glow)[i] = r > 0 ? (int)(255 * r * r) : 0; }
    return 1;
}
/* ---- what the decoder tells it. None of it waits, except vn_picks for the first list */
/* n (256 or 512) raw binary32 numbers to 512 rays: the size of a number on a logarithmic scale, 16 steps an octave, from 1.5 octaves below their mean (that of the call before) to 2.5 above. Integers only */
static void vn_rays(int k, const float *x, int n) {
    const uint32_t *u = (const uint32_t *)x; uint8_t *w = (uint8_t *)vn.want[k]; const int lo = vn.mean[k] - 24; int sum = 0;
    for (int i = 0; i < n; i++) { int b = u[i] << 1 >> 20; sum += b; b -= lo; b = b < 0 ? 0 : b > 63 ? 63 : b; b = b * b >> 4; w[i] = b; if (n < 512) w[511 - i] = b; }
    vn.mean[k] = sum / n; vn.flare[k] = 64;
}
/* the 2,048 scores and the largest of them: the strongest of each four, down to 12 below it */
static void vn_scores(const float *y, float top) {
    uint8_t *w = (uint8_t *)vn.want[0]; const float a = 1 - top * (1 / 12.f), g = 1 / 12.f;
    for (int i = 0; i < 512; i++, y += 4) { float b = y[0], c = y[2]; if (y[1] > b) b = y[1]; if (y[3] > c) c = y[3]; if (c > b) b = c; b = a + b * g; w[i] = b > 0 ? (int)(b * b * 255) : 0; } vn.flare[0] = 64; }
static uint64_t vn_star(int L, int e) { uint32_t h = (uint32_t)(256 * L + e + 1) * 2654435761u; h ^= h >> 15; h *= 0x85EBCA6Bu; h ^= h >> 13;
    const int x = 2 + (h & 0xFFFF) * 634 / 65536, y = vn.y0 + 1 + (int)((h >> 16) * (uint32_t)(vn.cut - vn.y0 - 3) >> 16); return VN_BOX(0xF6, x, y, x + 1, y); }
/* the experts of one visit: layer, their numbers, from: 0 for each that was in RAM; weights: 256 raw bytes of one of them */
static void vn_picks(int L, const int16_t *id, const uint8_t *from, const void *weights) {
    const uint32_t t0 = TICKS_READ(); while (!vn_stage) if (TICKS_READ() - t0 > TICKS_FROM_MS(3)) return;      /* the list with the stars is being read: well under a millisecond, or the RDP hangs */
    const int v = vn.visit++ % VN_VISITS; uint64_t *q = vn.star + v * VN_STAR_W, *a = q + 2; int n = 0;
    q[0] = VN_PIPE; q[1] = 0; for (int i = 0; i < VN_PICKS; i++) if (!from[i]) a[n++] = vn_star(L, id[i]);
    a += n; *a++ = VN_PIPE; *a++ = 0; for (int i = 0; i < VN_PICKS; i++) if (from[i]) *a++ = vn_star(L, id[i]);
    vn.ram[v] = n; vn.age[v] = 1; memcpy(vn.d->ripple, weights, 256);      /* the next frame writes the two colours */
}
static void vn_tree(int i, int part) {
    const int x = 5 * i + 3, sky = vn.hz - vn.y0, h = (int)((4 + vn.p[i] * sky * .2f) * part / VN_GROW + .5f), w = 4 + h / 5; uint64_t *q = vn.tree + VN_TREE_W * i; const int32_t s = w * 65536 / h;
    q[0] = 8ull << 56 | 1ull << 55 | VNU(4 * vn.hz) << 32 | VNU(4 * vn.hz) << 16 | VNU(4 * (vn.hz - h)); q[1] = VNU(x) << 48; q[2] = VNU(x) << 48 | (uint32_t)-s; q[3] = VNU(x) << 48 | (uint32_t)s;
    vn.streak[i] = VN_BOX(0xF6, x > 2 ? x - 2 : 0, vn.hz, x + 2, vn.hz + 1 + h * 2 / 3); }
static void vn_piece(float p) { if (vn.trees >= VN_TREES) return; if (vn.grow) vn_tree(vn.trees - 1, VN_GROW); vn.p[vn.trees++] = p; vn.grow = VN_GROW; }
static void vn_clear(void) { vn.trees = vn.grow = 0; memset(vn.age, 0, sizeof vn.age); if (!vn.fb) return;      /* no scene yet: vn_scene empties the lists itself */
    memset(vn.tree, 0, 8 * VN_TREES * VN_TREE_W); memset(vn.streak, 0, 8 * VN_TREES); }
static uint32_t vn_two(int r, int g, int b) { const uint32_t c = (r >> 3) << 11 | (g >> 3) << 6 | (b >> 3) << 1 | 1; return c << 16 | c; }
/* ---- one frame: write what moves. ms: any clock in milliseconds */
static void vn_frame(uint32_t ms) {
    if (vn_stage >= 0 || vn_ready) { vn.skipped++; return; }
    const uint32_t t0 = TICKS_READ(), dms = ms - vn.ms > 250 ? 250 : ms - vn.ms; vn.ms = ms; vn_dma *d = vn.d; const int sky = vn.hz - vn.y0, wet = vn.y1 - vn.hz; int h0[VN_SEGS + 1], s0[VN_SEGS + 1];
    for (int k = 0; k < VN_LAYERS; k++) {
        /* rays: an eighth of the way to the new numbers, eight bytes at a time */
        volatile uint64_t *r = (volatile uint64_t *)d->ray[k]; const uint64_t *w = vn.want[k], m = 0x1F1F1F1F1F1F1F1Full; for (int i = 0; i < 64; i++) { const uint64_t v = r[i]; r[i] = v - (v >> 3 & m) + (w[i] >> 3 & m); }
        uint32_t *ph = vn.ph[k]; const uint32_t dt = dms * VN_L[k].rate; ph[0] += dt * (VN_MS(.043) >> 8); ph[1] -= dt * (VN_MS(.071) >> 8); ph[2] += dt * (VN_MS(.11) >> 8); ph[3] += dt * (VN_MS(.057) >> 8); ph[4] -= dt * (VN_MS(.09) >> 8); ph[5] += dt * (VN_MS(1.5 / 512) >> 8);
        for (int i = 0; i <= VN_SEGS; i++) {      /* the hem: 8 fraction bits of a line; the first ray: 8 of a ray */
            const int a = (vn_wave(ph[0] + i * VN_TURN(1.3 / VN_SEGS)) * 154 + vn_wave(ph[1] + i * VN_TURN(2.7 / VN_SEGS)) * 77 + vn_wave(ph[2] + i * VN_TURN(5.1 / VN_SEGS)) * 25) >> 8;
            h0[i] = VN_L[k].base * sky + (VN_L[k].sway * sky * a >> 14); s0[i] = i * VN_L[k].dens * 256 + (VN_L[k].fold * vn_wave(ph[3] + i * VN_TURN(2.2 / VN_SEGS)) + 12 * vn_wave(ph[4] + i * VN_TURN(4.3 / VN_SEGS))) / 64 + (int)(ph[5] >> 15); }
        const int j = k - VN_LAYERS + VN_MIRRORS, tall = vn_tall(k), below = tall / 8 + 1, top = tall * 45 / 64, slope = vn_slope(k); vn.flare[k] -= vn.flare[k] >> 3; int o = VN_L[k].a + vn.flare[k] / 4; if (o > 255) o = 255;
        *vn.prim[k] = VN_PRIM(0xFFFFFF00u | o); if (j >= 0) *vn.mprim[j] = VN_PRIM(0xFFFFFF00u | o * 3 / 4);
        for (int wat = 0; wat <= (j >= 0); wat++) { uint64_t *q = wat ? vn.mir[j] : vn.seg[k];      /* in the water: upside down, half as tall */
            for (int i = 0; i < VN_SEGS; i++, q += 12) {
                const int b0 = h0[i], b1 = h0[i + 1], hi = b0 > b1 ? b0 : b1, lo = b0 < b1 ? b0 : b1; int y0, y1, y;      /* y: the sky line that y0 shows, 8 fraction bits */
                if (!wat) { y0 = (lo >> 8) - top; if (y0 < 0) y0 = 0; y1 = (hi >> 8) + below; if (y1 > sky) y1 = sky; y = y0 << 8; y0 += vn.y0; y1 += vn.y0; }
                else { y0 = (((sky << 8) - hi) >> 9) - below / 2; if (y0 < 0) y0 = 0; y1 = (((sky << 8) - lo) >> 9) + top / 2; if (y1 > wet) y1 = wet; y = (sky << 8) - (y0 << 9); y0 += vn.hz; y1 += vn.hz; }
                VN_PX(2, VN_SEGW, y1 - y0); if (y0 < vn.cut) VN_PX(3, VN_SEGW, (y1 < vn.cut ? y1 : vn.cut) - y0); const int32_t c[3] = { (s0[i] & 0x1FFFF) << 13, (57 << 21) + (y - b0) * slope, 0 }, dx[3] = { (s0[i + 1] - s0[i]) * (8192 / VN_SEGW), -((b1 - b0) * slope / VN_SEGW), 0 };
                q[0] = 10ull << 56 | 1ull << 55 | VNU(4 * y1) << 32 | VNU(4 * y1) << 16 | VNU(4 * y0); q[4] = VN_HI(c); q[5] = VN_HI(dx); q[6] = VN_LO(c); q[7] = VN_LO(dx); } } }
    VN_PX(0, 640, vn.y1 - vn.y0); VN_PX(1, 640, wet);
    /* stars by age */
    for (int v = 0; v < VN_VISITS; v++) { if (!vn.age[v]) continue; uint64_t *q = vn.star + v * VN_STAR_W; const uint32_t g = vn.age[v]++;
        const float f = 1 / (1 + .16f * (g - 1)), w = g < 4 ? 1 - .25f * g : 0;
        q[1] = 0xF7ull << 56 | vn_two(20 + (90 + 145 * w) * f, 30 + (160 + 65 * w) * f, 50 + 205 * f); q[3 + vn.ram[v]] = 0xF7ull << 56 | vn_two(24 + 231 * f, 30 + (130 + 95 * w) * f, 48 + (40 + 167 * w) * f); }
    if (vn.grow) vn.grow--, vn_tree(vn.trees - 1, VN_GROW - vn.grow);
    /* the lantern flickers with a raw byte of the state; the ripples run towards the shore */
    { const int x = vn.trees < VN_TREES ? 5 * vn.trees + 3 : 637, f = ((uint8_t *)vn.want[2])[vn.frames & 511] >> 3, l = x < 16 ? 0 : x - 16, r = x + 16 > 640 ? 640 : x + 16; uint64_t *q = vn.lamp; const uint64_t s = VNU((l - x + 16) * 16) << 48;
        q[0] = VN_PRIM(0xFFB04000u | (200 + f)); q[1] = VN_BOX(0xE4, l, vn.hz - 9, r, vn.hz + 7); q[2] = s | 512 << 16 | 1024; q[3] = VN_PRIM(0xFF903000u | (90 + f)); q[4] = VN_BOX(0xE4, l, vn.hz, r, vn.hz + 24); q[5] = s | 512 << 16 | 683; }
    { uint64_t *q = vn.rip; const int o = ms / 25 & 2047, y = vn.hz + 1, m = vn.hz + wet / 3; q[0] = VN_BOX(0xE4, 0, y, 640, m); q[1] = VNU(o) << 32 | 7 << 16 | 1300; q[2] = VN_BOX(0xE4, 0, m, 640, vn.y1); q[3] = VNU(o + ((m - y) * 1300 >> 5)) << 32 | 5 << 16 | 520; }
    MEMORY_BARRIER(); vn_ready = 1; vn.ticks += TICKS_READ() - t0;
}
#pragma GCC pop_options
#endif
