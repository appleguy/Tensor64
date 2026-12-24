/* n1_viz.h: two live displays under the reply (-DN1_VIZ, needs N1_HIRES). They only read what the decoder already holds.
 *   strip: one column per written piece. Up: the model's probability of the piece it wrote. Down: the gate of the memory table's read behind it.
 *   board: every expert, 256 a layer in two lines of 128. The 32 of each visit light up by where they came from (RAM, or the cartridge: read ahead or
 *          on demand) and fade. A cell holds its class and the visit that lit it; only the palette moves, so the fade costs no cell writes.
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
static struct {
    uint8_t cell[5 * 256];                     /* class << 6 | visit % 64; class 3: unlit */
    uint16_t tlut[256], ramp[3][64], unlit; uint64_t list[64];
    uint16_t *fb; int pitch, on, words; uint32_t visit, skipped, ticks; float peak, sum, p, g;
} *vz __attribute__((unused));
#define VU(x) ((uint64_t)(x))
static volatile int vz_busy;
static void vz_done(void) { vz_busy = 0; }
static void vz_wait(void) { const uint32_t t0 = TICKS_READ(); while (vz_busy && TICKS_READ() - t0 < TICKS_FROM_MS(5)) {} }   /* for an RDP that hangs */
static uint16_t vz_rgb(float r, float g, float b) { return (int)(r * 31 / 255 + .5f) << 11 | (int)(g * 31 / 255 + .5f) << 6 | (int)(b * 31 / 255 + .5f) << 1 | 1; }
static void vz_init(void) {
    static const uint8_t c[3][3] = { { 90, 200, 255 }, { 190, 105, 40 }, { 255, 130, 50 } }; const float u[3] = { 20, 28, 52 };
    if (vz) return;
    void *m = memalign(16, (sizeof *vz + 15) & ~15u); if (!m) return;
    data_cache_hit_writeback_invalidate(m, (sizeof *vz + 15) & ~15u); vz = UncachedAddr(m); memset(vz, 0, sizeof *vz);      /* seen by the RDP: never cached */
    memset(vz->cell, 0xC0, sizeof vz->cell); vz->unlit = vz_rgb(u[0], u[1], u[2]);
    for (int k = 0; k < 3; k++) { float a = 1; for (int t = 0; t < 64; t++, a *= 0.88f) { float w = t ? 0 : 0.45f, v[3]; for (int i = 0; i < 3; i++) { float x = c[k][i] + (255 - c[k][i]) * w; v[i] = u[i] + (x - u[i]) * a; } vz->ramp[k][t] = vz_rgb(v[0], v[1], v[2]); } }
    for (int i = 0; i < 64; i++) vz->tlut[192 + i] = vz->unlit;
    *MI_MODE = MI_WMODE_CLR_DPINT; register_DP_handler(vz_done); set_DP_interrupt(1);      /* only rdpq uses it otherwise */
#ifdef SELFTEST
    debugf("VZDP,%03lx\n", (unsigned long)*DP_STATUS);      /* as found, before the first list */
#endif
}
/* the line that the columns stand on, over the full width: a reply can grow that far */
static void vz_line(void) { uint16_t *f = vz->fb + VZ_BASE * vz->pitch + VZ_X; for (int i = 0; i < 512; i++) f[i] = vz->unlit; }
static void vz_draw(void) {
    if (vz_busy) { vz->skipped++; return; }
    for (int k = 0; k < 3; k++) { const uint16_t *r = CachedAddr(vz->ramp[k]); uint32_t *o = (uint32_t *)(vz->tlut + 64 * k); for (int t = 0; t < 64; t += 2) *o++ = (uint32_t)r[(vz->visit - t) & 63] << 16 | r[(vz->visit - t - 1) & 63]; }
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
/* called at every N1_SITE: at site s + 1 the loader still holds what it did for visit s */
static void viz_site(int i) {
    if (!vz || !vz->on || i < 1 || i > N1_SITES) return;
    const uint32_t t0 = TICKS_READ(); int s = i - 1, L = s % 5; uint64_t *c = (uint64_t *)(vz->cell + 256 * L); const uint32_t v = ++vz->visit;
    for (int j = 0; j < 32; j++) { uint64_t w = c[j], n = w; if (w == 0xC0C0C0C0C0C0C0C0ull) continue;      /* lit too long ago: out, before its visit number comes round again */
        for (int k = 0; k < 64; k += 8) { uint32_t b = w >> k & 255; if (b < 0xC0 && ((v - b) & 63) > 46) n = (n & ~(VU(255) << k)) | VU(0xC0) << k; } if (n != w) c[j] = n; }
    for (int n = 0; n < N1_TOPK; n++) { int k = !ex.item[n] ? 0 : ex.item[n] <= ex_cut ? 1 : 2; ((uint8_t *)c)[ex.ids[s][ex.rank[n]]] = k << 6 | (v & 63); }
    vz_draw(); vz->ticks += TICKS_READ() - t0;
}
/* before the sampler changes y: its largest value and the sum of e^(y - largest); what is more than 8 below adds under 2%. best: where the largest is, -1 not known (a fact card changed y) */
static void viz_look(const float *y, int best) {
    if (!vz) return; const uint32_t t0 = TICKS_READ(); float m = y[best < 0 ? 0 : best], t = 0; if (best < 0) for (int i = 1; i < 2048; i++) if (y[i] > m) m = y[i];
    const float lo = m - 8.f; for (int i = 0; i < 2048; i++) if (y[i] > lo) t += n1_exp(y[i] - m); vz->peak = m; vz->sum = t; vz->ticks += TICKS_READ() - t0;
}
/* the written piece: y after the sampler, whose repetition penalty is taken off again */
static void viz_word(const float *y, int t, const int16_t *hist, int n, float rep) {
    if (!vz || !vz->on || vz->words >= 128) return; const uint32_t t0 = TICKS_READ();
    float v = y[t]; if (rep != 1.f) for (int i = 0; i < n; i++) if (hist[i] == t) { v = v > 0 ? v * rep : v / rep; break; }
    float p = n1_exp(v - vz->peak) / vz->sum, g = n1_seen.gate < 0 ? 0 : n1_seen.gate; if (p > 1) p = 1; vz->p = p; vz->g = g;
    int up = (int)(p * VZ_UP + .5f), down = (int)(g * VZ_DOWN + .5f); if (!up) up = 1;
    const uint16_t bg = t64_shade(0x0A0E1EFF, 0, 0); uint16_t *f = vz->fb + (VZ_BASE - VZ_UP) * vz->pitch + VZ_X + 4 * vz->words++;
    for (int y = VZ_UP; y > -VZ_DOWN - 1; y--, f += vz->pitch) { uint16_t c = y > 0 ? y <= up ? vz_rgb(60 + 6 * y, 150 + 7 * y, 80 + 6 * y) : bg : !y ? vz->unlit : -y <= down ? vz_rgb(255, 215 + 6 * y, 94 + 6 * y) : bg; f[0] = f[1] = f[2] = c; f[3] = y ? bg : c; }
    vz->ticks += TICKS_READ() - t0;
}
#ifdef SELFTEST   /* called with the PI free */
static void viz_log(void) { if (vz && vz->on && vz->words) debugf("VZ %d p=%.4f gate=%.4f skipped=%lu us=%.0f\n", vz->words, vz->p, vz->g, (unsigned long)vz->skipped, vz->ticks / 46.875f), vz->ticks = 0; }
#endif
