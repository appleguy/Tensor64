/* n1_lights_demo.h: ties n1_lights.h to the demo (demo.c). -DN1_LIGHTS=1: the lights under the reply, picture lines 112 to 211 (text rows 10 to 19).
 * 2: also over the whole screen while the question is read; the text comes back with the first written piece. Needs N1_HIRES. N1_VIEWS allows N1_VIZ too. */
#if !defined N1_HIRES || (defined N1_VIZ && !defined N1_VIEWS)
#error N1_LIGHTS needs N1_HIRES, and N1_VIZ off unless N1_VIEWS is on
#endif
enum { VN_ROW = 10, VN_TOP = 112, VN_END = 212, VN_EVERY = 90 };      /* text rows from VN_ROW belong to the lights; a frame every 90 ms at most */
static struct { int up, on, full, gone; uint32_t last, ticks; float peak, sum; } vd;      /* up: 1 ready, -1 no memory; on: a reply is on the screen; gone: erase it */
static void vn_wait(void) { const uint32_t t0 = TICKS_READ(); while ((vn_stage >= 0 || vn_ready) && TICKS_READ() - t0 < TICKS_FROM_MS(80)) {} vn_ready = 0; }      /* two or three pictures; the limit is for an RDP that hangs */
/* once, before n1_setup: the expert slots then leave room for the 24 KB of lists. Later there may be no piece of memory that long */
static void vn_open(void) {
#ifdef N1_VIEWS
    vd.up = view_mem ? 1 : -1;                       /* views_open registered the shared handlers */
#else
    vd.up = vn_init() ? 1 : -1; if (vd.up > 0) { timer_init(); *MI_MODE = MI_WMODE_CLR_DPINT; register_DP_handler(vn_done); set_DP_interrupt(1); register_VI_handler(vn_blank); }
#endif
}
static void vn_begin(int full) {
    if (vd.up <= 0) return;
#ifdef N1_VIEWS
    if (!vn_init()) { vd.up = -1; return; }           /* reinitialize the shared arena on every entry */
#endif
    vn_wait(); vn_clear(); vd.on = 1; vd.full = full; vn.fb = 0;
}
/* the text again: called when the reading is over */
static void vn_shrink(void) { if (vd.on && vd.full) { vd.full = 0; vd.gone = 1; vn_wait(); vn.fb = 0; } }
static void vn_end(void) { if (vd.on) { vn_wait(); vd.on = 0; vd.gone = 1; } }
/* in show(), with the one picture buffer. 1: the lights have the whole screen, draw no text */
static int vn_screen(surface_t *d, void *was, int cells, uint32_t bg) {
    if (vd.gone) { vn_wait(); graphics_fill_screen(d, bg); memset(was, ' ', cells); vd.gone = 0; }
    if (vd.on && !vn.fb && !vn_scene(UncachedAddr(d->buffer), d->stride / 2, vd.full ? 0 : VN_TOP, vd.full ? 240 : VN_END)) vd.on = 0;
    return vd.on && vd.full; }
/* a frame if one is due; also in the wait after a reply, where the lights go on moving */
static inline void vn_idle(void) { if (!vd.on || !vn.fb) return; const uint32_t ms = (uint32_t)(get_ticks_us() / 1000); if (ms - vd.last >= VN_EVERY) { vd.last = ms; vn_frame(ms); } }
/* called at every N1_SITE: at site s + 1 the loader still holds what it did for visit s. x: the running state */
static void vn_site(int i, const float *x) {
    if (!vd.on || !vn.fb) return; const uint32_t t0 = TICKS_READ();
    if (i == -1) vn_rays(1, n1_st->raw[(n1_st->n - 1) & 3], N1_RAW < 512 ? 256 : 512);      /* the rows were read just before the second dense layer */
    if (i > 0 && i <= N1_SITES) { int16_t id[N1_TOPK]; uint8_t from[N1_TOPK]; const int s = i - 1; for (int n = 0; n < N1_TOPK; n++) id[n] = ex.ids[s][ex.rank[n]], from[n] = ex.item[n] != 0;
        vn_picks(s % 5, id, from, UncachedAddr(slot[ex.slot[0]].p)); if (s % 3 == 2) vn_rays(2, x, 512); }      /* uncached: the CPU must not keep lines of a slot */
    vn_idle(); vd.ticks += TICKS_READ() - t0; }
/* before the sampler changes y: its largest value and the sum of e^(y - largest); what is more than 8 below adds under 2%. best: where the largest is, -1 not known */
static void vn_look(const float *y, int best) {
    if (!vd.on) return; const uint32_t t0 = TICKS_READ(); float m = y[best < 0 ? 0 : best], t = 0; if (best < 0) for (int i = 1; i < 2048; i++) if (y[i] > m) m = y[i];
    for (int i = 0; i < 2048; i++) if (y[i] > m - 8.f) t += n1_exp(y[i] - m); vd.peak = m; vd.sum = t; vn_scores(y, m); vd.ticks += TICKS_READ() - t0; }
/* the written piece: y after the sampler, whose repetition penalty is taken off again */
static void vn_word(const float *y, int t, const int16_t *hist, int n, float rep) {
    if (!vd.on) return; float v = y[t]; if (rep != 1.f) for (int i = 0; i < n; i++) if (hist[i] == t) { v = v > 0 ? v * rep : v / rep; break; }
    const float p = n1_exp(v - vd.peak) / vd.sum; vn_piece(p > 1 ? 1 : p); }
#ifdef SELFTEST
static void vn_log(void) { if (!vd.on) debugf("VN,off,%d\n", vd.up); else debugf("VN,%lu,%lu,%.2f,%.2f,%d\n", (unsigned long)vn.frames, (unsigned long)vn.skipped, vd.ticks / 46875.f, vn.t_draw / 46875.f, vn.trees); vd.ticks = 0; }
#endif
