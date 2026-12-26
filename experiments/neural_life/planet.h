/* planet.h: Neural Life as a living planet. The simulation is untouched; this file replaces only the painting.
   The CPU turns one tenth of the 512x240 tissue a pass into two 8-bit pictures: DAY (16 kinds of ground x 16 slopes) and NIGHT (wave light).
   The drawing chip (RDP), idle until now, does the rest from lists the CPU writes: textured, lit triangles of a globe, 320x240, 16-bit.
     pass 1, two cycles a pixel: melt the last generation into the new one, times daylight; the blender's fog adds the blue air at the rim
     pass 2, night side only: the wave light, melted the same way, added on top */
#include <malloc.h>
#ifndef PLANET_MEASURE_SECONDS
#define PLANET_MEASURE_SECONDS 45
#endif
#ifndef PLANET_VARIANT
#define PLANET_VARIANT "planet"
#endif
enum {
    PS = 520, BAND_ROWS = 24, BAND_STRIDE = 26 * PS,
    PR = LIFE_FINE_BANDS * BAND_STRIDE / PS, MAP_SLOTS = 3,
    PCOL = 32, PROW = 16, PLW = 49152, ROTATION_STEPS = 1024
};
_Static_assert(LIFE_FINE_W == 512 && LIFE_FINE_H == LIFE_FINE_BANDS * BAND_ROWS,
               "planet tile dimensions must match fine tissue");
_Static_assert(BAND_STRIDE % 16 == 0, "texture bands must own whole cache lines");
_Static_assert(2 * 40 * 25 <= 2048, "two CI8 textures must fit below the TLUT");
static uint8_t *p_day[MAP_SLOTS], *p_ngt[MAP_SLOTS]; static uint16_t p_dpal[256] __attribute__((aligned(16))), p_npal[256] __attribute__((aligned(16)));
static uint8_t p_new[LIFE_FINE_BANDS], p_old[LIFE_FINE_BANDS], p_age[LIFE_FINE_BANDS];
static uint8_t p_dp_slots[LIFE_FINE_BANDS];
static int16_t p_q[32][33];
static float p_lon_sin[PCOL + 1], p_lon_cos[PCOL + 1], p_lat_radius[PROW + 1];
static uint8_t p_rel[1024], p_foam[256], p_ice[512];      /* p_ice: rows of ice at the poles, a ragged coast */
static uint64_t *p_list[2]; static uint64_t *pq; static int p_l; static uint32_t p_tris, p_tk[6];

#if PLANET_RSP_GEOMETRY
DEFINE_RSP_UCODE(rsp_planet_geometry);

enum { PLANET_GEOMETRY_BATCH = 16, PLANET_GEOMETRY_LIMIT = 4 * PROW * PCOL };
typedef struct {
#if PLANET_PREPACK
    uint64_t corner[3][2];
#else
    int16_t corner[3][8];
#endif
    int16_t factor[6];
    uint32_t output;
} __attribute__((aligned(16))) planet_geometry_t;

_Static_assert(sizeof(planet_geometry_t) == 64, "RSP geometry packet");
_Static_assert(offsetof(planet_geometry_t, output) == 60, "RSP output address");

static planet_geometry_t p_geometry[PLANET_GEOMETRY_LIMIT];
static unsigned p_geometry_count;
static uint32_t p_geometry_overlay, p_geometry_ticks, p_geometry_triangles;
#endif

static const float P_V[PROW + 1] = { 0.f, .02f, .05f, .1f, .15f, .2f, .3f, .4f, .5f, .6f, .7f, .8f, .85f, .9f, .95f, .98f, 1.f };
static const float PLX = -.85f, PLY = -.28f, PLZ = .42f;
static inline float p_cl(float v, float a, float b) { return v < a ? a : v > b ? b : v; }
static uint16_t p_rgb(float r, float g, float b) { int R = p_cl(r, 0, 255), G = p_cl(g, 0, 255), B = p_cl(b, 0, 255); return R >> 3 << 11 | G >> 3 << 6 | B >> 3 << 1 | 1; }
/* Each new VI origin is a different displayed framebuffer in 240p.
   Read at vertical interrupt, independently of the CPU's show requests. */
static volatile const uint32_t *const p_vi_origin = (volatile const uint32_t *)0xA4400004u;
static uint32_t p_vi_previous;
static volatile uint32_t p_vi_frames;
#ifdef PLANET_TRACE
enum {
    TRACE_BEGIN, TRACE_CHEM_BEGIN, TRACE_CHEM_END, TRACE_DRAW_BEGIN,
    TRACE_DRAW_END, TRACE_LIST_READY, TRACE_TISSUE_FIRST_FLUSH, TRACE_TISSUE_FLUSH_END,
    TRACE_TISSUE_JOIN, TRACE_TISSUE_READY, TRACE_GROUND_END, TRACE_GEOMETRY_FIRST_FLUSH,
    TRACE_GEOMETRY_JOIN, TRACE_GEOMETRY_READY, TRACE_DP_SUBMIT, TRACE_DP_DONE,
    TRACE_FIELDS
};
typedef struct {
    uint32_t pass, at[TRACE_FIELDS], list_bytes, sp_geometry;
} planet_trace_t;

static planet_trace_t p_trace_rows[24], *p_trace;
static planet_trace_t *volatile p_trace_dp;
static uint32_t p_trace_count;

static void p_trace_begin(uint32_t f) {
    p_trace = NULL;
    if ((f >= 318 && f < 324) || (f >= 798 && f < 804) ||
        (f >= 1158 && f < 1164) || (f >= 1314 && f < 1320)) {
        p_trace = &p_trace_rows[p_trace_count++];
        p_trace->pass = f + 1;
        p_trace->at[TRACE_BEGIN] = TICKS_READ();
    }
}

static void p_trace_dump(void) {
    for (uint32_t row = 0; row < p_trace_count; row++) {
        const planet_trace_t *t = &p_trace_rows[row];
        #define OFFSET(event) (t->at[TRACE_##event] ? t->at[TRACE_##event] - t->at[TRACE_BEGIN] : 0)
        debugf("LIFE,PLANET_TRACE,pass=%lu,begin_count=%lu,list_bytes=%lu,geometry_triangles=%lu,"
               "chem_start=%lu,chem_end=%lu,draw_start=%lu,draw_end=%lu,list_ready=%lu,"
               "tissue_flush=%lu,tissue_queued=%lu,tissue_join=%lu,tissue_ready=%lu,"
               "ground_end=%lu,geometry_flush=%lu,geometry_join=%lu,geometry_ready=%lu,"
               "dp_submit=%lu,dp_done=%lu\n",
               t->pass, t->at[TRACE_BEGIN], t->list_bytes, t->sp_geometry,
               OFFSET(CHEM_BEGIN), OFFSET(CHEM_END), OFFSET(DRAW_BEGIN), OFFSET(DRAW_END), OFFSET(LIST_READY),
               OFFSET(TISSUE_FIRST_FLUSH), OFFSET(TISSUE_FLUSH_END), OFFSET(TISSUE_JOIN),
               OFFSET(TISSUE_READY), OFFSET(GROUND_END), OFFSET(GEOMETRY_FIRST_FLUSH),
               OFFSET(GEOMETRY_JOIN), OFFSET(GEOMETRY_READY), OFFSET(DP_SUBMIT), OFFSET(DP_DONE));
        #undef OFFSET
    }
}
#define PLANET_TRACE_SET(event, value) do { if (p_trace) p_trace->at[TRACE_##event] = (value); } while (0)
#define PLANET_TRACE_MARK(event) PLANET_TRACE_SET(event, TICKS_READ())
#else
#define PLANET_TRACE_SET(event, value) ((void)0)
#define PLANET_TRACE_MARK(event) ((void)0)
#endif

static void planet_vi(void) {
    uint32_t origin = *p_vi_origin;
    if (origin != p_vi_previous) {
        p_vi_previous = origin;
        p_vi_frames++;
    }
}
static void p_done(void);
static void p_wait(void);
static volatile int p_busy;
static void planet_init(void) {
    *MI_MODE = MI_WMODE_CLR_DPINT; register_DP_handler(p_done); set_DP_interrupt(1);
    for (int k = 0; k < MAP_SLOTS; k++) {
        p_day[k] = memalign(16, PS * PR);
        p_ngt[k] = memalign(16, PS * PR);
        assert(p_day[k] && p_ngt[k]);
    }
    for (int k = 0; k < 2; k++) {
        p_list[k] = memalign(16, PLW * sizeof(*p_list[k]));
        assert(p_list[k]);
    }
    for (int j = 0; j <= PCOL; j++) {
        float longitude = (j / (float)PCOL - .5f) * 6.2831853f;
        p_lon_sin[j] = sinf(longitude);
        p_lon_cos[j] = cosf(longitude);
    }
    for (int i = 0; i <= PROW; i++) {
        float y = P_V[i] * 2 - 1;
        p_lat_radius[i] = sqrtf(p_cl(1 - y * y, 0, 1));
    }
    { heap_stats_t hs; sys_get_heap_stats(&hs); debugf("MEM day %p %p night %p %p list %p %p heap %d of %d, memory %d\n", p_day[0], p_day[1], p_ngt[0], p_ngt[1], p_list[0], p_list[1], hs.used, hs.total, get_memory_size()); }
    for (int m = 0; m < 16; m++) for (int r = 0; r < 16; r++) {
        float R, G, B;
        if (m < 4) {
            float shelf = m / 3.f;
            float foam = r / 15.f;
            R = 5 + 9 * shelf + 109 * foam;
            G = 25 + 59 * shelf + 126 * foam;
            B = 71 + 44 * shelf + 110 * foam;
        } else if (m < 15) {
            float dry = (m - 4) / 10.f;
            float light = .96f + (r - 8) * .071f;
            R = (49 + 161 * dry) * light;
            G = (113 + 35 * dry) * light;
            B = (71 - 12 * dry) * light;
        } else {
#if PLANET_ICE_BLEND
            if (r < 8) {
                /* Blend shelf water or rocky coast toward ice. The RDP
                   interpolates these colors with the adjacent texels. */
                const float t = (r % 4 + 1) * .2f;
                const float base_r = r < 4 ? 15.f : 78.f;
                const float base_g = r < 4 ? 62.f : 118.f;
                const float base_b = r < 4 ? 102.f : 67.f;
                R = base_r + t * (213.f - base_r);
                G = base_g + t * (228.f - base_g);
                B = base_b + t * (243.f - base_b);
            } else {
                float light = 1.f + (2 * (r - 8) - 8) * .025f;
                R = 213 * light;
                G = 228 * light;
                B = 243 * light;
            }
#else
            float light = 1.f + (r - 8) * .025f;
            R = 213 * light;
            G = 228 * light;
            B = 243 * light;
#endif
        }
        p_dpal[m << 4 | r] = p_rgb(R, G, B);
    }
    for (int e = 0; e < 256; e++) { float l = p_cl(e / 44.f, 0, 1.25f); l = l * (.35f + .65f * p_cl(l, 0, 1)); p_npal[e] = p_rgb(p_cl(235 * l, 0, 230), p_cl(150 * l, 0, 176), p_cl(56 * l, 0, 84)); int f = (e - 14) * 15 / 46; p_foam[e] = f < 0 ? 0 : f > 15 ? 15 : f; }
    for (int x = 0; x < LIFE_FINE_W; x++) {
        const float a = x * (6.2831853f / LIFE_FINE_W);
        const float edge = 10.5f + 1.7f * sinf(2 * a + 1) + 1.1f * sinf(5 * a) + .6f * sinf(11 * a + 2);
#if PLANET_ICE_BLEND
        p_ice[x] = 16.f * edge;
#else
        p_ice[x] = edge;
#endif
    }
    for (int d = 0; d < 1024; d++) { int r = 8 + ((d - 512) * 28 >> 7); p_rel[d] = r < 0 ? 0 : r > 15 ? 15 : r; }
    data_cache_hit_writeback(p_dpal, 512); data_cache_hit_writeback(p_npal, 512);
}
/* ground height from the chemistry: where it is active now, and its fast memory */
static void planet_ground(void) { const Cell *s = STATE_PLANE(current); for (int y = 0; y < 32; y++) { for (int x = 0; x < 32; x++) { const float *a = s[y * 32 + x].a; float q = (.4f * a[1] + .6f * a[6]) * 12800.f; p_q[y][x] = q > 3580.f ? 3580 : (int16_t)q; } p_q[y][32] = p_q[y][0]; } }
/* 256 units a kind of ground */
static int planet_texture_slot(int band) {
    /* Keep the latest version as the next blend source. A submitted list
       owns both versions it sampled until its DP completion interrupt. */
    unsigned used = 1u << p_new[band];
    if (p_busy) used |= p_dp_slots[band];
    for (int slot = 0; slot < MAP_SLOTS; slot++) {
        if (!(used & (1u << slot))) return slot;
    }
    p_wait();
    return (p_new[band] + 1) % MAP_SLOTS;
}

static void planet_band(int band, int first, int rows, int g) {
    uint8_t *day = p_day[g] + band * BAND_STRIDE;
    uint8_t *night = p_ngt[g] + band * BAND_STRIDE;
    static const uint8_t D[4][4] = { { 0, 8, 2, 10 }, { 12, 4, 14, 6 }, { 3, 11, 1, 9 }, { 15, 7, 13, 5 } };
    const uint8_t *up = fine_energy + (first ? first - 1 : 0) * LIFE_FINE_W;
    for (int y = first; y < first + rows; y++) {
        /* Use the unpublished night row for the colorizer's energy samples.
           The first slope of each band still reads the canonical energy row. */
        uint8_t *e = night + (y - first) * PS;
        memcpy(e, fine_energy + y * LIFE_FINE_W, LIFE_FINE_W);
        memcpy(e + LIFE_FINE_W, e, 8);
        uint8_t *o = day + (y - first) * PS; const uint8_t *d4 = D[y & 3]; int yy = (y * 2 + 1) * 256 * 32 / (2 * LIFE_FINE_H) - 128, y0 = (yy >> 8) & 31, fy = yy & 255; const int16_t *A = p_q[y0], *B = p_q[(y0 + 1) & 31];
        int pole = y < 120 ? y : 239 - y, ice = pole < 16;
        int v0 = A[31] + ((B[31] - A[31]) * fy >> 8);
        for (int c = 0; c < 33; c++) { int cc = c & 31, v1 = A[cc] + ((B[cc] - A[cc]) * fy >> 8), dv = v1 - v0, x = c * 16 - 8, n = 16, v = v0 * 16; if (!c) { x = 0; n = 8; v += 8 * dv; } if (c == 32) n = 8;
            const uint8_t *p = e + x, *u = up + x; uint8_t *w = o + x;
            if (ice) {
                int left = x ? p[-1] : e[LIFE_FINE_W - 1];
                for (; n; n--, x++, v += dv, left = *p++, u++) {
                    int h = (v >> 4) + d4[x & 3] * 16;
                    int m = h >> 8;
#if PLANET_ICE_BLEND
                    const int coverage = p_ice[x] + 32 - pole * 16;
                    if (coverage >= 64) {
                        o[x] = 0xf8 | (p_rel[512 + ((p[1] - p[0]) >> 1)] >> 1);
                        continue;
                    }
                    if (coverage > 0) {
                        o[x] = 0xf0 | (m < 4 ? 0 : 4) | ((coverage - 1) >> 4);
                        continue;
                    }
#endif
                    int r = m < 4 ? p_foam[p[0]] : p_rel[512 + p[1] + p[2] - p[0] - left + ((p[0] - u[0]) >> 1)];
#if !PLANET_ICE_BLEND
                    if (pole < p_ice[x]) {
                        m = 15;
                        r = p_rel[512 + ((p[1] - p[0]) >> 1)];
                    }
#endif
                    o[x] = m << 4 | r;
                }
            } else {
                /* Specialize spans that cannot cross the shoreline. Bounds
                   include the whole subpixel dither range and both ends. */
                int end = v + (n - 1) * dv;
                int lo = (v < end ? v : end) >> 4;
                int hi = (v > end ? v : end) >> 4;
                const int d0 = d4[0] * 16, d1 = d4[1] * 16;
                const int d2 = d4[2] * 16, d3 = d4[3] * 16;
                #define SPAN(PIXEL) \
                    for (; n; n -= 4, p += 4, u += 4, w += 4) { \
                        PIXEL(0, d0) PIXEL(1, d1) PIXEL(2, d2) PIXEL(3, d3) \
                    }
                #define WATER(i, d) { int h = (v >> 4) + d; v += dv; w[i] = (h >> 4 & 0xF0) | p_foam[p[i]]; }
                if (hi + 240 < 1024) {
                    SPAN(WATER)
                } else {
                    int l = x ? p[-1] : e[LIFE_FINE_W - 1], a = p[0], b = p[1];
                    const uint8_t *rel = p_rel + 512;
                    #define PIXEL(i, d, all_land) { \
                        int q = p[i + 2], h = (v >> 4) + d; v += dv; \
                        int r = !(all_land) && h < 1024 ? p_foam[a] : rel[b + q - a - l + ((a - u[i]) >> 1)]; \
                        w[i] = (h >> 4 & 0xF0) | r; l = a; a = b; b = q; \
                    }
                    #define LAND(i, d) PIXEL(i, d, 1)
                    #define COAST(i, d) PIXEL(i, d, 0)
                    if (lo >= 1024) { SPAN(LAND) }
                    else { SPAN(COAST) }
                    #undef COAST
                    #undef LAND
                    #undef PIXEL
                }
                #undef WATER
                #undef SPAN
            }
            v0 = v1; }
        memcpy(o + LIFE_FINE_W, o, 8);
        up = e;
    }
    /* The bilinear look-up reaches row 24. Each band owns its guard
       row so an adjacent update cannot change a list already in flight. */
    memcpy(day + rows * PS, day + (rows - 1) * PS, PS);
    memcpy(night + rows * PS, night + (rows - 1) * PS, PS);
    data_cache_hit_writeback(day, (rows + 1) * PS);
    data_cache_hit_writeback(night, (rows + 1) * PS);
    p_old[band] = p_new[band];
    p_new[band] = g;
    p_age[band] = 0;
}
#define U(x) ((uint64_t)(x))
#define Q(x) (*pq++ = (x))
#define W2(a, b) Q(U((uint32_t)(a)) << 32 | (uint32_t)(b))
typedef struct {
    float x, y, day[4], n, z;
    int f; /* y in quarter pixels */
#if PLANET_PREPACK
    uint16_t night_alpha;
    uint64_t day_rgba;
#endif
} pv;
#if PLANET_PREPACK
typedef struct {
    float s, t;
    uint64_t lanes;
} planet_uv_t;

static uint16_t planet_q4(float value) {
    return (uint16_t)(int16_t)(16.f * value);
}

static void planet_vertex_color(pv *v) {
    v->day_rgba = U(planet_q4(v->day[0])) << 48 | U(planet_q4(v->day[1])) << 32 |
                  U(planet_q4(v->day[2])) << 16 | planet_q4(v->day[3]);
    v->night_alpha = planet_q4(v->n);
}

/* A strip reuses these coordinates in every column and both passes. */
static planet_uv_t p_uv[PROW][2][3];

static void planet_init_uv(void) {
    for (int i = 0; i < PROW; i++) {
        const int band = (int)((P_V[i] + .001f) * LIFE_FINE_BANDS);
        for (int y = 0; y < 2; y++) {
            const float t = (P_V[i + y] * LIFE_FINE_BANDS - band) * (BAND_ROWS * 32);
            for (int x = 0; x < 3; x++) {
                const float s = x * (16 * 32);
                p_uv[i][y][x] = (planet_uv_t){
                    .s = s, .t = t,
                    .lanes = U(planet_q4(s)) << 48 | U(planet_q4(t)) << 32,
                };
            }
        }
    }
}
#endif
static inline int32_t fx(float v) { return v > 32000.f ? 32000 << 16 : v < -32000.f ? -(32000 << 16) : (int32_t)(v * 65536.f); }
/* one triangle. shade: 4 colours a corner; one: only its fourth value changes, the others are full; tex: s, t in 1/32 texels */
#if PLANET_PREPACK
typedef struct { const pv *p; const float *c; const planet_uv_t *t; } pc;
#define UV_S(v) ((v).t->s)
#define UV_T(v) ((v).t->t)
#else
typedef struct { const pv *p; const float *c, *t; } pc;
#define UV_S(v) ((v).t[0])
#define UV_T(v) ((v).t[1])
#endif
#if PLANET_RSP_GEOMETRY
#if PLANET_PREPACK
static inline void p_geometry_corner(uint64_t *out, pc corner, bool night) {
    out[0] = night ? 0x0ff00ff00ff00000ull | corner.p->night_alpha : corner.p->day_rgba;
    out[1] = corner.t->lanes;
}
#else
static void p_geometry_corner(int16_t *out, pc corner, bool night) {
    for (unsigned i = 0; i < 4; i++) {
        out[i] = (int16_t)(16.f * (night ? (i == 3 ? corner.p->n : 255.f) : corner.c[i]));
    }
    out[4] = (int16_t)(16.f * corner.t[0]);
    out[5] = (int16_t)(16.f * corner.t[1]);
    out[6] = out[7] = 0;
}
#endif

static
#if PLANET_TERRAIN_FAST
inline __attribute__((always_inline))
#endif
bool p_geometry_pack(pc a, pc b, pc c, bool night, uint64_t *output,
                            float hy, float my, float mx, float hx, float height, int fraction) {
    /* The RSP uses 12 fractional bits for gradients. Fall back to
       the CPU when a factor would not fit in the signed input lane. */
    const float limit = 524288.f;
    if (fabsf(hy) >= limit || fabsf(my) >= limit ||
        fabsf(mx) >= limit || fabsf(hx) >= limit) return false;

    assert(p_geometry_count < PLANET_GEOMETRY_LIMIT);
    planet_geometry_t *packet = &p_geometry[p_geometry_count++];
    p_geometry_corner(packet->corner[0], a, night);
    p_geometry_corner(packet->corner[1], b, night);
    p_geometry_corner(packet->corner[2], c, night);
    packet->factor[0] = (int16_t)(hy * .0625f);
    packet->factor[1] = (int16_t)(-my * .0625f);
    packet->factor[2] = (int16_t)(mx * .0625f);
    packet->factor[3] = (int16_t)(-hx * .0625f);
    /* The rate along the major edge depends only on the first and
       last corners. This is dy + dx * slope in the CPU setup. */
    packet->factor[4] = (int16_t)(4096.f / height);
    packet->factor[5] = (uint16_t)fraction << 14;
    packet->output = PhysicalAddr(output);
    return true;
}


#ifdef PLANET_RSP_EAGER
static uint64_t *p_geometry_list_start;
static unsigned p_geometry_issued;
static uint32_t p_geometry_first_flush;
#endif

static void p_geometry_enqueue(unsigned first, unsigned end) {
    data_cache_hit_writeback(&p_geometry[first], (end - first) * sizeof(*p_geometry));
    while (first < end) {
        unsigned left = end - first;
        unsigned batch = left < PLANET_GEOMETRY_BATCH ? left : PLANET_GEOMETRY_BATCH;
        rspq_write(p_geometry_overlay, 0, PhysicalAddr(&p_geometry[first]), batch);
        first += batch;
    }
}

#ifdef PLANET_RSP_EAGER
static void p_geometry_flush_chunk(void) {
    enum { CHUNK_TRIANGLES = 48 };
    if (p_geometry_count - p_geometry_issued < CHUNK_TRIANGLES) return;
    /* A zero RDP command pads the last CPU line before SP takes ownership.
       Future CPU commands start at the next cache line. */
    if ((uintptr_t)pq & 15) Q(0);
    data_cache_hit_writeback_invalidate(p_geometry_list_start,
                                      (pq - p_geometry_list_start) * sizeof(*pq));
    p_geometry_enqueue(p_geometry_issued, p_geometry_count);
    if (!p_geometry_issued) {
        p_geometry_first_flush = TICKS_READ();
        PLANET_TRACE_SET(GEOMETRY_FIRST_FLUSH, p_geometry_first_flush);
    }
    rspq_flush();
    p_geometry_issued = p_geometry_count;
    p_geometry_list_start = pq;
}
#endif

static void p_geometry_finish(uint64_t *start) {
    if (!p_geometry_count) {
        data_cache_hit_writeback(start, (pq - start) * sizeof(*start));
        return;
    }

    /* CPU owns each list slice until its edge writes reach RDRAM. Invalidate
       even clean lines so later address patches see the SP-written words. */
    unsigned first = 0;
#ifdef PLANET_RSP_EAGER
    start = p_geometry_list_start;
    first = p_geometry_issued;
#endif
    if (start != pq) {
        data_cache_hit_writeback_invalidate(start, (pq - start) * sizeof(*start));
    }
    uint32_t begin = TICKS_READ();
    if (!first) PLANET_TRACE_SET(GEOMETRY_FIRST_FLUSH, begin);
    if (first != p_geometry_count) p_geometry_enqueue(first, p_geometry_count);
    rspq_syncpoint_t ready = rspq_syncpoint_new();
    rspq_flush();
    PLANET_TRACE_MARK(GEOMETRY_JOIN);
    rspq_syncpoint_wait(ready);
    PLANET_TRACE_MARK(GEOMETRY_READY);
    p_geometry_ticks += TICKS_READ() - begin;
    p_geometry_triangles += p_geometry_count;
#ifdef PLANET_TRACE
    if (p_trace) p_trace->sp_geometry = p_geometry_count;
#endif
}
#endif

static inline __attribute__((always_inline)) void p_tri(const int shade, const int one, const int tex, pc A, pc B, pc C) {
    #define SWP(p, q) do { pc _t = p; p = q; q = _t; } while (0)
    if (A.p->f > B.p->f) SWP(A, B);
    if (B.p->f > C.p->f) SWP(B, C);
    if (A.p->f > B.p->f) SWP(A, B);
    const int f1 = A.p->f, f2 = B.p->f, f3 = C.p->f; if (f3 <= 0 || f1 >= 960 || f1 == f3) return;
    const float x1 = A.p->x, y1 = A.p->y, x2 = B.p->x, hx = C.p->x - x1, hy = C.p->y - y1, mx = x2 - x1, my = B.p->y - y1, nz = hx * my - hy * mx; if (nz < 1.5f && nz > -1.5f) return;     /* slivers: the air behind them shows */
    const float k = -65536.f / nz, sh = hx / hy, sm = f2 > f1 ? mx / my : 0, sl = f3 > f2 ? (hx - mx) / (hy - my) : 0, fy = -.25f * (f1 & 3), HY = hy * k, MY = my * k, MX = mx * k, HX = hx * k;
    p_tris++; uint64_t *o = pq;
    #define P2(a, b) *o++ = U((uint32_t)(a)) << 32 | (uint32_t)(b)
    P2((uint32_t)(8 | shade << 2 | tex << 1) << 24 | (nz < 0 ? 1u << 23 : 0) | (f3 & 0x3FFF), (uint32_t)(f2 & 0x3FFF) << 16 | (f1 & 0x3FFF));
    P2(fx(x2), fx(sl)); P2(fx(x1 + fy * sh), fx(sh)); P2(fx(x1 + fy * sm), fx(sm));

#if PLANET_RSP_GEOMETRY
    if (shade && tex && p_geometry_pack(A, B, C, one, o, HY, MY, MX, HX, hy, f1 & 3)) {
        pq = o + 16;
#ifdef PLANET_RSP_EAGER
        p_geometry_flush_chunk();
#endif
        return;
    }
#endif
    int32_t v[4], dx[4], de[4], dy[4];
    #define AT(i, a, b, c) { const float a0 = a, m = b - a0, h = c - a0, X = m * HY - h * MY, Y = h * MX - m * HX, E = Y + X * sh; v[i] = (int32_t)(a0 * 65536.f + fy * E); dx[i] = (int32_t)X; de[i] = (int32_t)E; dy[i] = (int32_t)Y; }
    #define HI(p) P2(((p)[0] & 0xFFFF0000u) | (uint32_t)(p)[1] >> 16, ((p)[2] & 0xFFFF0000u) | (uint32_t)(p)[3] >> 16);
    #define LO(p) P2((uint32_t)(p)[0] << 16 | ((p)[1] & 0xFFFF), (uint32_t)(p)[2] << 16 | ((p)[3] & 0xFFFF));
    #define OUT HI(v) HI(dx) LO(v) LO(dx) HI(de) HI(dy) LO(de) LO(dy)
    if (shade) { if (one) { for (int i = 0; i < 3; i++) { v[i] = 255 << 16; dx[i] = de[i] = dy[i] = 0; } } else { AT(0, A.c[0], B.c[0], C.c[0]) AT(1, A.c[1], B.c[1], C.c[1]) AT(2, A.c[2], B.c[2], C.c[2]) } if (one) { AT(3, A.p->n, B.p->n, C.p->n) } else { AT(3, A.c[3], B.c[3], C.c[3]) } OUT }
    if (tex) { AT(0, UV_S(A), UV_S(B), UV_S(C)) AT(1, UV_T(A), UV_T(B), UV_T(C))
        P2((v[0] & 0xFFFF0000u) | (uint32_t)v[1] >> 16, 0); P2((dx[0] & 0xFFFF0000u) | (uint32_t)dx[1] >> 16, 0); P2((uint32_t)v[0] << 16 | (v[1] & 0xFFFF), 0); P2((uint32_t)dx[0] << 16 | (dx[1] & 0xFFFF), 0);
        P2((de[0] & 0xFFFF0000u) | (uint32_t)de[1] >> 16, 0); P2((dy[0] & 0xFFFF0000u) | (uint32_t)dy[1] >> 16, 0); P2((uint32_t)de[0] << 16 | (de[1] & 0xFFFF), 0); P2((uint32_t)dy[0] << 16 | (dy[1] & 0xFFFF), 0); }
    pq = o;
}
static void __attribute__((noinline)) p_day3(pc a, pc b, pc c) { p_tri(1, 0, 1, a, b, c); }
static void __attribute__((noinline)) p_ngt3(pc a, pc b, pc c) { p_tri(1, 1, 1, a, b, c); }
#if PLANET_TERRAIN_FAST
/* Keep the usual textured RSP path out of the scalar attribute writer's
   stack frame. Sorted vertices keep their paired texture coordinates. */
static bool __attribute__((noinline)) p_terrain3(
    const pv *a, const pv *b, const pv *c, const planet_uv_t *ta,
    const planet_uv_t *tb, const planet_uv_t *tc, bool night) {
    pc A = { a, NULL, ta }, B = { b, NULL, tb }, C = { c, NULL, tc };
    if (A.p->f > B.p->f) SWP(A, B);
    if (B.p->f > C.p->f) SWP(B, C);
    if (A.p->f > B.p->f) SWP(A, B);
    const int f1 = A.p->f, f2 = B.p->f, f3 = C.p->f;
    if (f3 <= 0 || f1 >= 960 || f1 == f3) return true;

    const float x1 = A.p->x, y1 = A.p->y, x2 = B.p->x;
    const float hx = C.p->x - x1, hy = C.p->y - y1;
    const float mx = x2 - x1, my = B.p->y - y1;
    const float nz = hx * my - hy * mx;
    if (nz < 1.5f && nz > -1.5f) return true;

    const float k = -65536.f / nz;
    uint64_t *o = pq + 4;
    if (!p_geometry_pack(A, B, C, night, o, hy * k, my * k, mx * k, hx * k, hy, f1 & 3)) {
        return false;
    }

    const float sh = hx / hy;
    const float sm = f2 > f1 ? mx / my : 0;
    const float sl = f3 > f2 ? (hx - mx) / (hy - my) : 0;
    const float fy = -.25f * (f1 & 3);
    o = pq;
    P2(0x0e000000u | (nz < 0 ? 1u << 23 : 0) | (f3 & 0x3fff),
       (uint32_t)(f2 & 0x3fff) << 16 | (f1 & 0x3fff));
    P2(fx(x2), fx(sl));
    P2(fx(x1 + fy * sh), fx(sh));
    P2(fx(x1 + fy * sm), fx(sm));
    p_tris++;
    pq = o + 16;
#ifdef PLANET_RSP_EAGER
    p_geometry_flush_chunk();
#endif
    return true;
}
#endif
static void __attribute__((noinline)) p_air3(pc a, pc b, pc c) { p_tri(1, 0, 0, a, b, c); }
static inline void p_at(pv *v, float x, float y) { int X = (int)(x * 4 + 8192.5f) - 8192; v->f = (int)(y * 4 + 8192.5f) - 8192; v->x = X * .25f; v->y = v->f * .25f; }
/* busy: a list was sent and its SYNC_FULL has not come. Not DP_STATUS: its busy bits can stand set on the console before anything was sent */
static volatile uint32_t p_sent, p_rdp, p_rdp_frames; static uint32_t p_late;
static surface_t *volatile p_pending_frame;
static volatile uint32_t p_queued_frames;

static void p_done(void) {
    if (!p_busy) return;
    uint32_t done = TICKS_READ();
    p_rdp += done - p_sent;
#ifdef PLANET_TRACE
    if (p_trace_dp) p_trace_dp->at[TRACE_DP_DONE] = done;
#endif
    p_rdp_frames++;
    /* Match libdragon's rdpq_detach_show: queue the surface only after the
       full sync signals, then let VI pick it up on the next retrace. */
    display_show(p_pending_frame);
    p_queued_frames++;
    p_pending_frame = NULL;
    p_busy = 0;
}
static void p_wait(void) { uint32_t t = TICKS_READ(); while (p_busy) if (TICKS_READ() - t > 46875u * 100) { p_late++; abort(); } }
#define PIPE() Q(0xE7ull << 56)
#define CC(x) Q(0xFCull << 56 | ((x) & 0x00FFFFFFFFFFFFFFull))
#define BL(p0, a0, q0, b0, p1, a1, q1, b1) (U(p0) << 30 | U(p1) << 28 | U(a0) << 26 | U(a1) << 24 | U(q0) << 22 | U(q1) << 20 | U(b0) << 18 | U(b1) << 16)
#define FORCE_BL (1u << 14)
#define READ_FB (1u << 6)
static void p_pal(const uint16_t *p) { PIPE(); Q(0xE6ull << 56); Q(0xE8ull << 56); Q(0xFDull << 56 | U(2) << 51 | PhysicalAddr(p)); Q(0xF5ull << 56 | U(256) << 32 | U(6) << 24); Q(0xF0ull << 56 | U(6) << 24 | (uint32_t)(4 * 255) << 12); Q(0xE6ull << 56); PIPE(); }
/* Frame-independent command bytes can stay in RDRAM across draws with
   the same geometry. The patch list names every frame-dependent word. */
enum { PATCH_FRAME, PATCH_FADE, PATCH_TEXTURE };
typedef struct {
    uint64_t *word;
    uint8_t kind, band, column, pass, generation;
} planet_patch_t;
static planet_patch_t p_patch[1 + 2 * LIFE_FINE_BANDS * (1 + PCOL)];
static int p_patches, p_cached_rotation = -1;
static float p_cached_tilt, p_cached_radius;
static uint64_t *p_cached_end;
static uint32_t p_reused;

static uint64_t planet_bound_word(const planet_patch_t *p, const uint16_t *fb) {
    if (p->kind == PATCH_FRAME) {
        return 0xFFull << 56 | U(2) << 51 | U(319) << 32 | PhysicalAddr(fb);
    }
    if (p->kind == PATCH_FADE) {
        int fade = (p_age[p->band] + 1) * 255 / LIFE_FINE_BANDS;
        if (fade > 255) fade = 255;
        return 0xFAull << 56 | U(fade) << 32 | 0xFFFFFFFFu;
    }
    int slot = p->generation ? p_new[p->band] : p_old[p->band];
    uint8_t *const *map = p->pass ? p_ngt : p_day;
    uint32_t src = PhysicalAddr(map[slot]) + p->band * BAND_STRIDE + p->column * 32;
    return 0xFDull << 56 | U(1) << 51 | U(PS - 1) << 32 | src;
}

static void planet_bind_word(planet_patch_t p, const uint16_t *fb) {
    assert(p_patches < sizeof(p_patch) / sizeof(*p_patch));
    p.word = pq;
    p_patch[p_patches++] = p;
    Q(planet_bound_word(&p, fb));
}

/* Dedicated load descriptors 6 and 7 and render descriptors 0 and 1
   stay fixed throughout each palette pass. A load sync still protects
   texture reads before overwriting either half of low TMEM. */
static void p_set_tiles(void) {
    Q(0xE8ull << 56);
    for (int k = 0; k < 2; k++) {
        int load = 7 - k, tm = k * 125;
        Q(0xF5ull << 56 | U(1) << 51 | U(5) << 41 | U(tm) << 32 | U(load) << 24);
        Q(0xF5ull << 56 | U(2) << 53 | U(1) << 51 | U(5) << 41 | U(tm) << 32
          | U(k) << 24 | 1u << 19 | 1u << 9);
        Q(0xF2ull << 56 | U(k) << 24 | (uint32_t)(4 * 39) << 12 | 4 * 24);
    }
}

static void p_tile(int pass, int band, int col) {
    for (int k = 0; k < 2; k++) {
        Q(0xE6ull << 56);
        planet_bind_word((planet_patch_t){.kind=PATCH_TEXTURE, .band=band, .column=col,
                                         .pass=pass, .generation=k}, NULL);
        Q(0xF4ull << 56 | U(7 - k) << 24 | (uint32_t)(4 * 39) << 12 | 4 * 24);
    }
}

static void planet_submit(uint64_t *start, surface_t *target) {
    for (int band = 0; band < LIFE_FINE_BANDS; band++) {
        p_dp_slots[band] = (1u << p_new[band]) | (1u << p_old[band]);
    }
    p_pending_frame = target;
    MEMORY_BARRIER();
    p_busy = 1;
    p_sent = TICKS_READ();
#ifdef PLANET_TRACE
    p_trace_dp = p_trace;
    PLANET_TRACE_SET(DP_SUBMIT, p_sent);
#endif
    *DP_STATUS = DP_WSTATUS_RESET_XBUS_DMEM_DMA | DP_WSTATUS_RESET_FREEZE | DP_WSTATUS_RESET_FLUSH;
    *DP_START = PhysicalAddr(start);
    *DP_END = PhysicalAddr(pq);
}

/* rot: turns; tilt: radians; R: radius in pixels */
static void planet_draw(surface_t *target, float rot, float tilt, float R) {
    const uint16_t *fb = target->buffer;
    uint32_t tt = TICKS_READ();
    #define TK(i) { uint32_t u_ = TICKS_READ(); p_tk[i] += u_ - tt; tt = u_; }
    /* The projection changes by up to 0.33 px at the default radius
       when rounded to the nearest bucket. Tilt and zoom stay unquantized. */
    int rotation = (int)(rot * ROTATION_STEPS + .5f) & (ROTATION_STEPS - 1);
    if (rotation == p_cached_rotation && tilt == p_cached_tilt && R == p_cached_radius) {
        p_wait();
        TK(4)
        for (int i = 0; i < p_patches; i++) {
            planet_patch_t *p = &p_patch[i];
            uint64_t word = planet_bound_word(p, fb);
            if (*p->word != word) {
                *p->word = word;
                data_cache_hit_writeback(p->word, sizeof(*p->word));
            }
        }
        pq = p_cached_end;
        p_reused++;
        TK(5)
        PLANET_TRACE_MARK(LIST_READY);
        planet_submit(p_list[p_l], target);
        return;
    }
    p_cached_rotation = rotation;
    p_cached_tilt = tilt;
    p_cached_radius = R;
    rot = rotation / (float)ROTATION_STEPS;
    p_patches = 0;
    static pv V[PROW + 1][PCOL + 1]; float ct = cosf(tilt), st = sinf(tilt), sn[PCOL + 1], cs[PCOL + 1]; const float cx = 160, cy = 120; uint64_t *start;
    float sr0 = sinf(rot * 6.2831853f), cr0 = cosf(rot * 6.2831853f);
    for (int j = 0; j <= PCOL; j++) {
        sn[j] = p_lon_sin[j] * cr0 - p_lon_cos[j] * sr0;
        cs[j] = p_lon_cos[j] * cr0 + p_lon_sin[j] * sr0;
    }
    for (int i = 0; i <= PROW; i++) { float sy = P_V[i] * 2 - 1, c = p_lat_radius[i]; for (int j = 0; j <= PCOL; j++) { pv *v = &V[i][j]; float X = c * sn[j], z2 = c * cs[j], Y = sy * ct + z2 * st, Z = -sy * st + z2 * ct; v->z = Z; if (Z < -.45f) continue; float nl = X * PLX + Y * PLY + Z * PLZ, day = p_cl(nl * 1.5f + .08f, 0, 1.2f) / 1.2f, z = Z < 0 ? 0 : Z, rim = (1 - z) * (1 - z) * (1 - z), low = p_cl(day * 2.4f, 0, 1);
        p_at(v, cx + R * X, cy + R * Y); v->day[0] = 255 * day; v->day[1] = 255 * day * (.72f + .28f * low); v->day[2] = 255 * day * (.5f + .5f * low); v->day[3] = 255 * p_cl(rim * day * 1.25f, 0, .95f); v->n = 255 * p_cl(.22f - nl * 2.6f, 0, 1);
#if PLANET_PREPACK
        planet_vertex_color(v);
#endif
    } }
    TK(0) p_l ^= 1; pq = start = p_list[p_l]; p_tris = 0;
#if PLANET_RSP_GEOMETRY
    p_geometry_count = 0;
#ifdef PLANET_RSP_EAGER
    p_geometry_list_start = start;
    p_geometry_issued = 0;
#endif
#endif
    PIPE(); planet_bind_word((planet_patch_t){.kind=PATCH_FRAME}, fb); Q(0xEDull << 56 | U(4 * 320) << 12 | 4 * 240);
    /* space */
    Q(0xEFull << 56 | SOM_CYCLE_FILL); Q(0xF7ull << 56 | 0x00010001u); Q(0xF6ull << 56 | U(4 * 319) << 44 | U(4 * 239) << 32);
    uint32_t sr = 12345; for (int k = 0; k < 110; k++) { sr = sr * 1664525u + 1013904223u; int x = ((int)((sr >> 20) - rot * 512.f) & 511), y = (sr >> 8) % 240, l = 4 + (sr >> 5 & 15); if (x > 319 || (x - 160) * (x - 160) + (y - 120) * (y - 120) < R * R * 1.15f) continue; uint32_t c = l << 11 | l << 6 | (l + 6) << 1 | 1; PIPE(); Q(0xF7ull << 56 | c << 16 | c); Q(0xF6ull << 56 | U(4 * x) << 44 | U(4 * y) << 32 | (uint32_t)(4 * x) << 12 | 4 * y); }
    TK(1)
    /* the air around the edge */
    PIPE(); Q(0xEFull << 56 | SOM_CYCLE_1 | SOM_RGBDITHER_SQUARE); CC(RDPQ_COMBINER1((0, 0, 0, SHADE), (0, 0, 0, SHADE)));
    { static uint64_t air[128 * 12]; static int an; static float aR; if (aR != R) { aR = R; uint64_t *keep = pq; pq = air; static const float rr[3] = { .985f, 1.045f, 1.12f }, br[3] = { 1.f, .36f, 0.f }; static pv H[3][33]; static float hc[3][33][4];
        for (int j = 0; j <= 32; j++) { float a = j * (6.2831853f / 32), X = cosf(a), Y = sinf(a), sun = p_cl((X * PLX + Y * PLY) * 1.15f + .3f, 0, 1); for (int i = 0; i < 3; i++) { p_at(&H[i][j], cx + R * rr[i] * X, cy + R * rr[i] * Y); float s = sun * br[i]; hc[i][j][0] = 56 * s + 4 * br[i]; hc[i][j][1] = 133 * s + 9 * br[i]; hc[i][j][2] = 236 * s + 15 * br[i]; hc[i][j][3] = 255; } }
        #define HV(i, j) (pc){ &H[i][j], hc[i][j], 0 }
        for (int i = 0; i < 2; i++) for (int j = 0; j < 32; j++) { p_air3(HV(i, j), HV(i + 1, j), HV(i, j + 1)); p_air3(HV(i + 1, j), HV(i + 1, j + 1), HV(i, j + 1)); }
        an = pq - air; pq = keep; }
      for (int i = 0; i < an; i++) pq[i] = air[i]; pq += an; }
    TK(2)
    /* Adjacent latitude strips in one band share the same pair in TMEM.
       Bucket by texture column within the band, and compute winding once
       for the two lighting passes. */
    enum { FRONT0 = 1, FRONT1 = 2, DAY = 4, NIGHT = 8 };
    uint8_t visible[PROW][PCOL] = {{0}};
    for (int i = 0; i < PROW; i++) {
        for (int j = 0; j < PCOL; j++) {
            const pv *a = &V[i][j], *c = &V[i][j + 1], *d = &V[i + 1][j], *e = &V[i + 1][j + 1];
            if (a->z < -.45f || c->z < -.45f || d->z < -.45f || e->z < -.45f) continue;
            float w0 = (c->x - a->x) * (d->y - a->y) - (c->y - a->y) * (d->x - a->x);
            float w1 = (e->x - c->x) * (d->y - c->y) - (e->y - c->y) * (d->x - c->x);
            visible[i][j] = (w0 > 0 ? FRONT0 : 0) | (w1 > 0 ? FRONT1 : 0)
                          | (a->day[0] + c->day[0] + d->day[0] + e->day[0] >= 2 ? DAY : 0)
                          | (a->n + c->n + d->n + e->n >= 2 ? NIGHT : 0);
        }
    }
    for (int pass = 0; pass < 2; pass++) {
        p_pal(pass ? p_npal : p_dpal);
        p_set_tiles();
        Q(0xEFull << 56 | SOM_CYCLE_2 | SOM_TLUT_RGBA16 | SOM_SAMPLE_BILINEAR | SOM_TF0_RGB | SOM_TF1_RGB | SOM_RGBDITHER_SQUARE | FORCE_BL | (pass ? READ_FB | BL(0, 3, 0, 2, 0, 0, 1, 2) : BL(3, 2, 0, 0, 0, 3, 0, 2)));
        if (pass) CC(RDPQ_COMBINER2((TEX1, TEX0, PRIM_LOD_FRAC, TEX0), (0, 0, 0, SHADE), (0, 0, 0, COMBINED), (0, 0, 0, SHADE)));
        else CC(RDPQ_COMBINER2((TEX1, TEX0, PRIM_LOD_FRAC, TEX0), (0, 0, 0, 1), (COMBINED, 0, SHADE, 0), (0, 0, 0, 1)));
        Q(0xF8ull << 56 | 70u << 24 | 151u << 16 | 246u << 8 | 255);
        unsigned light = pass ? NIGHT : DAY;
        for (int first = 0; first < PROW;) {
            int band = (int)((P_V[first] + .001f) * LIFE_FINE_BANDS);
            int end = first + 1;
            while (end < PROW && (int)((P_V[end] + .001f) * LIFE_FINE_BANDS) == band) end++;
            PIPE();
            planet_bind_word((planet_patch_t){.kind=PATCH_FADE, .band=band}, NULL);
            for (int col = 0; col < PCOL / 2; col++) {
                bool loaded = false;
                for (int i = first; i < end; i++) {
                    #if !PLANET_PREPACK
                    float t0 = (P_V[i] * LIFE_FINE_BANDS - band) * (BAND_ROWS * 32);
                    float t1 = (P_V[i + 1] * LIFE_FINE_BANDS - band) * (BAND_ROWS * 32);
                    #endif
                    for (int j = col * 2; j < col * 2 + 2; j++) {
                        unsigned flags = visible[i][j];
                        if (!(flags & light) || !(flags & (FRONT0 | FRONT1))) continue;
                        if (!loaded) {
                            p_tile(pass, band, col);
                            loaded = true;
                        }
                        const pv *a = &V[i][j], *c = &V[i][j + 1], *d = &V[i + 1][j], *e = &V[i + 1][j + 1];
                        #if PLANET_PREPACK
                        const int x = j & 1;
                        const planet_uv_t *ta = &p_uv[i][0][x], *tc = ta + 1;
                        const planet_uv_t *td = &p_uv[i][1][x], *te = td + 1;
                        #else
                        float s0 = (j & 1) * (16 * 32), s1 = s0 + 16 * 32;
                        float ta[2] = { s0, t0 }, tc[2] = { s1, t0 }, td[2] = { s0, t1 }, te[2] = { s1, t1 };
                        #endif
                        #if PLANET_TERRAIN_FAST
                        if ((flags & FRONT0) && !p_terrain3(a, c, d, ta, tc, td, pass)) {
                            if (pass) p_ngt3((pc){ a, 0, ta }, (pc){ c, 0, tc }, (pc){ d, 0, td });
                            else p_day3((pc){ a, a->day, ta }, (pc){ c, c->day, tc }, (pc){ d, d->day, td });
                        }
                        if ((flags & FRONT1) && !p_terrain3(c, e, d, tc, te, td, pass)) {
                            if (pass) p_ngt3((pc){ c, 0, tc }, (pc){ e, 0, te }, (pc){ d, 0, td });
                            else p_day3((pc){ c, c->day, tc }, (pc){ e, e->day, te }, (pc){ d, d->day, td });
                        }
                        #else
                        if (pass) {
                            if (flags & FRONT0) p_ngt3((pc){ a, 0, ta }, (pc){ c, 0, tc }, (pc){ d, 0, td });
                            if (flags & FRONT1) p_ngt3((pc){ c, 0, tc }, (pc){ e, 0, te }, (pc){ d, 0, td });
                        } else {
                            if (flags & FRONT0) p_day3((pc){ a, a->day, ta }, (pc){ c, c->day, tc }, (pc){ d, d->day, td });
                            if (flags & FRONT1) p_day3((pc){ c, c->day, tc }, (pc){ e, e->day, te }, (pc){ d, d->day, td });
                        }
                        #endif
                    }
                }
            }
            first = end;
        }
    }
    TK(3) Q(0xE9ull << 56);
    assert(pq - start <= PLW);
    p_cached_end = pq;
#ifdef PLANET_TRACE
    if (p_trace) p_trace->list_bytes = (pq - start) * sizeof(*start);
#endif
#if PLANET_RSP_GEOMETRY
    p_geometry_finish(start);
#else
    data_cache_hit_writeback(start, (pq - start) * sizeof(*start));
#endif
    TK(5)
    PLANET_TRACE_MARK(LIST_READY);
    p_wait();
    TK(4)
    planet_submit(start, target);
}
/* One immutable, cache-line-aligned packet per tile. The CPU reads halo
   phase only from the old plane and energy only in the tile being packed.
   RSP writes phase to the other plane and energy to disjoint tile rows.
   Drawing reads completed textures, so it can run before the band fence. */
enum { PLANET_COLS = LIFE_FINE_W / LF2_W, PLANET_FINE_TILES = PLANET_COLS * (BAND_ROWS / LF2_H) };
static lf2_input_t planet_inputs[PLANET_FINE_TILES] __attribute__((aligned(16)));

static void planet_begin_band(int first) {
    const uint8_t *old_phase = micro_phase[micro_current];
    uint8_t *next_phase = micro_phase[micro_current ^ 1];
    for (int i = 0; i < PLANET_FINE_TILES; i++) {
        int x = i % PLANET_COLS * LF2_W, y = first + i / PLANET_COLS * LF2_H;
        int offset = y * LIFE_FINE_W + x;
        lf2_pack_fast(&planet_inputs[i], old_phase, fine_energy,
                      fine_driver_snapshot, fine_generation, x, y);
        lf2_queue_direct(&planet_inputs[i], next_phase + offset, fine_energy + offset);
        if (i % 4 == 3) {
            if (i == 3) PLANET_TRACE_MARK(TISSUE_FIRST_FLUSH);
            rspq_flush();
        }
    }
    lf2_fence_direct();
    PLANET_TRACE_MARK(TISSUE_FLUSH_END);
}

#ifdef PLANET_VERIFY_STATE
static uint32_t planet_state_crc(uint32_t crc, const void *data, size_t len) {
    const uint8_t *bytes = data;
    while (len--) {
        crc ^= *bytes++;
        for (int i = 0; i < 8; i++) {
            crc = (crc >> 1) ^ ((0u - (crc & 1u)) & 0xEDB88320u);
        }
    }
    return crc;
}
#endif
static void __attribute__((noreturn)) planet_main(void) {
    display_init(RESOLUTION_320x240, DEPTH_16_BPP, 3, GAMMA_NONE, FILTERS_RESAMPLE);
    p_vi_previous = *p_vi_origin;
    register_VI_handler(planet_vi);
    lf2_init();
#if PLANET_RSP_GEOMETRY
    p_geometry_overlay = rspq_overlay_register(&rsp_planet_geometry);
#endif
    planet_init();
#if PLANET_PREPACK
    planet_init_uv();
#endif
    reset_world(); planet_ground(); for (int g = 0; g < 2; g++) for (int b = 0; b < LIFE_FINE_BANDS; b++) planet_band(b, b * 24, 24, g);
    float rot = .15f, spin = 0, tilt = .30f, R = 106; surface_t *shown = NULL; uint32_t f = 0, tk[6] = { 0 };
    uint32_t total_passes = 0, sample_queued = 0;
    uint32_t sample_rdp = 0, sample_dp_frames = 0, sample_vi = 0;
    bool measured = false;
    debugf("LIFE,PLANET_READY,variant=%s,counter_hz=%lu\n", PLANET_VARIANT, (unsigned long)TICKS_PER_SECOND);
    uint32_t started = TICKS_READ(), last = started;
    for (;; f++) {
#ifdef PLANET_TRACE
        p_trace_begin(total_passes);
#endif
        joypad_poll(); joypad_inputs_t in = joypad_get_inputs(JOYPAD_PORT_1); joypad_buttons_t p = joypad_get_buttons_pressed(JOYPAD_PORT_1), h = joypad_get_buttons_held(JOYPAD_PORT_1);
        float sx = abs(in.stick_x) > 8 ? in.stick_x / 80.f : (h.d_right - h.d_left), sy = abs(in.stick_y) > 8 ? in.stick_y / 80.f : (h.d_up - h.d_down);
#ifdef PLANET_AUTO                              /* a scripted player for the film and for testing the controls */
        sx = f > 700 && f < 1100 ? .5f : 0; sy = f > 1000 && f < 1030 ? 1 : f > 1760 && f < 1800 ? -1 : 0; h.b = f >= 1240 && f < 1300; h.a = f >= 1500 && f < 1560; p.z = f == 1420; h.c_up = f > 1700 && f < 1732; h.c_down = f > 2150 && f < 2182;
#endif
#ifdef PLANET_AUTO_ZOOM
        h.c_up = f >= 1140 && f < 1172;
        h.c_down = f >= 1380 && f < 1412;
#endif
        spin += (sx * .006f + .0002f - spin) * .15f; rot += spin; rot -= floorf(rot); tilt = p_cl(tilt + sy * .02f, -.9f, .9f); if (h.c_up) R = p_cl(R * 1.02f, 60, 230); if (h.c_down) R = p_cl(R / 1.02f, 60, 230);
        /* what lies under the middle of the picture: x = 0, y = 0, z = 1 */
        int mx = (int)((rot + .5f) * 32) & 31, my = (int)p_cl((sinf(tilt) * -1.f * -1.f * .5f + .5f) * 32, 0, 31);
        if (p.start || p.r) { if (p.r) mode = (mode + 1) % 3; reset_world(); f = 0; }
        if (h.a && f % 3 == 0) disturbance(1, mx, my, 2); if (h.b && f % 3 == 0) disturbance(0, mx, my, 3); if (p.z) disturbance(2, mx, my, 3);
        int band = f % LIFE_FINE_BANDS, first = band * BAND_ROWS;
        bool macro = (f + 1) % LIFE_MACRO_PERIOD == 0;
#ifndef PLANET_CADENCE
#define PLANET_CADENCE 1
#endif
        bool show = PLANET_CADENCE == 1 || f % PLANET_CADENCE != 0;
        uint32_t draw_ticks = 0;
        if (show && macro) {
            uint32_t begin = TICKS_READ();
            PLANET_TRACE_SET(DRAW_BEGIN, begin);
            shown = display_get();
            planet_draw(shown, rot, tilt, R);
            PLANET_TRACE_MARK(DRAW_END);
            draw_ticks += TICKS_READ() - begin;
        }
        uint32_t chem_start = TICKS_READ();
        PLANET_TRACE_SET(CHEM_BEGIN, chem_start);
        if (macro) sim_step();
        uint32_t chem_end = TICKS_READ();
        PLANET_TRACE_SET(CHEM_END, chem_end);
        uint32_t chem_ticks = chem_end - chem_start;
        uint32_t tissue_start = TICKS_READ();
        if (!band) { memcpy(fine_driver_snapshot, macro_driver, sizeof macro_driver); planet_ground(); }
        planet_begin_band(first);
        uint32_t tissue_ticks = TICKS_READ() - tissue_start;
        if (show && !macro) {
            uint32_t begin = TICKS_READ();
            PLANET_TRACE_SET(DRAW_BEGIN, begin);
            shown = display_get();
            planet_draw(shown, rot, tilt, R);
            PLANET_TRACE_MARK(DRAW_END);
            draw_ticks += TICKS_READ() - begin;
        }
        tissue_start = TICKS_READ();
        PLANET_TRACE_SET(TISSUE_JOIN, tissue_start);
        if (!lf2_wait_direct_slot(0)) abort();
        uint32_t ground_start = TICKS_READ();
        PLANET_TRACE_SET(TISSUE_READY, ground_start);
        tissue_ticks += ground_start - tissue_start;
        for (int b = 0; b < LIFE_FINE_BANDS; b++) p_age[b]++;
        planet_band(band, first, BAND_ROWS, planet_texture_slot(band));
        if (band == LIFE_FINE_BANDS - 1) { micro_current ^= 1; fine_generation++; }
        uint32_t ground_end = TICKS_READ();
        PLANET_TRACE_SET(GROUND_END, ground_end);
        uint32_t ground_ticks = ground_end - ground_start;
        total_passes++;
#ifdef PLANET_VERIFY_STATE
        if (total_passes == 60 || total_passes == 120) {
            uint32_t crc = planet_state_crc(~0u, STATE_PLANE(current), sizeof(Cell) * CELLS);
            crc = planet_state_crc(crc, micro_phase[micro_current], sizeof(micro_phase[0]));
            crc = planet_state_crc(crc, fine_energy, sizeof(fine_energy));
            debugf("LIFE,PLANET_STATE,passes=%lu,gen=%lu,crc=%08lx\n",
                   total_passes, fine_generation, ~crc);
        }
#endif
        tk[0] += chem_ticks; tk[1] += tissue_ticks; tk[2] += ground_ticks; tk[3] += draw_ticks;
        if (total_passes % 60 == 0) {
            uint32_t end = TICKS_READ();
            /* Snapshot the two DP interrupt counters as one observation. */
            disable_interrupts();
            uint32_t dp_ticks = p_rdp, dp_frames = p_rdp_frames, vi_frames = p_vi_frames;
            uint32_t queued = p_queued_frames;
            enable_interrupts();
            debugf("LIFE,PLANET_SAMPLE,passes=60,shown=%lu,loop=%lu,chem=%lu,tissue=%lu,ground=%lu,draw=%lu,points=%lu,stars=%lu,air=%lu,tri=%lu,wait=%lu,rdp=%lu,dp_frames=%lu,vi=%lu,late=%lu,reused=%lu,cache=%lu\n",
                queued - sample_queued, end - last, tk[0], tk[1], tk[2], tk[3],
                p_tk[0], p_tk[1], p_tk[2], p_tk[3], p_tk[4],
                dp_ticks - sample_rdp, dp_frames - sample_dp_frames, vi_frames - sample_vi, p_late, p_reused, p_tk[5]);
#if PLANET_RSP_GEOMETRY
            debugf("LIFE,PLANET_GEOMETRY,passes=%lu,triangles=%lu,queue_ticks=%lu\n",
                total_passes, p_geometry_triangles, p_geometry_ticks);
            p_geometry_ticks = p_geometry_triangles = 0;
#endif
            p_reused = 0;
            sample_rdp = dp_ticks;
            sample_dp_frames = dp_frames;
            sample_vi = vi_frames;
            sample_queued = queued;
            memset(p_tk, 0, sizeof p_tk);
            memset(tk, 0, sizeof tk);
            last = end;
            if (!measured && end - started >= PLANET_MEASURE_SECONDS * (uint32_t)TICKS_PER_SECOND) {
                measured = true;
#ifdef PLANET_TRACE
                p_trace_dump();
#endif
                debugf("LIFE,PLANET_DONE,passes=%lu,shown=%lu,vi=%lu,ticks=%lu,late=%lu\n",
                    total_passes, queued, vi_frames, end - started, p_late);
            }
        }
    }
}
