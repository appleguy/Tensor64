/* RDP TLUT dequant probe (b-5fbif.4): CI8/CI4 weight codes -> 16-bit values through the palette,
 * in copy and 1-cycle modes, written to RDRAM, checked against pal[code] on the CPU.
 * Extra row (speculative): combiner TEX0*PRIM as an 8-bit multiply. Prints T64TLUT lines; see RUN.md. */
#include <libdragon.h>
#include <inttypes.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"

#define W 256
#define H 64
#define NT (W * H)
enum { R1 = 1, R2 = 5 };
enum { COPY, ONECYC, COMB };
static const char *const mname[3] = {"copy", "1cycle", "comb_tex_x_prim"};

static uint16_t pal[256] __attribute__((aligned(16)));
static surface_t ci8, ci4, out;
static uint32_t lcg = 0x7464u;
static uint32_t rnd(void) { lcg = lcg * 1664525u + 1013904223u; return lcg >> 8; }
static uint32_t crc_byte(uint32_t crc, uint8_t byte)
{
    crc ^= byte;
    for (unsigned bit = 0; bit < 8; bit++)
        crc = (crc >> 1) ^ (0xedb88320u & (uint32_t)-(int32_t)(crc & 1u));
    return crc;
}

static int code_at(int fmt4, int i)
{
    const uint8_t *p = fmt4 ? ci4.buffer : ci8.buffer;
    return fmt4 ? (p[i >> 1] >> ((i & 1) ? 0 : 4)) & 15 : p[i];
}

/* 5-bit channel -> 8-bit expand, (c8 * 0x80 + 0x80) >> 8 in the combiner, truncate to 5 bits on write. */
static unsigned comb_expect(unsigned c)
{
    unsigned o = 0;
    for (int s = 11; s >= 1; s -= 5) {
        unsigned c5 = (c >> s) & 31, c8 = (c5 << 3) | (c5 >> 2);
        o |= (((c8 * 0x80u + 0x80u) >> 8) >> 3) << s;
    }
    return o;
}

static void setup(int mode, int fmt4)
{
    if (mode == COPY) {
        rdpq_set_mode_copy(false);
    } else {
        rdpq_set_mode_standard();
        rdpq_mode_dithering(DITHER_NONE_NONE);
        if (mode == ONECYC) {
            rdpq_mode_combiner(RDPQ_COMBINER_TEX);
        } else {
            rdpq_set_prim_color(RGBA32(0x80, 0x80, 0x80, 0xFF));
            rdpq_mode_combiner(RDPQ_COMBINER1((TEX0, 0, PRIM, 0), (TEX0, 0, PRIM, 0)));
        }
    }
    rdpq_mode_tlut(TLUT_RGBA16);
    rdpq_tex_upload_tlut(pal, 0, fmt4 ? 16 : 256);
}

static uint32_t run(int mode, int fmt4, int reps)
{
    /* surface_alloc uses an uncached alias. Do not issue CACHE there. */
    memset(UncachedAddr(out.buffer), 0, NT * 2);
    rspq_wait();
    uint32_t t0 = TICKS_READ();
    rdpq_attach(&out, NULL);
    rdpq_set_color_image(&out);
    setup(mode, fmt4);
    for (int r = 0; r < reps; r++) rdpq_tex_blit(fmt4 ? &ci4 : &ci8, 0, 0, NULL);
    rdpq_sync_full(NULL, NULL);
    rdpq_detach_wait();
    uint32_t t = TICKS_READ() - t0;
    return t;
}

int main(void)
{
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    t64_status_init("rdp_tlut_dequant_probe", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    rspq_init();
    rdpq_init();
    ci8 = surface_alloc(FMT_CI8, W, H);
    ci4 = surface_alloc(FMT_CI4, W, H);
    out = surface_alloc(FMT_RGBA16, W, H);
    for (int i = 0; i < 256; i++) pal[i] = rnd();      /* arbitrary 16-bit codebook */
    data_cache_hit_writeback(pal, sizeof(pal));
    for (int i = 0; i < NT; i++) ((uint8_t *)UncachedAddr(ci8.buffer))[i] = rnd();
    for (int i = 0; i < NT / 2; i++) ((uint8_t *)UncachedAddr(ci4.buffer))[i] = rnd();
    debugf("T64TLUT,BEGIN,w=%d,h=%d,ticks_per_s=%lu,out_phys=%08lx,out_stride=%u,out_fmt=%u\n",
           W, H, (unsigned long)TICKS_PER_SECOND, (unsigned long)PhysicalAddr(out.buffer),
           out.stride, out.flags & SURFACE_FLAGS_TEXFORMAT);
    memset(UncachedAddr(out.buffer), 0x5a, NT * 2);
    volatile uint16_t *pixels = UncachedAddr(out.buffer);
    const uint16_t before_fill = pixels[0];
    rdpq_attach(&out, NULL);
    rdpq_set_mode_fill(RGBA32(255, 0, 0, 255));
    rdpq_fill_rectangle(0, 0, W, H);
    rdpq_fence();
    rspq_wait();
    const uint16_t attached = pixels[0];
    rdpq_detach_wait();
    const uint16_t fill = pixels[0];
    debugf("T64TLUT,FILL,out0=%04x,before=%04x,attached=%04x,dp_start=%08lx,dp_end=%08lx,dp_current=%08lx,dp_status=%08lx\n",
           fill, before_fill, attached, (unsigned long)*(volatile uint32_t *)0xA4100000u,
           (unsigned long)*(volatile uint32_t *)0xA4100004u,
           (unsigned long)*(volatile uint32_t *)0xA4100008u,
           (unsigned long)*(volatile uint32_t *)0xA410000Cu);
    if (before_fill != 0x5a5au || attached != 0xf801u || fill != 0xf801u) {
        debugf("T64TLUT,END,errors=1,pass=0,reason=fill_readback\n");
        t64_status_update(&(t64_status_data){.phase = "FAILED", .reason = "RDP fill readback"});
        for (;;) { sc64aux_poll(); wait_ms(10); }
    }
    static const int cfg[5][2] = {{COPY, 0}, {COPY, 1}, {ONECYC, 0}, {ONECYC, 1}, {COMB, 0}};
    unsigned errors = 0;
    for (int k = 0; k < 5; k++) {
        int m = cfg[k][0], f4 = cfg[k][1];
        t64_status_update(&(t64_status_data){.phase = "tlut rows", .token = (unsigned)k, .tokens = 5});
        uint32_t t1 = run(m, f4, R1), t2 = run(m, f4, R2);
        uint32_t slope = (t2 - t1) / (R2 - R1);
        if (!slope) slope = 1;
        const volatile uint16_t *o = UncachedAddr(out.buffer);
        unsigned mis = 0, xr = 0, maxe = 0;
        uint32_t actual_crc = ~0u, expected_crc = ~0u;
        for (int i = 0; i < NT; i++) {
            unsigned w = pal[code_at(f4, i)], want = m == COMB ? comb_expect(w) : w;
            unsigned d = (o[i] ^ want) & (m == COMB ? 0xFFFEu : 0xFFFFu);
            unsigned mask = m == COMB ? 0xfffeu : 0xffffu;
            unsigned actual = o[i] & mask, expected = want & mask;
            actual_crc = crc_byte(crc_byte(actual_crc, actual >> 8), actual);
            expected_crc = crc_byte(crc_byte(expected_crc, expected >> 8), expected);
            if (d) { mis++; xr |= d; }
            for (int s = 11; m == COMB && s >= 1; s -= 5) {
                int e = (int)((o[i] >> s) & 31) - (int)((want >> s) & 31);
                if ((unsigned)(e < 0 ? -e : e) > maxe) maxe = e < 0 ? -e : e;
            }
        }
        if (m == COPY) errors += mis;
        uint64_t kbps = (uint64_t)2 * NT * (TICKS_PER_SECOND / 1000) / slope;
        uint64_t mtx = (uint64_t)NT * (TICKS_PER_SECOND / 1000) / slope;
        debugf("T64TLUT,RUN,mode=%s,fmt=%s,texels=%d,ticks_r1=%lu,ticks_r5=%lu,ticks_per_pass=%lu,"
               "out_kBps=%llu,ktexel_s=%llu,rdram_rd_bytes=%d,rdram_wr_bytes=%d,mismatch=%u,xor=0x%04x,max_chan_err=%u,out0=%04x%04x,want0=%04x%04x,crc=%08lx,want_crc=%08lx\n",
               mname[m], f4 ? "ci4" : "ci8", NT, (unsigned long)t1, (unsigned long)t2, (unsigned long)slope,
               (unsigned long long)kbps, (unsigned long long)mtx, f4 ? NT / 2 : NT, 2 * NT, mis, xr, maxe,
               o[0], o[1], pal[code_at(f4, 0)], pal[code_at(f4, 1)],
               (unsigned long)~actual_crc, (unsigned long)~expected_crc);
    }
    debugf("T64TLUT,END,errors=%u,pass=%d\n", errors, errors == 0);
    t64_status_update(&(t64_status_data){.phase = "done", .token = 5, .tokens = 5,
                                         .verification = errors == 0 ? "copy rows exact" : "copy rows mismatch"});
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
