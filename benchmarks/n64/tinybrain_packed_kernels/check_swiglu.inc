#include "swiglu.h"

#ifdef TB_PK_N64_CHECK
#define SW_LOG debugf
static inline uint32_t sw_stamp(void)
{
    uint32_t v;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                      : "=r"(v) :: "memory");
    return v;
}
#else
#define SW_LOG printf
#endif

static float sw_gate[512], sw_up[512], sw_cpu[512], sw_quant[512];
static int32_t sw_exact[512];
static _Alignas(16) struct {
    uint32_t before[4];
    float out[512];
    uint32_t after[4];
} sw_result;
static unsigned sw_bad, sw_seen;
static int sw_lut[513];

static __attribute__((noinline)) void sw_cpu_loop(const float *gate, float *up)
{
    enum { HIDDEN = 512 };
    /* READER LOOP */
}

/* Independent scalar specification. No magic bias or gate-address
 * multipliers, and recompute all table entries in double. */
static int sw_even(double x)
{
    int i = (int)fabs(x);
    double f = fabs(x) - i;
    if (f > 0.5 || (f == 0.5 && (i & 1))) ++i;
    return x < 0 ? -i : i;
}

static double sw_step(const float *a)
{
    float m = 0;
    for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(a[i]));
    int e = 0;
    if (m != 0.f) frexpf(m, &e);
    double step = ldexp(1., e - 15);
    return sw_even(m / step) > 32767 ? step * 2 : step;
}

static void sw_reference(void)
{
    for (int b = 0; b < 512; b += 32) {
        float gv[32], uv[32];
        bool wide = false;
        for (int j = 0; j < 32; ++j)
            if (fabsf(sw_gate[b+j]) >= 128.f || fabsf(sw_up[b+j]) >= 128.f) wide = true;
        for (int j = 0; j < 32; ++j) {
            float g = sw_gate[b+j], u = sw_up[b+j];
            bool live = !wide || (g >= -80.f && g != 0.f && u != 0.f);
            gv[j] = live ? g : 0.f;
            uv[j] = live ? u : 0.f;
        }
        double gs = sw_step(gv), us = sw_step(uv);
        for (int i = b; i < b + 32; ++i) {
            int g = sw_even(gv[i-b] / gs), u = sw_even(uv[i-b] / us);
            int x = (int)fmin(32767., fabs(g * gs) * 2048. + 0.5);
            double frac = (x % 64) / 64.;
            int s = (int)(0.5 + (1.-frac) * sw_lut[x/64] + frac * sw_lut[x/64+1]);
            int r = (int)(0.5 + fabs((double)g) * s / 32768.);
            sw_exact[i] = ((g > 0 ? g : 0) - r) * u;
            sw_quant[i] = (float)(gs * us * sw_exact[i]);
        }
    }
}

extern const uint16_t (*tb_pk_sw_audit(const uint16_t **knots))[2][8];
static void sw_check_raw(void)
{
    const uint16_t *knots;
    const uint16_t (*pairs)[2][8] = tb_pk_sw_audit(&knots);
    for (unsigned i = 0; i <= 512; ++i)
        sw_bad += knots[i] != sw_lut[i];
    for (unsigned i = 0; i < 512; ++i) {
        uint32_t raw = ((uint32_t)pairs[i/8][0][i%8] << 16) | pairs[i/8][1][i%8];
        if (raw != (uint32_t)sw_exact[i]) {
            if (!sw_bad)
                SW_LOG("SW,RAW,case=%u,i=%u,got=%08x,expected=%08x\n",
                       sw_seen, i, (unsigned)raw, (unsigned)sw_exact[i]);
            ++sw_bad;
        }
    }
    ++sw_seen;
}

static void sw_fixture(unsigned which)
{
    if (which == 0) {
        /* Eight pairs of actual 64-row packed outputs. */
        for (unsigned band = 0; band < 8; ++band) {
            sw_band = band + 1;
            sw_bad += run_case(shapes[0], TB_PK_Q4, tb_pk_project);
            memcpy(sw_gate + band * 64, result.output, 256);
            memcpy(sw_up + band * 64, result.output + 64, 256);
        }
        sw_band = 0;
        return;
    }
    for (unsigned i = 0; i < 512; ++i) {
        float x = ((int)(pattern(i,which,1,11) & 65535) - 32768) * 0x1p-15f;
        float u = ((int)(pattern(i,which,2,13) & 65535) - 32768) * 0x1p-15f;
        float g = 4 * x;
        u *= 2;
        if (which == 2) {
            g = (i - 255.5f) / 16.f;
            u = i & 1 ? 1.f : -1.f;
        } else if (which == 3) {
            static const float edge[] = {
                0.f, -0.f, 0x1p-40f, -0x1p-40f, -0.25f, 0.25f, -1.f, 1.f,
                -8.f, 8.f, -16.f, 16.f, -79.f, 79.f, -80.f, 80.f,
                -80.01f, 80.01f, -127.f, 127.f, -65504.f, 0x1.fffffep+6f
            };
            g = edge[(i / 16) % (sizeof edge / sizeof *edge)];
            u = i & 1 ? -1.f : 1.f;
        } else if (which == 4) {
            g = i & 1 ? -0.f : 0.f;
            u = i & 2 ? 65504.f : -65504.f;
        } else if (which == 5) {
            /* Deliberately mix an inactive outlier with small active lanes. */
            if (!(i % 32)) { g = -65504.f; u = 0.f; }
        } else if (which == 6) {
            g = i % 32 ? ((int)(i % 32) - 15.5f) * 0x1p-14f : 0x1.fffffep-1f;
            u = i & 1 ? -0x1.fffep-1f : 0.5f;
        } else if (which == 7) {
            /* Below the sigmoid table's last nonzero tail. */
            g = -16.f;
            u = i & 1 ? 1.f : -1.f;
        } else if (which >= 8) {
            g = ldexpf(x, (int)((which + i / 32) % 43) - 35);
            u = ldexpf(u, (int)((which * 17 + i / 32) % 42) - 35);
            if (g <= -128) g = -127.f;
            if (u <= -128) u = -127.f;
            if (fabsf(g) < 0x1p-40f) g = 0.f;
            if (fabsf(u) < 0x1p-40f) u = 0.f;
        }
        sw_gate[i] = g;
        sw_up[i] = u;
    }
}

/* Check the next actual preparer. Both formats quantize the same two
 * 256-element slabs. Decode the Q4 activation pairs to verify this. */
static struct tb_pk_input sw_down_cpu, sw_down_rsp;
static void sw_down_changes(unsigned which, bool cpu_q4)
{
    static struct tb_pk_input a, b;
#ifdef TB_PK_N64_CHECK
    unsigned start = sw_stamp();
#endif
    bool cpu_q6 = tb_pk_prepare(&a, TB_PK_Q6_HALF, sw_cpu, 512);
#ifdef TB_PK_N64_CHECK
    unsigned mid = sw_stamp();
#endif
    bool rsp_q6 = tb_pk_prepare(&b, TB_PK_Q6_HALF, sw_result.out, 512);
#ifdef TB_PK_N64_CHECK
    unsigned end = sw_stamp();
    SW_LOG("SWQ6,%u,cpu=%u,rsp=%u\n", which, mid-start, end-mid);
#endif
    /* Some host stress products are subnormal on the original CPU path.
     * Both down formats explicitly reject these. Never read stale codes. */
    unsigned subnormal = 0;
    for (unsigned i = 0; i < 512; ++i) {
        uint32_t mag = bits(sw_cpu[i]) & 0x7fffffff;
        subnormal += mag && mag < 0x00800000;
    }
    sw_bad += !rsp_q6 || (cpu_q4 != !subnormal) || (cpu_q6 != !subnormal);
    if (!cpu_q4 || !cpu_q6 || !rsp_q6) {
        SW_LOG("SWREJECT,%u,cpu_subnormal=%u,q4=%u,q6=%u,rsp6=%u\n",
               which, subnormal, (unsigned)cpu_q4, (unsigned)cpu_q6, (unsigned)rsp_q6);
        return;
    }
    unsigned changed = 0;
    for (unsigned slab = 0; slab < 2; ++slab) {
        sw_bad += bits(a.alpha[slab]) != bits(sw_down_cpu.alpha[slab]);
        sw_bad += bits(b.alpha[slab]) != bits(sw_down_rsp.alpha[slab]);
        for (unsigned i = 0; i < 256; i += 2) {
            const int8_t *x = a.act.q6[slab].code, *y = b.act.q6[slab].code;
            const int16_t *p = sw_down_cpu.act.q4[slab], *q = sw_down_rsp.act.q4[slab];
            unsigned j = i / 16 * 16 + (i / 2) % 8;
            sw_bad += p[j] != x[i+1] || p[j+8] != 16*x[i] - x[i+1];
            sw_bad += q[j] != y[i+1] || q[j+8] != 16*y[i] - y[i+1];
            changed += (x[i] != y[i]) + (x[i+1] != y[i+1]);
        }
    }
    SW_LOG("SWDOWN,%u,codes=%u,alpha=%u\n", which, changed,
           (unsigned)(bits(sw_down_cpu.alpha[0]) != bits(sw_down_rsp.alpha[0])) +
           (unsigned)(bits(sw_down_cpu.alpha[1]) != bits(sw_down_rsp.alpha[1])));
}

static unsigned check_swiglu(void)
{
    for (int j = 0; j <= 512; ++j)
        sw_lut[j] = (int)(.5 + 32768. / (1. + exp(j / 32.)));
#ifdef TB_PK_N64_CHECK
    const unsigned tests = 9;
#else
    const unsigned tests = 128;
#endif
    for (unsigned c = 0; c < tests; ++c) {
        sw_fixture(c);
        sw_reference();
        for (unsigned k = 0; k < 4; ++k)
            sw_result.before[k] = sw_result.after[k] = poison_word;
        memcpy(sw_cpu, sw_up, sizeof sw_up);
        memcpy(sw_result.out, sw_up, sizeof sw_up);
#ifdef TB_PK_N64_CHECK
        uint32_t begin = sw_stamp();
#endif
        sw_cpu_loop(sw_gate, sw_cpu);
#ifdef TB_PK_N64_CHECK
        uint32_t cpu_done = sw_stamp();
#endif
        bool cpu_q4 = tb_pk_prepare(&sw_down_cpu, TB_PK_Q4, sw_cpu, 512);
#ifdef TB_PK_N64_CHECK
        uint32_t cpu_down = sw_stamp();
        uint32_t rsp_start = sw_stamp();
#endif
        if (tb_pk_swiglu(&sp, sw_gate, sw_result.out) != TB_PK_SW_OK)
            return sw_bad + 1;
#ifdef TB_PK_N64_CHECK
        uint32_t rsp_done = sw_stamp();
#endif
        sw_bad += !tb_pk_prepare(&sw_down_rsp, TB_PK_Q4, sw_result.out, 512);
#ifdef TB_PK_N64_CHECK
        uint32_t rsp_down = sw_stamp();
#endif
        sw_check_raw();
        sw_down_changes(c, cpu_q4);
        for (unsigned k = 0; k < 4; ++k)
            sw_bad += sw_result.before[k] != poison_word || sw_result.after[k] != poison_word;
        unsigned changed = 0;
        float peak = 0;
#ifndef TB_PK_N64_CHECK
        double l1 = 0., squared = 0., energy = 0.;
#endif
        for (unsigned i = 0; i < 512; ++i) {
            float got = sw_result.out[i];
            sw_bad += !isfinite(got) || bits(got) != bits(sw_quant[i]);
            changed += bits(got) != bits(sw_cpu[i]);
            float d = fabsf(got - sw_cpu[i]);
            peak = fmaxf(peak, d);
#ifndef TB_PK_N64_CHECK
            l1 += d;
            squared += (double)d * d;
            energy += (double)sw_cpu[i] * sw_cpu[i];
#endif
        }
#ifdef TB_PK_N64_CHECK
        struct tb_pk_sw_stamps t = tb_pk_sw_times;
        SW_LOG("SW,%u,cpu=%u,prep=%u,load=%u,in=%u,launch=%u,join=%u,out=%u,fold=%u,wall=%u,changed=%u,peak=%08x,bad=%u\n",
               c, (unsigned)(cpu_done-begin), (unsigned)(t.prepared-t.start), (unsigned)(t.loaded-t.prepared),
               (unsigned)(t.staged-t.loaded), (unsigned)(t.launched-t.staged),
               (unsigned)(t.halted-t.launched), (unsigned)(t.returned-t.halted),
               (unsigned)(t.end-t.returned), (unsigned)(t.end-t.start), changed, (unsigned)bits(peak), sw_bad);
        SW_LOG("SWCALL,%u,cpu=%u,cpu_q4=%u,rsp=%u,rsp_q4=%u,cpu_total=%u,rsp_total=%u\n", c,
               (unsigned)(cpu_done-begin), (unsigned)(cpu_down-cpu_done),
               (unsigned)(rsp_done-rsp_start), (unsigned)(rsp_down-rsp_done),
               (unsigned)(cpu_down-begin), (unsigned)(rsp_down-rsp_start));
        sc64aux_poll();
#else
        SW_LOG("SW,%u,%u,%.10g,%.10g,%.10g,%.10g,%u\n", c, changed,
               l1 / 512., squared, energy, (double)peak, sw_bad);
#endif
    }
    /* Active wide lane. Run the original loop only after proving an
     * untouched destination and unchanged code residency. */
    sw_fixture(1);
    unsigned prior = sp.loaded;
    sw_gate[511] = 65504.f;
    sw_up[511] = 1.f;
    memcpy(sw_result.out, sw_up, sizeof sw_up);
    sw_bad += tb_pk_swiglu(&sp, sw_gate, sw_result.out) != TB_PK_SW_CPU;
    sw_bad += memcmp(sw_result.out, sw_up, sizeof sw_up) != 0 || prior != sp.loaded;
    sw_cpu_loop(sw_gate, sw_result.out);
    sw_bad += sw_result.out[511] != 65504.f;
    sw_gate[511] = 1.f;
    sw_up[511] = -128.f;
    memcpy(sw_result.out, sw_up, sizeof sw_up);
    sw_bad += tb_pk_swiglu(&sp, sw_gate, sw_result.out) != TB_PK_SW_CPU;
    sw_bad += memcmp(sw_result.out, sw_up, sizeof sw_up) != 0;
    sw_up[511] = 1.f;
    /* Late rejection must leave the entire in-place destination intact. */
    const uint32_t invalid[] = {0x7f800000, 0x7fc00000, 1, 0x47800000};
    for (unsigned i = 0; i < sizeof invalid / sizeof *invalid; ++i) {
        sw_gate[511] = from_bits(invalid[i]);
        memcpy(sw_result.out, sw_up, sizeof sw_up);
        sw_bad += tb_pk_swiglu(&sp, sw_gate, sw_result.out) != TB_PK_SW_CPU;
        sw_bad += memcmp(sw_result.out, sw_up, sizeof sw_up) != 0;
    }
    sw_bad += tb_pk_swiglu(&sp, sw_gate, sw_gate) != TB_PK_SW_ERROR;
    struct tb_pk_sp blocked = {.failed = true};
    sw_bad += tb_pk_swiglu(&blocked, sw_gate, sw_result.out) != TB_PK_SW_ERROR;
    sw_bad += sw_seen != tests;
    SW_LOG("SW,END,cases=%u,checked=%u,bad=%u\n", tests, sw_seen*512, sw_bad);
    return sw_bad;
}
#undef SW_LOG
