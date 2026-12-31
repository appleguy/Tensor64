/* Opt-in combined bare-SP translation unit, sharing one IMEM owner. */
#if defined(TB_PK_RT_WITH_SWIGLU)
#include "swiglu.c"
#elif defined(TB_PK_RT_WITH_ATTENTION)
#include "attention.c"
#else
#include "packed_kernels.c"
#endif
#include "router.h"

_Static_assert(sizeof(struct tb_pk_router) == 36912, "W16 and 24 row shifts");
_Static_assert(2LL*768*32767*32767 < (1LL << 41), "48-bit VMACF");
_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24, "binary32");

static _Alignas(16) int16_t rt_acts[2][768];
static int16_t *rt_act = rt_acts[0];
/* A caller with several inputs names the next one: it is coded while the RSP multiplies this one. */
const float *tb_pk_router_next;
static const float *rt_have;            /* the input whose codes are in the other buffer */
static int rt_shift;
static _Alignas(16) float rt_out[24];

typedef uint32_t rt_word __attribute__((__may_alias__));
static uint32_t rt_le(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}

static float rt_float(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

void tb_pk_router_cpu(const uint8_t *le, const float *x, float *scores)
{
    for (unsigned r = 0; r < 24; ++r) {
        float y = 0;
        for (unsigned i = 0; i < 768; ++i, le += 4)
            y += x[i] * rt_float(rt_le(le));
        scores[r] = y;
    }
}

/* Unsigned magnitude bits. No FPU access before ruling out subnormals,
 * infinities, NaNs and unsupported dynamic range. */
static bool rt_valid(uint32_t m)
{
    return !m || (m >= 0x2d800000u && m <= 0x477fe000u);
}

static int rt_step(uint32_t peak)
{
    /* Rounding a normalized significand >= 2 - 2^-15 would yield
     * 32768. Carry the top 256 mantissas into the next binade. */
    return peak ? (int)((peak + 256) >> 23) - 141 : 0;
}

static float rt_bias(int shift)
{
    /* ulp(1.5 * 2^(23+shift)) == 2^shift, low 16 bits zero. */
    return rt_float(((uint32_t)(150 + shift) << 23) | 0x400000);
}

static int16_t rt_quant(float x, float bias)
{
    const float biased = x + bias;
    uint32_t u;
    memcpy(&u, &biased, sizeof u);
    return (int16_t)signed_half(u & 65535u);
}

#ifdef TB_PK_RT_WIDE
static inline uint32_t rt_word_le(const uint8_t *p)
{
    uint32_t w = *(const rt_word *)(const void *)p;
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    w = (w>>8 & 0xff00ffu) | (w & 0xff00ffu)<<8;
    w = w>>16 | w<<16;
#endif
    return w;
}

/* The same codes, eight rows side by side: one line of dst at a time. The
 * rows are 3,072 bytes apart, so their lines do not meet in the data cache. */
static bool rt_pack_wide(struct tb_pk_router *dst, const uint8_t *le)
{
    int first = 0;
    for (unsigned g = 0; g < 3; ++g) {
        float bias[8];
        for (unsigned r = 0; r < 8; ++r) {
            uint32_t peak = 0, bad = 0;
            const uint8_t *p = le + r*3072;
            for (unsigned i = 0; i < 768; ++i, p += 4) {
                uint32_t m = rt_word_le(p) & 0x7fffffffu;
                bad |= m-1u < 0x2d7fffffu;
                if (peak < m) peak = m;
            }
            if (bad || peak > 0x477fe000u) return false;
            int s = rt_step(peak);
            if (g+r) dst->step[g*8+r] = s;
            else first = s;
            bias[r] = rt_bias(s);
        }
        const float b0 = bias[0], b1 = bias[1], b2 = bias[2], b3 = bias[3],
                    b4 = bias[4], b5 = bias[5], b6 = bias[6], b7 = bias[7];
        int16_t *out = dst->w[g][0];
        for (const uint8_t *p = le, *end = le+3072; p != end; p += 4, out += 8) {
#define RT_ONE(r) out[r] = rt_quant(rt_float(rt_word_le(p + r*3072)), b##r)
            RT_ONE(0); RT_ONE(1); RT_ONE(2); RT_ONE(3);
            RT_ONE(4); RT_ONE(5); RT_ONE(6); RT_ONE(7);
#undef RT_ONE
        }
        le += 8*3072;
    }
    dst->step[0] = first;
#ifndef TB_PK_HOST_TEST
    data_cache_hit_writeback(dst, sizeof *dst);
#endif
    return true;
}

/* The same in RT_STEPS short steps: per eight rows their peaks, then 32 columns at a time. dst may
 * end in the first row of le: the 24 shifts, at its end, are written last. */
enum { RT_STEPS = 2*3*(8+24) };    /* half a row's peak or half of 32 columns at a time */
static int16_t rt_steps[24];
static uint32_t rt_peak, rt_bad;
int tb_pk_router_pack_step(struct tb_pk_router *dst, const uint8_t *le, unsigned step)
{
    const unsigned g = step/64, u = step/2%32, half = step&1;
    if (step >= RT_STEPS) return -1;
    le += g*8*3072;
    if (u < 8) {
        uint32_t peak = half ? rt_peak : 0, bad = half ? rt_bad : 0;
        const uint8_t *p = le + u*3072 + half*1536;
        for (unsigned i = 0; i < 384; ++i, p += 4) {
            uint32_t m = rt_word_le(p) & 0x7fffffffu;
            bad |= m-1u < 0x2d7fffffu;
            if (peak < m) peak = m;
        }
        rt_peak = peak;
        rt_bad = bad;
        if (bad || peak > 0x477fe000u) return -1;
        if (half) rt_steps[g*8+u] = rt_step(peak);
        return 0;
    }
    float bias[8];
    for (unsigned r = 0; r < 8; ++r) bias[r] = rt_bias(rt_steps[g*8+r]);
    int16_t *out = dst->w[g][(u-8)*32+half*16];
    for (const uint8_t *p = le+(u-8)*128+half*64, *end = p+64; p != end; p += 4, out += 8)
        for (unsigned r = 0; r < 8; ++r)
            out[r] = rt_quant(rt_float(rt_word_le(p + r*3072)), bias[r]);
    if (step+1 != RT_STEPS) return 0;
    memcpy(dst->step, rt_steps, sizeof rt_steps);
#ifndef TB_PK_HOST_TEST
    data_cache_hit_writeback(dst, sizeof *dst);
#endif
    return 1;
}
#endif

bool tb_pk_router_pack(struct tb_pk_router *dst, const uint8_t *le)
{
    if (!dst) return false;
    dst->step[0] = 2; /* invalid until every row is ready */
    if (!le) return false;
#ifdef TB_PK_RT_WIDE
    if (!((uintptr_t)le & 3)) return rt_pack_wide(dst, le);
#endif
    int first = 0;
    for (unsigned r = 0; r < 24; ++r, le += 3072) {
        uint32_t peak = 0;
        for (unsigned i = 0; i < 768; ++i) {
            uint32_t m = rt_le(le + i*4) & 0x7fffffffu;
            if (!rt_valid(m)) return false;
            if (peak < m) peak = m;
        }
        int s = rt_step(peak);
        if (r) dst->step[r] = s;
        else first = s;
        float bias = rt_bias(s);
        for (unsigned i = 0; i < 768; ++i)
            dst->w[r/8][i][r%8] = rt_quant(rt_float(rt_le(le + i*4)), bias);
    }
    dst->step[0] = first;
#ifndef TB_PK_HOST_TEST
    data_cache_hit_writeback(dst, sizeof *dst);
#endif
    return true;
}

#ifdef TB_PK_HOST_TEST
static int64_t rt_host_dot[24];
static void rt_model(const struct tb_pk_router *matrix, int s)
{
    for (unsigned r = 0; r < 24; ++r) {
        int64_t dot = 0;
        for (unsigned i = 0; i < 768; ++i)
            dot += rt_act[i] * (int)matrix->w[r/8][i][r%8];
        rt_host_dot[r] = dot;
        rt_out[r] = (float)dot * rt_float((uint32_t)(127 + s + matrix->step[r]) << 23);
    }
}
#else
extern const uint8_t tb_pk_rt_start[], tb_pk_rt_end[];
enum { CODE_ROUTER = CODE_Q8 + 3 };
#endif

#ifdef TB_PK_RT_AUDIT
int64_t tb_pk_router_dot(unsigned r)
{
    if (r >= 24) return 0;
#ifdef TB_PK_HOST_TEST
    return rt_host_dot[r];
#else
    unsigned loc = (0xe90 + (r/8)*48)/4 + (r%8)/2;
    unsigned shift = r%2 ? 0 : 16;
    int64_t hi = signed_half((SP_DMEM[loc] >> shift) & 65535u);
    unsigned mid = (SP_DMEM[loc+4] >> shift) & 65535u;
    unsigned lo = (SP_DMEM[loc+8] >> shift) & 65535u;
    return ((hi*65536 + mid)*65536 + lo)/2;
#endif
}
#endif

#if defined(TB_PK_RT_CLOCK) && !defined(TB_PK_HOST_TEST)
struct tb_pk_rt_stamps tb_pk_rt_times;
#define RT_MARK(f) (tb_pk_rt_times.f = pk_count())
#else
#define RT_MARK(f) ((void)0)
#endif

static bool rt_code(int16_t *act, const float *x, int *shift)
{
    uint32_t peak = 0;
    for (unsigned i = 0; i < 768; ++i) {
        uint32_t m = *(const rt_word *)(x + i) & 0x7fffffffu;
        if (!rt_valid(m)) return false;
        if (peak < m) peak = m;
    }
    *shift = rt_step(peak);
    float bias = rt_bias(*shift);
    for (unsigned i = 0; i < 768; ++i)
        act[i] = rt_quant(x[i], bias);
    return true;
}

enum tb_pk_rt_result tb_pk_router_scores(struct tb_pk_sp *sp,
    const struct tb_pk_router *matrix, const float *x, float *scores)
{
    RT_MARK(start);
    if (!sp || sp->failed || !x || !scores || x == scores)
        return TB_PK_RT_ERROR;
    if (!matrix) return TB_PK_RT_CPU;
    for (unsigned r = 0; r < 24; ++r)
        if (matrix->step[r] < -50 || matrix->step[r] > 1)
            return TB_PK_RT_CPU;

    int shift = rt_shift;
    int16_t *const other = rt_act == rt_acts[0] ? rt_acts[1] : rt_acts[0];
    if (rt_have == x) rt_act = other;
    else if (!rt_code(rt_act, x, &shift)) return TB_PK_RT_CPU;
    rt_have = NULL;
    RT_MARK(prepared);
#ifdef TB_PK_HOST_TEST
    rt_model(matrix, shift);
#else
    if (sp->loaded != CODE_ROUTER) {
        size_t n = (uintptr_t)tb_pk_rt_end - (uintptr_t)tb_pk_rt_start;
        if (!n || n > 4096 || (n & 7) || ((uintptr_t)tb_pk_rt_start & 7) ||
            !transfer(0x1000, tb_pk_rt_start, n, false))
            goto fault;
        sp->loaded = CODE_ROUTER;
    }
    RT_MARK(loaded);
    data_cache_hit_writeback(rt_act, sizeof rt_acts[0]);
    data_cache_hit_invalidate(rt_out, sizeof rt_out);
    if (!transfer(0, rt_act, sizeof rt_acts[0], false) ||
        !transfer(0xe00, matrix->step, sizeof matrix->step, false))
        goto fault;
    SP_DMEM[CONFIG/4] = PhysicalAddr(matrix->w);
    SP_DMEM[CONFIG/4 + 1] = 173 + shift;
    RT_MARK(staged);
    start_tile(0);
    RT_MARK(launched);
    if (tb_pk_router_next &&
        rt_code(rt_act == rt_acts[0] ? rt_acts[1] : rt_acts[0], tb_pk_router_next, &rt_shift)) rt_have = tb_pk_router_next;
    tb_pk_router_next = NULL;
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    if (!wait_sp(done | DMA_MASK, done))
        goto fault;
    RT_MARK(halted);
    if (!transfer(0xe30, rt_out, sizeof rt_out, true))
        goto fault;
    data_cache_hit_invalidate(rt_out, sizeof rt_out);
    RT_MARK(returned);
#endif
    memcpy(scores, rt_out, sizeof rt_out);
    RT_MARK(end);
    return TB_PK_RT_OK;
#ifndef TB_PK_HOST_TEST
fault:
    sp->failed = true;
    return TB_PK_RT_ERROR;
#endif
}
#undef RT_MARK
