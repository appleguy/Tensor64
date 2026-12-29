/* Single translation unit with the original SP owner and bounded DMA
 * functions. Existing projection, attention, SwiGLU and router files stay
 * independently buildable. */
#if defined(TB_PK_AP_WITH_ROUTER)
#include "router.c"
#elif defined(TB_PK_AP_WITH_SWIGLU)
#include "swiglu.c"
#elif defined(TB_PK_AP_WITH_ATTENTION)
#include "attention.c"
#else
#include "packed_kernels.c"
#endif
#include "activation.h"

enum { AP_PC = 0x800, AP_COMMAND = 0xc00, AP_FLAGS = 0xd50, AP_BASE_BYTES = 96 };
struct ap_descriptor {
    uint16_t hi, lo;
    int16_t shift;
    uint16_t sign;
};
static _Alignas(16) struct {
    struct ap_descriptor d[3];
    uint16_t groups, q4, flags, pad;
    uint16_t k0[8], k1[8], factor[16];
    struct ap_descriptor value[24];
} ap_cmd = {
    .k0 = {127,128,0x7f80,512,1,0x8000,64,0x7fff},
    .k1 = {256,0xfffc,16,0xffff,0xc42,128,32,0},
    .factor = {0,1,2,4,8,16,32,64,128,256,512,1024,2048,4096}
};
static _Alignas(16) uint8_t ap_flags[96];
_Static_assert(sizeof ap_cmd == AP_BASE_BYTES + 192 && sizeof(struct ap_descriptor) == 8,
               "activation DMA command layout");
_Static_assert(768*sizeof(float) == AP_COMMAND && TB_PK_MAX_SLABS == 3,
               "activation DMEM extent");
_Static_assert(TB_PK_Q4_ACT == 528 && TB_PK_Q6_ACT == 288, "SP output strides");

typedef uint32_t ap_word __attribute__((__may_alias__));

static struct ap_descriptor ap_multiplier(float inv)
{
    uint32_t u;
    memcpy(&u, &inv, sizeof u);
    return (struct ap_descriptor){
        .hi = 128 | ((u >> 16) & 127), .lo = (uint16_t)u,
        .shift = (int)((u >> 23) & 255) - 252,
        .sign = (u >> 16) & 0x8000
    };
}

/* Retain the reader's two FP32 divisions and signed first peak, even
 * when a later, opposite-signed element has the same magnitude. */
static bool ap_scales(struct tb_pk_input *dst, enum tb_pk_format format,
                      const float *x, unsigned slabs)
{
    ap_cmd.groups = slabs;
    ap_cmd.q4 = format == TB_PK_Q4;
    ap_cmd.flags = 0;
    for (unsigned b = 0; b < slabs; ++b, x += 256) {
        uint32_t peak = 0, mag = 0;
        for (unsigned j = 0; j < 256; ++j) {
            uint32_t word = *(const ap_word *)(x+j);
            uint32_t m = word & 0x7fffffffu;
            if (m >= 0x7f800000u || (m && m < 0x00800000u))
                return false;
            if (m > mag) {
                peak = word;
                mag = m;
            }
        }
        if (mag && mag < 0x04000000u) return false;
        float p, inv = 0.f;
        memcpy(&p, &peak, sizeof p);
        if (mag) inv = -127.f / p;
        float alpha = mag ? 1.f / inv : 0.f;
        dst->alpha[b] = alpha;
        dst->fixed[b] = format == TB_PK_Q6_FIXED &&
            t64_q6_scale_prepare_vr4300(alpha, &dst->adjusted[b]);
        ap_cmd.d[b] = ap_multiplier(inv);
    }
    return true;
}

#ifdef TB_PK_ENABLE_Q8
static bool ap_value_scales(struct tb_pk_input *dst, enum tb_pk_format format, const float *x)
{
    float limit = format == TB_PK_Q8_A12 ? 2047.f : 127.f;
    ap_cmd.groups = 24;
    ap_cmd.q4 = 0;
    ap_cmd.flags = AP_FLAGS;
    for (unsigned g = 0; g < 24; ++g, x += 32) {
        uint32_t mag = 0;
        for (unsigned j = 0; j < 32; ++j) {
            uint32_t m = *(const ap_word *)(x+j) & 0x7fffffffu;
            if (m >= 0x7f800000u || (m && m < 0x00800000u))
                return false;
            if (m > mag) mag = m;
        }
        float peak;
        memcpy(&peak, &mag, sizeof peak);
        if (mag && peak < FLT_MIN * limit) return false;
        float scale = peak / limit;
        dst->act.q8.scale[g] = scale;
        ap_cmd.value[g] = ap_multiplier(mag ? 1.f / scale : 0.f);
    }
    return true;
}

/* A12 bounds |x/scale| < 2047.001. With u=2^-24, rounded reciprocal
 * multiplication and rounded division differ by <= 2*u*2047.001
 * (<16 Q16 units). Rounding the +/-0.5 add costs <8 more. Q16
 * truncation costs <1. Thus 32 is conservative. Recompute the original
 * expression only for flagged eight-element cache lines. */
static unsigned ap_repair(struct tb_pk_input *dst, enum tb_pk_format format, const float *x)
{
    const int limit = format == TB_PK_Q8_A12 ? 2047 : 127;
    unsigned count = 0;
    for (unsigned line = 0; line < 96; ++line) {
        if (!ap_flags[line]) continue;
        ++count;
        float scale = dst->act.q8.scale[line/4];
        int16_t *out = dst->act.q8.code[line/32] + (line%32)*8;
        for (unsigned i = 0; i < 8; ++i) {
            float units = scale ? x[line*8+i] / scale : 0.f;
            int code = (int)(units + (units < 0.f ? -0.5f : 0.5f));
            out[i] = code < -limit ? -limit : code > limit ? limit : code;
        }
#ifndef TB_PK_HOST_TEST
        data_cache_hit_writeback(out, 16);
#endif
    }
    return count;
}
#endif

#ifdef TB_PK_HOST_TEST
/* Independent of the FP32 reference. Model both SP rounding boundaries,
 * including the asymmetric ulp across a power of two. */
static int ap_code(float x, struct ap_descriptor d, uint8_t *flag)
{
    uint32_t w;
    memcpy(&w, &x, sizeof w);
    int s = (int)((w >> 23) & 255) + d.shift;
    if (s < 0 || !(w & 0x7fffffff)) return 0;
    uint64_t p = (uint64_t)((w & 0x7fffff) | 0x800000) *
                 ((uint32_t)d.hi << 16 | d.lo);
    int q;
    if (flag) {
        uint32_t units = (uint32_t)(p >> (32-s));
        int delta = (int)(units & 65535) - 32768;
        if (delta > -32 && delta < 32) *flag = 1;
        q = (int)((units + 32768) >> 16);
    } else {
        uint64_t half = (p >> 47) ? (1u << 23) : (1u << 22);
        uint32_t hi = (uint32_t)((p + half) >> 32);
        bool sticky = (uint32_t)(p + half) > 2*half;
        uint32_t fixed = hi << s;
        q = (int)((fixed + 32767 + (sticky || ((fixed >> 16) & 1))) >> 16);
    }
    return ((w >> 16) ^ d.sign) & 0x8000 ? -q : q;
}

static void ap_model(struct tb_pk_input *dst, const float *x)
{
    if (ap_cmd.flags) {
        memset(ap_flags, 0, sizeof ap_flags);
        for (unsigned i = 0; i < 768; ++i)
            dst->act.q8.code[i/256][i%256] =
                ap_code(x[i], ap_cmd.value[i/32], &ap_flags[i/8]);
        return;
    }
    for (unsigned b = 0; b < ap_cmd.groups; ++b, x += 256) {
        int sum32 = 0;
        for (unsigned g = 0; g < 16; ++g) {
            int sum16 = 0;
            for (unsigned j = 0; j < 8; ++j) {
                unsigned i = 16*g + 2*j;
                int a = ap_code(x[i], ap_cmd.d[b], NULL);
                int y = ap_code(x[i+1], ap_cmd.d[b], NULL);
                sum16 += a + y;
                if (ap_cmd.q4) {
                    dst->act.q4[b][16*g+j] = y;
                    dst->act.q4[b][16*g+8+j] = 16*a-y;
                } else {
                    dst->act.q6[b].code[i] = a;
                    dst->act.q6[b].code[i+1] = y;
                }
            }
            sum32 += sum16;
            if (!ap_cmd.q4) dst->act.q6[b].correction[g] = -4*sum16;
            else if (g & 1) {
                dst->act.q4[b][256+g/2] = sum32;
                sum32 = 0;
            }
        }
    }
}
#else
extern const uint8_t tb_pk_ap_start[], tb_pk_ap_end[];

/* Only preserve low code whose image really fits. The projection
 * constants at fa0 survive, but e.g. SwiGLU's table at 0 does not. */
static bool ap_preserves(unsigned id)
{
#define AP_FITS(k) ((uintptr_t)tb_pk_##k##_end - (uintptr_t)tb_pk_##k##_start <= AP_PC)
    switch (id) {
    case CODE_Q4: return AP_FITS(q4);
    case CODE_Q6: return AP_FITS(q6);
#ifdef TB_PK_ENABLE_STRIP
    case CODE_STRIP: return AP_FITS(strip);
#endif
#ifdef TB_PK_ENABLE_Q8
    case CODE_Q8: return AP_FITS(q8);
#endif
    default: return false;
    }
#undef AP_FITS
}
#endif

#ifdef TB_PK_AP_AUDIT
unsigned tb_pk_ap_repairs;
#endif

#if defined(TB_PK_AP_CLOCK) && !defined(TB_PK_HOST_TEST)
struct tb_pk_ap_stamps tb_pk_ap_times;
#define AP_MARK(f) (tb_pk_ap_times.f = pk_count())
#else
#define AP_MARK(f) ((void)0)
#endif

enum tb_pk_ap_result tb_pk_prepare_rsp(struct tb_pk_sp *sp, struct tb_pk_input *dst,
    enum tb_pk_format format, const float *x, unsigned cols)
{
    AP_MARK(start);
    if (!dst) return TB_PK_AP_ERROR;
    dst->cols = 0;
    if (!x || (sp && sp->failed) || (const void *)x == (const void *)dst)
        return TB_PK_AP_ERROR;
    if (!sp || ((uintptr_t)x & 15))
        return tb_pk_prepare(dst, format, x, cols) ? TB_PK_AP_CPU : TB_PK_AP_ERROR;
#ifdef TB_PK_ENABLE_Q8
    if (is_q8(format)) {
        if (cols != 768 || !ap_value_scales(dst, format, x)) return TB_PK_AP_ERROR;
    } else
#endif
    {
        if (!tb_pk_band_bytes(format, cols, TB_PK_LANES) ||
            !ap_scales(dst, format, x, cols/256))
            return TB_PK_AP_ERROR;
    }
    AP_MARK(scales);
#ifdef TB_PK_HOST_TEST
    ap_model(dst, x);
#else
    const size_t size = (uintptr_t)tb_pk_ap_end - (uintptr_t)tb_pk_ap_start;
    if (!ap_preserves(sp->loaded)) sp->loaded = 0;
    /* Always pay this one short upload. No stale upper-page tag can
     * survive an unrelated SP owner or reset. */
    if (!size || size > 4096-AP_PC || (size & 7) || ((uintptr_t)tb_pk_ap_start & 7) ||
        !transfer(0x1000+AP_PC, tb_pk_ap_start, size, false))
        goto fault;
    AP_MARK(loaded);
    const size_t bytes = ap_cmd.flags ? sizeof dst->act.q8.code :
        (cols/256) * (format == TB_PK_Q4 ? TB_PK_Q4_ACT : TB_PK_Q6_ACT);
    const size_t params = ap_cmd.flags ? sizeof ap_cmd : AP_BASE_BYTES;
    data_cache_hit_writeback(x, cols*sizeof *x);
    data_cache_hit_writeback(&ap_cmd, params);
    /* Only complete, disjoint cache lines are replaced. */
    data_cache_hit_invalidate(&dst->act, bytes);
    if (ap_cmd.flags) data_cache_hit_invalidate(ap_flags, sizeof ap_flags);
    if (!transfer(0, x, cols*sizeof *x, false) ||
        !transfer(AP_COMMAND, &ap_cmd, params, false))
        goto fault;
    AP_MARK(staged);
    start_tile(AP_PC);
    AP_MARK(launched);
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    if (!wait_sp(done | DMA_MASK, done)) goto fault;
    AP_MARK(halted);
    if (!transfer(0, &dst->act, bytes, true)) goto fault;
    data_cache_hit_invalidate(&dst->act, bytes);
    if (ap_cmd.flags) {
        if (!transfer(AP_FLAGS, ap_flags, sizeof ap_flags, true)) goto fault;
        data_cache_hit_invalidate(ap_flags, sizeof ap_flags);
    }
    AP_MARK(returned);
#endif
#ifdef TB_PK_ENABLE_Q8
    unsigned repairs = ap_cmd.flags ? ap_repair(dst, format, x) : 0;
#ifdef TB_PK_AP_AUDIT
    tb_pk_ap_repairs = repairs;
#else
    (void)repairs;
#endif
#endif
    dst->format = format;
    dst->cols = cols;
    AP_MARK(end);
    return TB_PK_AP_RSP;
#ifndef TB_PK_HOST_TEST
fault:
    sp->failed = true;
    return TB_PK_AP_ERROR;
#endif
}
#undef AP_MARK
