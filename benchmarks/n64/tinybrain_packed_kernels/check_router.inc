#include "router.h"

#ifdef TB_PK_N64_CHECK
#define RT_LOG debugf
static inline uint32_t rt_stamp(void)
{
    uint32_t v;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                      : "=r"(v) :: "memory");
    return v;
}
#else
#define RT_LOG printf
static uint32_t rt_stamp(void) { return 0; }
#endif

/* READER HELPERS */
enum { EXPERTS = 24, D = 768, SELECTED = 4 };
struct rt_fixture {
    float x[D];
    struct { int ids[SELECTED]; float prob[SELECTED]; } ffn;
};
static struct rt_fixture rt_state;
static _Alignas(16) uint8_t rt_le_rows[EXPERTS*D*4];
static struct {
    uint32_t pre[4];
    struct tb_pk_router matrix;
    uint32_t mid[4];
    float logits[24];
    uint32_t post[4];
} rt_test;

static __attribute__((noinline)) void rt_reference(struct rt_fixture *s,
                                                  const uint8_t *buffer, float *weights)
{
    /* READER SCORES */
}

static void rt_select(struct rt_fixture *s, float *weights)
{
    /* READER RANK */
}

/* Independent nearest-even reference. Find the precision by trying
 * successive powers of two, with no bit-bias conversion or packed input. */
static int rt_ref_shift(float peak)
{
    if (!peak) return 0;
    int s = 1;
    float bound = 65535.f;
    while (peak < bound * .5f) { --s; bound *= .5f; }
    return s;
}

static int rt_ref_code(float x, int s)
{
    float v = fabsf(x) * from_bits((uint32_t)(127-s) << 23);
    int i = (int)v;
    float diff = v - (float)i;
    i += diff > .5f || (diff == .5f && (i&1));
    return x < 0 ? -i : i;
}

static uint32_t rt_rand = 0x605aef12;
static float rt_noise(void)
{
    rt_rand = rt_rand * 1664525u + 1013904223u;
    return ((int)(rt_rand >> 8) - 8388608) * 0x1p-23f;
}

enum { RT_N = 12, RT_ZERO = RT_N, RT_MAX, RT_TINY, RT_CANCEL, RT_TIE,
       RT_FLIP, RT_ROUND, RT_ODD, RT_EDGE, RT_CASES };
static float rt_data(unsigned kind, int row, unsigned i)
{
    bool x = row < 0;
    float sign = x || !(row & 1) ? 1.f : -1.f;
    if (kind < RT_N)
        return rt_noise() * (x ? 1.73f : (row % 3 + 1) * .017f);
    switch (kind) {
    case RT_ZERO: return i & 1 ? -0.f : 0.f;
    case RT_MAX: return 65504.f * sign;
    case RT_TINY: return sign * 0x1p-36f;
    case RT_CANCEL: return (x || i % 2 ? 1 : -1) * sign * 1.99993896484375f;
    case RT_TIE: return x ? (float)((int)(i%5)-2) : .25f;
    case RT_FLIP:
        if (x) return i == 0 ? 1.f : 0.f;
        if (i == 1) return 1.f;
        if (i) return 0.f;
        return row < 3 ? 1.f - row * .125f :
               row == 3 ? .5f : row == 4 ? .5f + 0x1p-20f : -.5f;
    case RT_ROUND: {
        /* 2^24 + 1, 2^24 + 3, 2^25 - 1, +/-1, and zero. */
        int k = x ? 0 : row/2 % 6;
        if (i == 0) return x ? 1.f : 0.f;
        if (i == 1) return x ? 0.f : 1.f;
        if (i == 2) return x ? .25f : sign * (k < 2 ? .25f : k == 2 ? .5f : 0.f);
        if (i == 3) return x ? 0x1p-14f : 0x1p-14f * sign *
            (k == 1 ? 3 : k == 2 ? -1 : k == 4 ? 0 : 1);
        return 0.f;
    }
    case RT_ODD:
        if (i == 0) return sign;
        return (i & 1 ? -1.f : 1.f) * (float)((i % 27)*2 + 1) * 0x1p-15f;
    default:
        return sign * from_bits(0x3fffff00u + (x ? 0 : row - 12));
    }
}

static unsigned rt_compare(unsigned kind, float *worst, float *worst_p,
                           unsigned *diff, unsigned *sets)
{
    unsigned bad = 0;
    float peak = 0;
    float *x = rt_state.x;
    for (unsigned i = 0; i < D; ++i) {
        x[i] = rt_data(kind, -1, i);
        if (fabsf(x[i]) > peak) peak = fabsf(x[i]);
    }
    int xs = rt_ref_shift(peak);
    /* Reuse one packed matrix for the first four distinct vectors. */
    bool pack = !kind || kind >= 4;
    if (pack)
        for (unsigned r = 0; r < 24; ++r)
            for (unsigned i = 0; i < D; ++i) {
                uint32_t u = bits(rt_data(kind, (int)r, i));
                for (unsigned b = 0; b < 4; ++b)
                    rt_le_rows[4*(r*D+i)+b] = (uint8_t)(u >> (8*b));
            }
    float cpu[24], fb[24];
    uint32_t a = rt_stamp();
    rt_reference(&rt_state, rt_le_rows, cpu);
    uint32_t b = rt_stamp();
    tb_pk_router_cpu(rt_le_rows, x, fb);
    bad += memcmp(cpu, fb, sizeof cpu) != 0;
    struct tb_pk_router *m = &rt_test.matrix;
    uint32_t c = rt_stamp();
    if (pack && !tb_pk_router_pack(m, rt_le_rows)) return bad + 1;
    uint32_t d = rt_stamp();
    if (tb_pk_router_scores(&sp, m, x, rt_test.logits) != TB_PK_RT_OK) return bad + 1;
    uint32_t e = rt_stamp();
    if (kind < 2) {
        RT_LOG("RT,wall,id=%u,cpu=%u,pack=%u,score=%u\n",
               kind,(unsigned)(b-a),(unsigned)(d-c),(unsigned)(e-d));
#ifdef TB_PK_N64_CHECK
        struct tb_pk_rt_stamps t = tb_pk_rt_times;
        RT_LOG("RT,stage,id=%u,prep=%u,load=%u,stage=%u,start=%u,run=%u,read=%u,publish=%u\n",
               kind,(unsigned)(t.prepared-t.start),(unsigned)(t.loaded-t.prepared),
               (unsigned)(t.staged-t.loaded),(unsigned)(t.launched-t.staged),
               (unsigned)(t.halted-t.launched),(unsigned)(t.returned-t.halted),
               (unsigned)(t.end-t.returned));
#endif
    }
    float maxerr = 0;
    for (unsigned r = 0; r < 24; ++r) {
        const uint8_t *p = rt_le_rows + r*D*4;
        float wm = 0;
        for (unsigned i = 0; i < D; ++i) {
            float v = fabsf(from_bits(u32(p + i*4)));
            if (v > wm) wm = v;
        }
        int ws = rt_ref_shift(wm);
        bad += m->step[r] != ws;
        int64_t dot = 0;
        for (unsigned i = 0; i < D; ++i) {
            int w = rt_ref_code(from_bits(u32(p + i*4)), ws);
            bad += w != m->w[r/8][i][r%8];
            dot += w * rt_ref_code(x[i], xs);
        }
        float exact = (float)dot * from_bits((uint32_t)(127 + ws + xs) << 23);
        if (dot != tb_pk_router_dot(r) || bits(exact) != bits(rt_test.logits[r])) {
            if (!bad)
                RT_LOG("RT,mismatch,id=%u,r=%u,dot=%u,expected=%08x,actual=%08x\n",
                       kind,r,(unsigned)(dot == tb_pk_router_dot(r)),(unsigned)bits(exact),
                       (unsigned)bits(rt_test.logits[r]));
            ++bad;
        }
        float err = fabsf(cpu[r]-rt_test.logits[r]);
        if (err > maxerr) maxerr = err;
    }
    rt_select(&rt_state, cpu);
    unsigned refmask = 0, mask = 0, changed = 0;
    int ids[4];
    float probs[4];
    memcpy(ids, rt_state.ffn.ids, sizeof ids);
    memcpy(probs, rt_state.ffn.prob, sizeof probs);
    rt_select(&rt_state, rt_test.logits);
    for (unsigned j = 0; j < 4; ++j) {
        changed += ids[j] != rt_state.ffn.ids[j];
        refmask |= 1u << ids[j];
        mask |= 1u << rt_state.ffn.ids[j];
        if (kind < RT_N) {
            float pe = fabsf(probs[j]-rt_state.ffn.prob[j]);
            if (pe > *worst_p) *worst_p = pe;
        }
        bad += rt_test.pre[j]!=poison_word || rt_test.mid[j]!=poison_word ||
               rt_test.post[j]!=poison_word;
        if (kind == RT_ZERO || kind == RT_TIE)
            bad += rt_state.ffn.ids[j] != (int)j;
    }
    if (kind < RT_N) {
        if (maxerr > *worst) *worst = maxerr;
        *diff += changed;
        *sets += refmask != mask;
    } else {
        if (kind == RT_FLIP) bad += ids[3] != 4 || rt_state.ffn.ids[3] != 3;
        RT_LOG("RT,edge,id=%u,max_abs=%08x,cpu_set=%06x,rsp_set=%06x,bad=%u\n",
               kind,(unsigned)bits(maxerr),refmask,mask,bad);
    }
    return bad;
}

static unsigned check_router(void)
{
    unsigned bad = 0, diff = 0, sets = 0;
    float worst = 0, worst_p = 0;
    for (unsigned j = 0; j < 4; ++j)
        rt_test.pre[j] = rt_test.mid[j] = rt_test.post[j] = poison_word;
    for (unsigned kind = 0; kind < RT_CASES; ++kind)
        bad += rt_compare(kind,&worst,&worst_p,&diff,&sets);
    float *x = rt_state.x;
    float *out = rt_test.logits;
    struct tb_pk_router *m = &rt_test.matrix;
    for (unsigned i = 0; i < 24; ++i) out[i] = from_bits(poison_word);
    const uint32_t invalid[] = {1,0x2d7fffff,0x477fe001,0xff800000,0x7fc00000};
    for (unsigned i = 0; i < sizeof invalid / sizeof *invalid; ++i) {
        x[767] = from_bits(invalid[i]);
        bad += tb_pk_router_scores(&sp,m,x,out) != TB_PK_RT_CPU;
    }
    x[767] = 0;
    bad += tb_pk_router_scores(&sp,NULL,x,out) != TB_PK_RT_CPU;
    rt_le_rows[sizeof rt_le_rows - 1] = 0x7f;
    bad += tb_pk_router_pack(m, rt_le_rows);
    bad += tb_pk_router_scores(&sp,m,x,out) != TB_PK_RT_CPU;
    struct tb_pk_sp broken = {.failed = true};
    bad += tb_pk_router_scores(&broken,m,x,out) != TB_PK_RT_ERROR;
    bad += tb_pk_router_scores(&sp,m,x,x) != TB_PK_RT_ERROR;
    for (unsigned i = 0; i < 24; ++i) bad += bits(out[i]) != poison_word;
    RT_LOG("RT,END,cases=%u,words=%u,regular=%u,max_abs=%08x,max_prob=%08x,id_diff=%u,set_diff=%u,bad=%u\n",
           (unsigned)RT_CASES, RT_CASES*24u, RT_N,(unsigned)bits(worst),
           (unsigned)bits(worst_p),diff,sets,bad);
    return bad;
}
