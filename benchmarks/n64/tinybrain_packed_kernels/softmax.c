/* One exclusive bare-SP owner. Keep the original tb_pk_attend available
 * as the CPU-softmax control. No changes to KV quantization or dot code. */
#ifdef TB_PK_SM_WITH_ACTIVATION
#define TB_PK_AP_WITH_ROUTER
#define TB_PK_RT_WITH_SWIGLU
#define TB_PK_SW_WITH_ATTENTION
#include "activation.c"
#else
#include "attention.c"
#endif
#include "softmax.h"

enum { SM_OK = 0x5101, SM_WIDE, SM_INVALID, SM_PC = 0x800 };
static _Alignas(16) float sm_scores[3 * 128];
/* Nearest integer to 2^(24-i/256). Last DMA line padded. */
static const _Alignas(16) uint32_t sm_lut[260] = {
    16777216, 16731851, 16686609, 16641490, 16596492, 16551616, 16506861, 16462228,
    16417715, 16373322, 16329050, 16284897, 16240863, 16196949, 16153153, 16109476,
    16065917, 16022476, 15979152, 15935945, 15892855, 15849882, 15807025, 15764283,
    15721658, 15679147, 15636752, 15594471, 15552304, 15510252, 15468313, 15426487,
    15384775, 15343175, 15301688, 15260313, 15219050, 15177899, 15136859, 15095929,
    15055111, 15014403, 14973805, 14933316, 14892937, 14852668, 14812507, 14772455,
    14732511, 14692675, 14652947, 14613326, 14573813, 14534406, 14495106, 14455912,
    14416824, 14377841, 14338964, 14300193, 14261526, 14222963, 14184505, 14146151,
    14107901, 14069754, 14031710, 13993769, 13955931, 13918195, 13880561, 13843028,
    13805598, 13768268, 13731039, 13693911, 13656884, 13619956, 13583129, 13546401,
    13509772, 13473242, 13436812, 13400479, 13364245, 13328109, 13292070, 13256129,
    13220286, 13184539, 13148888, 13113335, 13077877, 13042515, 13007249, 12972078,
    12937002, 12902021, 12867135, 12832343, 12797645, 12763041, 12728530, 12694113,
    12659789, 12625557, 12591419, 12557372, 12523418, 12489555, 12455784, 12422104,
    12388516, 12355018, 12321610, 12288294, 12255067, 12221930, 12188882, 12155924,
    12123055, 12090275, 12057584, 12024981, 11992466, 11960039, 11927700, 11895448,
    11863283, 11831206, 11799215, 11767310, 11735492, 11703760, 11672114, 11640553,
    11609078, 11577687, 11546382, 11515161, 11484025, 11452973, 11422004, 11391120,
    11360319, 11329601, 11298967, 11268415, 11237946, 11207559, 11177254, 11147032,
    11116891, 11086831, 11056853, 11026956, 10997140, 10967404, 10937749, 10908174,
    10878679, 10849263, 10819928, 10790671, 10761494, 10732395, 10703375, 10674434,
    10645571, 10616786, 10588079, 10559449, 10530897, 10502422, 10474024, 10445703,
    10417458, 10389290, 10361198, 10333182, 10305242, 10277377, 10249587, 10221873,
    10194234, 10166669, 10139179, 10111763, 10084422, 10057154, 10029960, 10002839,
    9975792, 9948818, 9921917, 9895089, 9868333, 9841650, 9815039, 9788499,
    9762032, 9735636, 9709311, 9683058, 9656875, 9630764, 9604722, 9578752,
    9552851, 9527021, 9501261, 9475570, 9449948, 9424396, 9398913, 9373499,
    9348154, 9322877, 9297668, 9272528, 9247455, 9222451, 9197514, 9172644,
    9147842, 9123107, 9098438, 9073837, 9049301, 9024833, 9000430, 8976093,
    8951823, 8927617, 8903477, 8879403, 8855394, 8831449, 8807569, 8783754,
    8760003, 8736317, 8712694, 8689136, 8665641, 8642209, 8618841, 8595536,
    8572295, 8549116, 8525999, 8502945, 8479954, 8457025, 8434157, 8411352,
    8388608,
};
_Static_assert(sizeof sm_scores == 0x600 && sizeof sm_lut == 0x410, "DMEM");
_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24, "FP32");

#if defined(TB_PK_SM_CLOCK) && !defined(TB_PK_HOST_TEST)
#define SM_NOW() pk_count()
#else
#define SM_NOW() 0u
#endif

#if defined(TB_PK_HOST_TEST) || defined(TB_PK_SM_AUDIT)
/* Scalar specification, never on the N64 inference path. The reciprocal
 * uses direct 64-bit division rather than the SP restoring loop. */
unsigned tb_pk_sm_model(float *row, unsigned live)
{
    int32_t fixed[128], maximum = INT32_MIN;
    unsigned result = SM_OK;
    if (!row || !live || live > 128)
        return SM_INVALID;
    for (unsigned i = 0; i < live; ++i) {
        uint32_t u;
        memcpy(&u, row+i, 4);
        unsigned exp = (u >> 23) & 255;
        if (exp == 255)
            return SM_INVALID;
        if (exp >= 136) {
            result = SM_WIDE;
            continue;
        }
        uint32_t m = (u & 0x7fffffu) | 0x800000u;
        /* Positive Q21 magnitude with one rounding bit. */
        int32_t mag = exp < 105 ? 0 : (int32_t)((((m << 7) >> (135-exp)) + 1) >> 1);
        fixed[i] = u >> 31 ? -mag : mag;
        if (fixed[i] > maximum)
            maximum = fixed[i];
    }
    if (result != SM_OK)
        return result;
    uint32_t sum = 0;
    for (unsigned i = 0; i < live; ++i) {
        uint32_t gap = maximum - fixed[i];
        if (gap >= (37u << 21)) {
            fixed[i] = 0;
            continue;
        }
        uint32_t x = gap << 4, t = x + (x >> 2);
        t += t >> 4;
        uint32_t y = (x + (x >> 1) - (x >> 4) + (t >> 8) +
                      (x >> 17) - (x >> 21) - (x >> 23) + 8) >> 4;
        unsigned n = y >> 21, j = (y >> 13) & 255;
        uint32_t sig = sm_lut[j] - ((sm_lut[j] - sm_lut[j+1]) * (y & 8191) >> 13);
        fixed[i] = (int32_t)((n << 25) | sig);
        if (n < 26)
            sum += (((sig << 1) >> n) + 1) >> 1;
    }
    unsigned e = 7u - (unsigned)__builtin_clz(sum);
    uint32_t reciprocal = ((UINT64_C(1) << (47+e)) + sum/2) / sum;
    for (unsigned i = 0; i < live; ++i) {
        unsigned n = (uint32_t)fixed[i] >> 25;
        uint32_t sig = fixed[i] & 0x1ffffffu;
        uint32_t v = ((uint64_t)sig * reciprocal) >> 16;
        unsigned shift = v < (1u << 30);
        uint32_t bits = v ? ((125u-e-n-shift) << 23) + (((v << shift)+64) >> 7) : 0;
        memcpy(row+i, &bits, 4);
    }
    return SM_OK;
}
#endif

#ifndef TB_PK_HOST_TEST
extern const uint8_t tb_pk_sm_start[], tb_pk_sm_end[];

static bool sm_image(unsigned pc, const uint8_t *first, const uint8_t *last)
{
    size_t n = (uintptr_t)last - (uintptr_t)first;
    return n && n <= 2048 && !(n & 7) && !((uintptr_t)first & 7) &&
           transfer(0x1000 + pc, first, n, false);
}
#elif defined(TB_PK_SM_AUDIT)
unsigned tb_pk_sm_inject;
#endif

static bool sm_begin(struct tb_pk_sp *sp, struct tb_pk_sm_stats *stats)
{
    uint32_t t = SM_NOW();
    *stats = (struct tb_pk_sm_stats){0};
#ifndef TB_PK_HOST_TEST
    /* Other extensions may replace high IMEM without changing loaded.
     * Always reload it once per attend. Keep low QK/AV across all groups. */
    if ((sp->loaded != CODE_ATTENTION && !sm_image(0, tb_pk_att_start, tb_pk_att_end)) ||
        !sm_image(SM_PC, tb_pk_sm_start, tb_pk_sm_end)) {
        sp->failed = true;
        return false;
    }
    sp->loaded = CODE_ATTENTION;
#else
    (void)sp;
#endif
    stats->load_count = SM_NOW() - t;
    return true;
}

static bool sm_three(struct tb_pk_sp *sp, float *rows, unsigned live,
                     void (*cpu)(float *, int), struct tb_pk_sm_stats *stats)
{
    uint32_t t = SM_NOW();
    unsigned stride = (live+7) & ~7u, bytes = 12*stride;
    unsigned result;
#ifdef TB_PK_HOST_TEST
    float scratch[3*128];
    memcpy(scratch, rows, bytes);
    result = SM_OK;
    for (unsigned h = 0; h < 3; ++h) {
        unsigned status = tb_pk_sm_model(scratch+h*stride, live);
        if (status > result)
            result = status;
    }
#ifdef TB_PK_SM_AUDIT
    if (tb_pk_sm_inject == stats->groups+1)
        result = 0; /* missing completion */
#endif
    if (result == SM_OK)
        memcpy(rows, scratch, bytes);
#else
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    data_cache_hit_writeback_invalidate(rows, bytes);
    if (!transfer(0, rows, bytes, false) || !transfer(0x600, sm_lut, sizeof sm_lut, false))
        goto fault;
    SP_DMEM[CONFIG/4] = live;
    start_tile(SM_PC);
    if (!wait_sp(done | DMA_MASK, done))
        goto fault;
    result = SP_DMEM[CONFIG/4];
    if (result == SM_OK) {
        if (!transfer(0, rows, bytes, true))
            goto fault;
        data_cache_hit_invalidate(rows, bytes);
    }
#endif
    if (result == SM_INVALID)
        return false;
    if (result == SM_WIDE) {
        /* No receive DMA was issued. All three original rows are intact. */
        ++stats->cpu_groups;
        for (unsigned h = 0; h < 3; ++h)
            cpu(rows+h*stride, live);
    } else if (result != SM_OK) {
        goto fault;
    }
    ++stats->groups;
    stats->group_count += SM_NOW() - t;
    return true;
fault:
    sp->failed = true;
    return false;
}

#ifdef TB_PK_SM_AUDIT
bool tb_pk_sm_test(struct tb_pk_sp *sp, float *rows, unsigned live,
                   void (*cpu)(float *, int), struct tb_pk_sm_stats *stats)
{
    return sp && !sp->failed && rows && !((uintptr_t)rows & 15) && live && live <= 128 &&
           cpu && stats && sm_begin(sp, stats) && sm_three(sp, rows, live, cpu, stats);
}
#endif

bool tb_pk_attend_sm(struct tb_pk_sp *sp, const struct tb_pk_kv *kv, unsigned live,
                     const float *q, float *out, void (*cpu)(float *, int),
                     struct tb_pk_sm_stats *stats)
{
    struct tb_pk_sm_stats local;
    if (!stats)
        stats = &local;
    if (!sp || sp->failed || !kv || !live || live > 128 || live > kv->live ||
        !q || !out || !cpu || !sm_begin(sp, stats))
        return false;
    unsigned stride = (live+7) & ~7u;
    for (unsigned k = 0; k < 4; ++k, q += 192, out += 192) {
        float qs[3], ws[3];
        for (unsigned h = 0; h < 3; ++h) {
            const float *v = q + h*64;
            if (!att_scale(v, 32767.f, qs+h))
                return false;
            float inv = qs[h] ? 1.f/qs[h] : 0.f;
            for (unsigned i = 0; i < 64; ++i)
                att_operand[h*64+i] = att_code(v[i], inv, 32767);
        }
        if (!att_launch(kv, k, live, false))
            goto fault;
        for (unsigned h = 0; h < 3; ++h) {
            float *row = sm_scores + stride*h;
            float scale = qs[h]*0.125f;
            for (unsigned j = 0; j < live; ++j)
                row[j] = ((float)att_dot(h,j)*scale)*kv->ks[k][j];
            for (unsigned j = live; j < stride; ++j)
                row[j] = 0.f;
        }
        if (!sm_three(sp, sm_scores, live, cpu, stats))
            return false;
        for (unsigned h = 0; h < 3; ++h) {
            float *row = sm_scores + stride*h;
            float peak = 0.f;
            for (unsigned j = 0; j < live; ++j) {
                row[j] = row[j] < 0x1p-52f ? 0.f : row[j]*kv->vs[k][j];
                if (row[j] > peak)
                    peak = row[j];
            }
            ws[h] = peak/32767.f;
            if (ws[h] < 1e-12f)
                ws[h] = 1e-12f;
            float inv = 1.f/ws[h];
            for (unsigned j = 0; j < stride; ++j)
                att_operand[stride*h+j] = j < live ? att_code(row[j], inv, 32767) : 0;
        }
        if (!att_launch(kv, k, live, true))
            goto fault;
        for (unsigned h = 0; h < 3; ++h)
            for (unsigned j = 0; j < 64; ++j)
                out[h*64+j] = (float)att_dot(h,j)*ws[h];
    }
    return true;
fault:
    sp->failed = true;
    return false;
}
