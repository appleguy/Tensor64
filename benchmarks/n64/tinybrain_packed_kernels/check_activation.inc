/* Inserted by the offline runner into the packed fixture. */
#include "activation.h"
#ifdef TB_PK_N64_CHECK
#define AP_LOG debugf
static unsigned ap_stamp(void)
{
    uint32_t v;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                      : "=r"(v) :: "memory");
    return v;
}
#else
#define AP_LOG printf
static unsigned ap_stamp(void) { return 0; }
#endif

static _Alignas(16) struct {
    uint32_t pre[4];
    float x[772];
    uint32_t gap[4];
    struct tb_pk_input trial;
    uint32_t end[4];
} ap_test;
static struct tb_pk_input ap_ref;
static unsigned ap_chains, ap_same, ap_cases, ap_codes, ap_bytes, ap_fallbacks;
static unsigned ap_values, ap_repaired, ap_clean;
static uint32_t ap_seed = 0xa1037642u;

static uint32_t ap_rand(void)
{
    return ap_seed = ap_seed * 1664525u + 1013904223u;
}

static void ap_fill(unsigned kind)
{
    for (unsigned b = 0; b < 3; ++b) {
        float *x = ap_test.x + 256*b;
        float peak = from_bits(0x3f800000u | (ap_rand() & 0x007fffff));
        if (kind == 1) peak = 0;
        if (kind == 2) peak = 127.f;  /* all half-way cases */
        if (kind == 3) peak = 1.f;
        if (kind == 4) peak = b == 0 ? 0x1p-119f : b == 1 ? 0x1p+110f : 0;
        if (kind == 5) peak = b == 0 ? 0x1p-100f : b == 1 ? 127.f : 0x1p-91f;
        if (kind > 8) peak = from_bits((uint32_t)(12 + ap_rand()%233) << 23 |
                                      (ap_rand() & 0x007fffff));
        for (unsigned j = 0; j < 256; ++j) {
            float v;
            if (kind == 1 || peak == 0) v = (j & 1) ? -0.f : 0.f;
            else if (kind == 2) v = (float)(j%127) + .5f;
            else if (kind == 3 || kind == 7 || kind == 8 || kind > 8) {
                /* Straddle the rounding boundary before FP32 multiplication.
                 * Rounding just once to integer is observably wrong here. */
                float half = (float)((j+43*b)%127) + .5f;
                uint32_t u = bits(half / (127.f / peak));
                if (kind != 3) u += (int)(ap_rand()%5) - 2;
                v = from_bits(u);
            } else if (kind == 4) v = peak*(float)(j+1)*0x1p-8f;
            else if (kind == 5) v = peak;
            else if (kind == 6) v = j ? peak * 0x1p-20f : peak;
            else v = peak * (float)(ap_rand() >> 8) * 0x1p-24f;
            x[j] = (j+b)&1 ? -v : v;
        }
        x[0] = (b + kind)&1 ? -peak : peak;
        x[255] = -x[0];
    }
}

#ifdef TB_PK_ENABLE_Q8
static void ap_fill_value(unsigned kind, unsigned limit)
{
    for (unsigned g = 0; g < 24; ++g) {
        float *x = ap_test.x + g*32;
        float peak = from_bits(0x3f800000u | (ap_rand() & 0x7fffff));
        if (kind == 1) peak = 0.f;
        if (kind == 2) peak = (float)limit;
        if (kind == 3) peak = (float)limit * 0x1p-126f;
        if (kind == 4) peak = 0x1.fffffep127f;
        if (kind >= 7)
            peak = from_bits((uint32_t)(25 + ap_rand()%205) << 23 |
                             (ap_rand() & 0x007fffff));
        float scale = peak / (float)limit;
        x[0] = g & 1 ? -peak : peak;
        x[1] = -0.f;
        for (unsigned j = 2; j < 32; ++j) {
            float v;
            if (kind == 1) v = 0.f;
            else if (kind == 3) v = (j & 1) ? 0x1p-126f : peak;
            else if (kind == 4) v = peak * .5f;
            else if (kind == 5) v = peak;
            else if (kind == 2 || kind == 6 || (kind & 1)) {
                float target = (float)(ap_rand() % limit) + .5f;
                uint32_t u = bits((kind == 6 ? .5f : target) * scale);
                if (kind != 2) u += (int)(ap_rand()%9) - 4;
                v = from_bits(u);
            } else v = peak * ((float)(ap_rand() >> 8) * 0x1p-24f);
            x[j] = j & 1 ? -v : v;
        }
    }
}
#endif

/* Matches all live fields, the cold tail, and the three guards. */
static unsigned ap_compare(enum tb_pk_format fmt, unsigned cols, unsigned kind)
{
    struct tb_pk_input *dst = &ap_test.trial;
    memset(&ap_ref, 0xa5, sizeof ap_ref);
    memset(dst, 0xa5, sizeof *dst);
    unsigned before = sp.loaded;
    unsigned a = ap_stamp();
    bool ok = tb_pk_prepare(&ap_ref, fmt, ap_test.x, cols);
    unsigned b = ap_stamp();
    enum tb_pk_ap_result result = tb_pk_prepare_rsp(&sp, dst, fmt, ap_test.x, cols);
    unsigned c = ap_stamp();
    if (!ok || result != TB_PK_AP_RSP || sp.loaded != before) return 1;
    bool value = fmt == TB_PK_Q8_A12 || fmt == TB_PK_Q8_A8;
    if (value) {
        ++ap_values;
        ap_repaired += tb_pk_ap_repairs;
        ap_clean += !tb_pk_ap_repairs;
        if ((kind == 2 && tb_pk_ap_repairs != 96) ||
            ((kind == 1 || kind == 5) && tb_pk_ap_repairs)) return 1;
    }
    if (!kind || (value && kind == 2)) {
        AP_LOG("AP,wall,fmt=%u,cols=%u,cpu=%u,rsp=%u,repair=%u\n",
               (unsigned)fmt,cols,b-a,c-b,tb_pk_ap_repairs);
#ifdef TB_PK_N64_CHECK
        struct tb_pk_ap_stamps t = tb_pk_ap_times;
        AP_LOG("AP,stage,fmt=%u,cols=%u,scales=%u,load=%u,stage=%u,launch=%u,run=%u,return=%u,end=%u\n",
               (unsigned)fmt, cols, (unsigned)(t.scales-t.start), (unsigned)(t.loaded-t.scales),
               (unsigned)(t.staged-t.loaded), (unsigned)(t.launched-t.staged),
               (unsigned)(t.halted-t.launched), (unsigned)(t.returned-t.halted),
               (unsigned)(t.end-t.returned));
#endif
    }
    ++ap_cases;
    ap_codes += cols;
    ap_bytes += (cols/256) * (value ? TB_PK_Q8_ACT :
                            fmt == TB_PK_Q4 ? TB_PK_Q4_ACT : TB_PK_Q6_ACT);
    const unsigned char *want = (const unsigned char *)&ap_ref;
    const unsigned char *got = (const unsigned char *)dst;
    for (unsigned j = 0; j < sizeof ap_ref; ++j) {
        if (want[j] != got[j]) {
            static unsigned reports;
            if (reports++ < 5)
                AP_LOG("AP,mismatch,id=%u,fmt=%u,cols=%u,off=%u,want=%02x,got=%02x\n",
                       kind,(unsigned)fmt,cols,j,(unsigned)want[j],(unsigned)got[j]);
            return 1;
        }
    }
    for (unsigned j = 0; j < 4; ++j)
        if (ap_test.pre[j] != poison_word || ap_test.gap[j] != poison_word ||
            ap_test.end[j] != poison_word) return 1;
    return 0;
}

static unsigned ap_cpu_case(struct tb_pk_sp *owner, enum tb_pk_format fmt, const float *x)
{
    struct tb_pk_input *dst = &ap_test.trial;
    memset(&ap_ref, 0x5a, sizeof ap_ref);
    memset(dst, 0x5a, sizeof *dst);
    unsigned id = sp.loaded;
    ++ap_fallbacks;
    return !tb_pk_prepare(&ap_ref, fmt, x, 768) ||
           tb_pk_prepare_rsp(owner, dst, fmt, x, 768) != TB_PK_AP_CPU ||
           sp.loaded != id || memcmp(&ap_ref,dst,sizeof *dst);
}

static unsigned check_activation(void)
{
    unsigned bad = 0;
    for (unsigned j = 0; j < 4; ++j)
        ap_test.pre[j] = ap_test.gap[j] = ap_test.end[j] = poison_word;
#ifdef TB_PK_N64_CHECK
    const unsigned cases = 18;
#else
    const unsigned cases = 512;
#endif
    for (unsigned k = 0; k < cases; ++k) {
        ap_fill(k);
        for (unsigned cols = 512; cols <= 768; cols += 256) {
            bad += ap_compare(TB_PK_Q4, cols, k);
            bad += ap_compare(TB_PK_Q6_HALF, cols, k);
            bad += ap_compare(TB_PK_Q6_FIXED, cols, k);
        }
#ifdef TB_PK_ENABLE_Q8
        ap_fill_value(k, 2047);
        bad += ap_compare(TB_PK_Q8_A12, 768, k);
        ap_fill_value(k, 127);
        bad += ap_compare(TB_PK_Q8_A8, 768, k);
#endif
    }
    ap_fill(0);
    float *x = ap_test.x;
    x[768] = 0;
    bad += ap_cpu_case(NULL,TB_PK_Q4,x);
    bad += ap_cpu_case(&sp,TB_PK_Q6_FIXED,x+1);
#ifdef TB_PK_ENABLE_Q8
    bad += ap_cpu_case(&sp,TB_PK_Q8_A12,x+1);
    bad += ap_cpu_case(NULL,TB_PK_Q8_A8,x);
#endif
    struct tb_pk_input *dst = &ap_test.trial;
    struct tb_pk_sp broken = {.failed=true};
    bad += tb_pk_prepare_rsp(&broken,dst,TB_PK_Q4,x,768) != TB_PK_AP_ERROR || dst->cols;
    bad += tb_pk_prepare_rsp(&sp,dst,TB_PK_Q4,x,256) != TB_PK_AP_ERROR || dst->cols;
    bad += tb_pk_prepare_rsp(&sp,dst,TB_PK_Q4,NULL,512) != TB_PK_AP_ERROR || dst->cols;
    bad += tb_pk_prepare_rsp(&sp,dst,(enum tb_pk_format)99,x,768) != TB_PK_AP_ERROR || dst->cols;
    memset(x + 512, 0, 256 * sizeof *x);
    const uint32_t invalid[] = {1,0x007fffff,0x03ffffff,0xff800000,0x7fc00000};
    for (unsigned j = 0; j < sizeof invalid/sizeof *invalid; ++j) {
        x[767] = from_bits(invalid[j]);
        bad += tb_pk_prepare_rsp(&sp,dst,TB_PK_Q6_HALF,x,768) != TB_PK_AP_ERROR ||
               dst->cols || sp.failed;
    }
    AP_LOG("AP,value,cases=%u,clean=%u,repaired_lines=%u\n",ap_values,ap_clean,ap_repaired);
    AP_LOG("AP,END,cases=%u,codes=%u,bytes=%u,cpu=%u,bad=%u\n",
           ap_cases,ap_codes,ap_bytes,ap_fallbacks,bad);
    return bad;
}

/* Use the result immediately in the unmodified downstream projections
 * and strip. Their raw tile and output oracles are outside this code. */
static bool ap_project_input(struct tb_pk_input *dst, enum tb_pk_format fmt,
                             const float *x, unsigned cols)
{
    ++ap_chains;
    unsigned old = sp.loaded;
    if (tb_pk_prepare_rsp(&sp,dst,fmt,x,cols) != TB_PK_AP_RSP || sp.loaded != old)
        return false;
    if (old) ++ap_same;
    return true;
}
