/* Synthetic checks of the entire softmax boundary. No model data. */
#include "softmax.h"
#ifdef TB_PK_N64_CHECK
#define SM_LOG debugf
#else
#define SM_LOG printf
#endif
static _Alignas(16) struct {
    uint32_t pre[4];
    float scores[384];
    uint32_t post[4];
} sm_fixture;
static float sm_control[768];
static unsigned sm_words, sm_rows, sm_changed;
static float sm_abs, sm_l1, sm_mass, sm_av, sm_fp16, sm_fp16_control;

static void sm_reference(float *x, int n)
{
    unsigned code = tb_pk_sm_model(x,n);
    att_errors += code != 0x5101;
}

static void sm_direct(unsigned n, unsigned edge)
{
    unsigned stride = (n+7)&~7u;
    static const float gaps[] = {0, -0.f, -0x1p-22f, -0x1.fffffep-23f, -0x1p-21f,
                                 -0.69314718f, -1, -16, -17.3f, -36, -36.99999f,
                                 -37, -80, -81, -511.5f};
    float *rows = sm_fixture.scores;
    memset(&sm_fixture, 0xa5, sizeof sm_fixture);
    for (unsigned h = 0; h < 3; ++h) {
        float *r = rows+h*stride;
        for (unsigned j = 0; j < n; ++j) {
            float a = att_sample(65539*n + 127*h + j);
            if (!edge) r[j] = a * (h == 0 ? 0.25f : h == 1 ? 2.f : 16.f);
            else if (!h) r[j] = 511.999969482421875f;
            else if (h == 1) r[j] = gaps[j % (sizeof gaps/sizeof *gaps)];
            else r[j] = j & 1 ? -511.999969482421875f : 511.999969482421875f;
        }
        memcpy(cpu_scores+h*stride, r, 4*n);
        memcpy(sm_control+h*stride, r, 4*n);
        softmax(cpu_scores+h*stride, n);
        sm_reference(sm_control+h*stride, n);
    }
    struct tb_pk_sm_stats stats;
    if (!tb_pk_sm_test(&sp, rows, n, counted_softmax, &stats)) {
        ++att_errors;
        return;
    }
    att_errors += stats.groups != 1 || stats.cpu_groups != 0;
    for (unsigned h = 0; h < 3; ++h) {
        float l1 = 0, sum = 0;
        for (unsigned i = 0; i < stride; ++i) {
            unsigned j = h*stride+i;
            float value = rows[j];
            if (i >= n) {
                att_errors += bits(value) != 0xa5a5a5a5u;
                continue;
            }
            ++sm_words;
            att_errors += bits(value) != bits(sm_control[j]);
            att_errors += !(value >= 0 && value <= 1);
            float d = fabsf(value-cpu_scores[j]);
            sm_abs = fmaxf(sm_abs,d);
            l1 += d;
            sum += value;
        }
        sm_l1 = fmaxf(sm_l1,l1);
        sm_mass = fmaxf(sm_mass,fabsf(sum-1.f));
        ++sm_rows;
    }
    for (unsigned j = 3*stride; j < 384; ++j)
        att_errors += bits(rows[j]) != 0xa5a5a5a5u;
    for (unsigned i = 0; i < 4; ++i)
        att_errors += sm_fixture.pre[i] != 0xa5a5a5a5u || sm_fixture.post[i] != 0xa5a5a5a5u;
}

static void sm_reject(void)
{
    struct tb_pk_sm_stats stats;
    float *x = sm_fixture.scores;
    for (unsigned j = 0; j < 24; ++j)
        x[j] = att_sample(j);
    /* Last head crosses the boundary after two heads were computed in
     * DMEM. Fallback must still see all the original RDRAM words. */
    x[23] = -512.f;
    memcpy(sm_control, x, 96);
    for (unsigned h = 0; h < 3; ++h)
        softmax(sm_control+8*h,8);
    unsigned before = reductions;
    att_errors += !tb_pk_sm_test(&sp, x, 8, counted_softmax, &stats);
    att_errors += stats.cpu_groups != 1 || reductions != before+3 || memcmp(sm_control,x,96)!=0;
    x[0] = 512.f;
    for (unsigned j = 0; j < 2; ++j) {
        uint32_t word = j ? 0xff800000u : 0x7fc00001u;
        memcpy(x+23, &word, 4);
        memcpy(sm_control, x, 96);
        att_errors += tb_pk_sm_test(&sp, x, 8, counted_softmax, &stats);
        att_errors += reductions != before+3 || sp.failed || memcmp(sm_control,x,96)!=0;
    }
    att_errors += tb_pk_sm_test(&sp,x,0,softmax,&stats) || tb_pk_sm_test(&sp,x,129,softmax,&stats);
    att_errors += tb_pk_attend_sm(&sp,&history,0,query,cpu_out,softmax,NULL);
    att_errors += tb_pk_attend_sm(&sp,&history,129,query,cpu_out,softmax,NULL);
    att_errors += tb_pk_attend_sm(&sp,&history,1,query,cpu_out,NULL,NULL);
    /* Reuse the final edge history. Two constant-key groups exceed the
     * limit, the all-zero group stays in range, and K3 alternates signs. */
    memset(query, 0, sizeof query);
    for (unsigned j = 0; j < 384; ++j)
        query[j] = 100.f;
    query[576] = 1024.f;
    att_errors += !tb_pk_attend(&sp,&history,128,query,cpu_out,softmax);
    att_errors += !tb_pk_attend_sm(&sp,&history,128,query,sm_control,counted_softmax,&stats);
    att_errors += stats.groups != 4 || stats.cpu_groups != 3 || reductions != before+12;
    att_errors += memcmp(cpu_out,sm_control,sizeof cpu_out)!=0;
#ifdef TB_PK_HOST_TEST
    memset(query, 0, sizeof query);
    for (unsigned i = 1; i <= 4; ++i) {
        struct tb_pk_sp failed = {0};
        tb_pk_sm_inject = i;
        memset(sm_control, 0xa5, sizeof sm_control);
        att_errors += tb_pk_attend_sm(&failed,&history,128,query,sm_control,counted_softmax,&stats);
        att_errors += !failed.failed || stats.groups != i-1 || reductions != before+12;
        for (unsigned j = (i-1)*192; j < 768; ++j)
            att_errors += bits(sm_control[j]) != 0xa5a5a5a5u;
        att_errors += !tb_pk_drain(&failed) || !failed.failed;
        att_errors += tb_pk_attend(&failed,&history,128,query,sm_control,softmax);
        att_errors += tb_pk_attend_sm(&failed,&history,128,query,sm_control,softmax,NULL);
    }
    tb_pk_sm_inject = 0;
#endif
}

static unsigned check_softmax(void)
{
    unsigned cases = 0;
#ifndef TB_PK_N64_CHECK
    double sq = 0, energy = 0, fp = 0, fp_control = 0, fp_energy = 0;
#endif
    for (unsigned edge = 0; edge < 2; ++edge) {
        for (unsigned n = 1; n <= 128; ++n) {
            append_fixture(n-1,edge);
#ifdef TB_PK_N64_CHECK
            if (n != 1 && n != 7 && n != 8 && n != 9 && n != 24 &&
                n != 65 && n != 127 && n != 128)
                continue;
#endif
            sm_direct(n,edge);
            for (unsigned i = 0; i < 768; ++i)
                query[i] = edge && i < 576 ? (i < 384 ? 1.f : -0.f) : att_sample(131071+768*n+i);
            struct tb_pk_sm_stats stats;
            tb_v6_grouped(query,half_k,half_v,128,n,cpu_out,cpu_scores);
            /* Matched reader softmax, then independent scalar softmax
             * specification in the original grouped control. */
            if (!tb_pk_attend(&sp,&history,n,query,sm_control,softmax) ||
                !tb_pk_attend(&sp,&history,n,query,quant_out,sm_reference))
                return att_errors+1;
            att_output.lo = att_output.hi = poison_word;
            if (!tb_pk_attend_sm(&sp,&history,n,query,att_output.y,counted_softmax,&stats))
                return att_errors+1;
            ++cases;
            att_errors += stats.groups != 4 || stats.cpu_groups || reductions;
            att_errors += att_output.lo != poison_word || att_output.hi != poison_word;
            for (unsigned j = 0; j < 768; ++j) {
                float y = att_output.y[j], delta = y-sm_control[j];
                att_errors += !isfinite(y) || bits(y)!=bits(quant_out[j]);
                sm_changed += bits(y)!=bits(sm_control[j]);
                sm_av = fmaxf(sm_av, fabsf(delta));
                sm_fp16 = fmaxf(sm_fp16, fabsf(y-cpu_out[j]));
                sm_fp16_control = fmaxf(sm_fp16_control, fabsf(sm_control[j]-cpu_out[j]));
#ifndef TB_PK_N64_CHECK
                sq += (double)delta*delta;
                energy += (double)sm_control[j]*sm_control[j];
                double a = (double)y - cpu_out[j], b = (double)sm_control[j] - cpu_out[j];
                fp += a*a;
                fp_control += b*b;
                fp_energy += (double)cpu_out[j]*cpu_out[j];
#endif
            }
#ifdef TB_PK_N64_CHECK
            if (n==24 || n==128)
                SM_LOG("SM,EMU,n=%u,edge=%u,load=%u,group=%u,bad=%u\n",n,edge,
                       (unsigned)stats.load_count,(unsigned)stats.group_count,att_errors);
            sc64aux_poll();
#endif
        }
    }
    sm_reject();
    att_errors += sm_abs > 5e-6f || sm_l1 > 1e-5f || sm_mass > 1e-5f || sm_av > 0.001f;
#ifndef TB_PK_N64_CHECK
    SM_LOG("SM,HOST,rel=%.10g,fp16=%.10g,control_fp16=%.10g\n",
           sqrt(sq/energy),sqrt(fp/fp_energy),sqrt(fp_control/fp_energy));
#endif
    SM_LOG("SM,ERROR,p=%08x,l1=%08x,mass=%08x,av=%08x,fp16=%08x,ctrl=%08x\n",
           (unsigned)bits(sm_abs),(unsigned)bits(sm_l1),(unsigned)bits(sm_mass),
           (unsigned)bits(sm_av),(unsigned)bits(sm_fp16),(unsigned)bits(sm_fp16_control));
    SM_LOG("SM,END,cases=%u,rows=%u,words=%u,out=%u,changed=%u,fallback_heads=%u,bad=%u\n",
           cases,sm_rows,sm_words,cases*768,sm_changed,reductions,att_errors);
    return att_errors;
}
#undef SM_LOG
