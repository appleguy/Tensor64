/* Host-only numerical ladder evaluation. Included in a private shadow copy
 * of e2e_core.c; production files and defaults remain unchanged. */
#include "g3_fixed_attention.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    unsigned long long heads, tokens, bad, code_diff, value_samples, prob_samples;
    unsigned long long invalid_gain, invalid_v;
    double abs_prob_sum, abs_value_sum, code_abs_sum, max_prob, max_value;
    double worst_head_l1, sum_head_l1, worst_head_linf;
    double gain_max, vs_min, vs_max, logits_min, logits_max, score_abs_sum, max_score;
    unsigned long long score_n;
    unsigned rows[8];
} g3_eval_stats;
static g3_eval_stats g3_stat;
static int g3_report_armed=0;
static void g3_report(void) {
    const g3_eval_stats *s=&g3_stat;
    fprintf(stderr,
      "G3_HEAD_EVAL {\"heads\":%llu,\"tokens_seen\":%llu,\"invalid_heads\":%llu,"
      "\"invalid_gain\":%llu,\"invalid_vs\":%llu,\"codes_different\":%llu,"
      "\"weight_samples\":%llu,\"mean_abs_weight_error\":%.11g,\"max_abs_weight_error\":%.11g,"
      "\"mean_abs_probability_error\":%.11g,\"max_abs_probability_error\":%.11g,"
      "\"mean_head_l1_probability\":%.11g,\"max_head_l1_probability\":%.11g,"
      "\"max_head_linf_probability\":%.11g,\"mean_abs_q8_score_error\":%.11g,"
      "\"max_abs_q8_score_error\":%.11g,\"gain_max\":%.11g,"
      "\"vs_min\":%.11g,\"vs_max\":%.11g,\"logits_min\":%.11g,"
      "\"logits_max\":%.11g}\n",
      s->heads,s->tokens,s->bad,s->invalid_gain,s->invalid_v,s->code_diff,
      s->value_samples,
      s->value_samples ? s->abs_value_sum/s->value_samples:0,s->max_value,
      s->prob_samples ? s->abs_prob_sum/s->prob_samples:0,s->max_prob,
      s->heads?s->sum_head_l1/s->heads:0,s->worst_head_l1,s->worst_head_linf,
      s->score_n?s->score_abs_sum/s->score_n:0,s->max_score,
      s->gain_max,s->vs_min,s->vs_max,s->logits_min,s->logits_max);
}
static int g3_reference_eval(unsigned pos, unsigned h, unsigned n,
    const int32_t *dots, const float *ks, const float *vs, float qs,
    float *real_w, const int16_t *original_wcode,
    float old_wscale, float *new_wscale, int16_t *new_wcode) {
    if (!g3_report_armed) {
        g3_report_armed=1;
        g3_stat.vs_min=1e30;
        g3_stat.logits_min=1e30;
        atexit(g3_report);
    }
    if (h==0) g3_stat.tokens++;
    g3_stat.heads++;
    g3_stat.rows[h]++;
    g3_head_ref r;
    if (!g3_head_fixed_ref(dots,ks,vs,qs,n,&r)) {
        g3_stat.bad++;g3_stat.invalid_gain+=r.invalid_gains;
        g3_stat.invalid_v+=r.invalid_vscales;
        if (g3_stat.bad<6) fprintf(stderr,"G3_HEAD_INVALID pos=%u h=%u n=%u dot=%d ks=%.8g vs=%.8g qs=%.8g\n",pos,h,n,dots[0],ks[0],vs[0],qs);
        return 0;
    }
    float old_sum=0.0f;
    for (unsigned t=0;t<n;t++) old_sum+=real_w[t]/vs[t];
    (void)old_wscale;
    double head_l1=0,head_linf=0;
    for (unsigned t=0;t<n;t++) {
        double old_p=real_w[t]/vs[t];
        double new_p=(double)r.exp_q15[t]/r.sum_exp_q15;
        double d=fabs(new_p-old_p);
        head_l1+=d;
        if (d>head_linf) head_linf=d;
        g3_stat.abs_prob_sum+=d;
        if (d>g3_stat.max_prob) g3_stat.max_prob=d;
        g3_stat.prob_samples++;
        double dw=fabs((double)r.codes[t]*r.value_scale-real_w[t]);
        g3_stat.abs_value_sum+=dw;
        if (dw>g3_stat.max_value) g3_stat.max_value=dw;
        g3_stat.value_samples++;
        if (original_wcode[t] != (int16_t)r.codes[t]) g3_stat.code_diff++;
        double raw=(double)dots[t]*(double)qs*(double)ks[t]*0.125;
        double err=fabs((double)r.scores_q8[t]/256-raw);
        if(err>g3_stat.max_score)g3_stat.max_score=err;
        g3_stat.score_abs_sum+=err;g3_stat.score_n++;
        if(raw<g3_stat.logits_min)g3_stat.logits_min=raw;
        if(raw>g3_stat.logits_max)g3_stat.logits_max=raw;
        if(vs[t]<g3_stat.vs_min)g3_stat.vs_min=vs[t];
        if(vs[t]>g3_stat.vs_max)g3_stat.vs_max=vs[t];
        double gain=(double)qs*ks[t]*134217728.;
        if(gain>g3_stat.gain_max)g3_stat.gain_max=gain;
    }
    g3_stat.sum_head_l1+=head_l1;
    if(head_l1>g3_stat.worst_head_l1)g3_stat.worst_head_l1=head_l1;
    if(head_linf>g3_stat.worst_head_linf)g3_stat.worst_head_linf=head_linf;
#if defined(G3_REPLAY_FIXED_SOFTMAX)
    for (unsigned t=0;t<G3_HEAD_CTX;t++) new_wcode[t]=(int16_t)r.codes[t];
    *new_wscale=r.value_scale;
#else
    (void)new_wscale;(void)new_wcode;
#endif
    return 1;
}
