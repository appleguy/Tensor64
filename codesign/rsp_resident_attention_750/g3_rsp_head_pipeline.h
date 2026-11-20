/* Opt-in G3 RSP-resident attention head for the staged guest, no default edits.
 * Mode 1: KeyDot command + RSP Softmax command + ValueDot command.
 * Mode 2: one Head_Run command: KeyDot -> Softmax -> ValueDot.
 * C reference is shared with the host replay; only the RSP runs score/exp/
 * normalization and two value dots in the guest. CPU prepares fixed scales
 * and finishes the one scalar head output scale after RSP completion.
 */
#ifndef G3_RSP_HEAD_PIPELINE_H
#define G3_RSP_HEAD_PIPELINE_H
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include "g3_fixed_attention.h"

#ifndef G3_RSP_HEAD_MODE
#error "G3_RSP_HEAD_MODE must be explicitly set to 1 or 2"
#endif
#if G3_RSP_HEAD_MODE != 1 && G3_RSP_HEAD_MODE != 2
#error "Unsupported RSP head ladder rung"
#endif
_Static_assert(E_CTX==256 && E_HD==64 && E_NH==8,
               "RSP head v1 requires 256 context, eight 64-wide heads");

typedef struct __attribute__((aligned(64))) {
    uint32_t key_bank, query_codes, raw_logits, value_bank;
    uint32_t weight_codes, value_half0, value_half1;
    uint32_t gain_and_vs, stats, active_n;
    uint32_t reserved[6]; /* 64B RSP DMA descriptor */
} g3_rsp_head_desc;
_Static_assert(sizeof(g3_rsp_head_desc)==64,"RSP descriptor ABI is 64B");
_Static_assert(offsetof(g3_rsp_head_desc, active_n)==36,"active n offset");

static g3_rsp_head_desc g3_rsp_desc[E_NH] __attribute__((aligned(64)));
static uint16_t g3_rsp_scale_table[E_NH][E_CTX*2] __attribute__((aligned(64)));
/* A whole cache line per head avoids stale sharing across DMA outputs. */
static uint32_t g3_rsp_stats[E_NH][16] __attribute__((aligned(64)));
static uint16_t g3_rsp_val_first[E_NH*E_HD*2] __attribute__((aligned(64)));

static bool g3_rsp_head_prep(e_state *s, unsigned l, unsigned h, unsigned n) {
    g3_rsp_head_desc *d=&g3_rsp_desc[h];
    uint16_t *scale=g3_rsp_scale_table[h];
    const float *ks=s->ks[l][h/4], *vs=s->vs[l][h/4];
    for (unsigned t=0;t<E_CTX;t++) {
        if (t<n) {
            int16_t q=g3_score_gain_q15(s->qscale[h],ks[t]);
            uint16_t v=g3_value_scale_q16(vs[t]);
            if (q<0 || !v) return false;
            scale[t]=(uint16_t)q; scale[E_CTX+t]=v;
        } else {
            scale[t]=0;scale[E_CTX+t]=0;
        }
    }
    memset(d,0,sizeof *d);
    d->key_bank=w7_phys24(s->kc[l][h/4]);
    d->query_codes=w7_phys24(s->qcodes+h*E_HD);
    d->raw_logits=w7_phys24(raw+h*E_CTX*2);
    d->value_bank=w7_phys24(s->vc[l][h/4]);
    d->weight_codes=w7_phys24(s->wcodes+h*E_CTX);
    d->value_half0=w7_phys24(g3_rsp_val_first+h*E_HD*2);
    d->value_half1=w7_phys24(g3_val_second+h*E_HD*2);
    d->gain_and_vs=w7_phys24(scale);
    d->stats=w7_phys24(g3_rsp_stats[h]);
    d->active_n=n;
    kernel_cache_wb(scale,sizeof g3_rsp_scale_table[h]);
    kernel_cache_wb(d,sizeof *d);
    return true;
}
static bool g3_rsp_head_pipeline(void *ctx,void *state_ptr,unsigned l) {
    (void)ctx;
    e_state *s=state_ptr;
    if (s->pos>=E_CTX) return false;
    const unsigned n=s->pos+1;
    uint64_t waits=0;
    for (unsigned h=0;h<E_NH;h++)
        if (!g3_rsp_head_prep(s,l,h,n)) return false;
#if G3_RSP_HEAD_MODE==1
    /* Explicit CPU RSP scheduling, no CPU softmax and no K unpack. */
    for (unsigned h=0;h<E_NH;h++) {
        g3_rsp_head_desc *d=&g3_rsp_desc[h];
        for(unsigned half=0;half<2;half++)
            rspq_write(kv_overlay,0,d->key_bank+half*128*E_HD,
                 d->query_codes,d->raw_logits+half*128*4,128);
        rspq_syncpoint_t kdone=w7_sp_new();
        if (!G3_ATTN_SP_WAIT(kdone,&waits)) return false;
        rspq_write(kv_overlay,2,w7_phys24(d),0,0,0);
        for(unsigned half=0;half<2;half++)
            rspq_write(kv_overlay,1,d->value_bank+half*128*E_HD,
                d->weight_codes+half*128*2,
                half?d->value_half1:d->value_half0,128);
    }
#else
    for (unsigned h=0;h<E_NH;h++)
        rspq_write(kv_overlay,3,w7_phys24(&g3_rsp_desc[h]),0,0,0);
#endif
    rspq_syncpoint_t done=w7_sp_new();
    if (!G3_ATTN_SP_WAIT(done,&waits)) return false;
    kernel_cache_inv(g3_rsp_val_first,sizeof g3_rsp_val_first);
    kernel_cache_inv(g3_val_second,sizeof g3_val_second);
    kernel_cache_inv(g3_rsp_stats,sizeof g3_rsp_stats);
    for (unsigned h=0;h<E_NH;h++) {
        uint32_t maxp=g3_rsp_stats[h][0], sum=g3_rsp_stats[h][1];
        uint32_t sh=g3_rsp_stats[h][2];
        if (!maxp||!sum||sh>16) return false;
        float ws=(float)((double)(1u<<sh)/(65536.0*(double)sum));
        if (!isfinite(ws)||ws<=0.0f) return false;
        s->wscale[h]=ws;
        int32_t right[E_HD];
        unpack_dots(g3_rsp_val_first+h*E_HD*2,E_HD,s->vdots+h*E_HD);
        unpack_dots(g3_val_second+h*E_HD*2,E_HD,right);
        for(unsigned d=0;d<E_HD;d++) {
            int64_t v=(int64_t)s->vdots[h*E_HD+d]+right[d];
            if(v<INT32_MIN || v>INT32_MAX) return false;
            s->vdots[h*E_HD+d]=(int32_t)v;
        }
    }
    return true;
}
#endif
