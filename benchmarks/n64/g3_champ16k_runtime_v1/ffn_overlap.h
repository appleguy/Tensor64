/* Overlap the shared FFN activation with the independent routed-expert
 * gate/up GEMVs. The latter use a separate output buffer; their input is
 * checked against the normal later requantization before results are used. */
/* Attention scratch is dead from FFN entry through the expert projections.
 * Reuse it for both DMA outputs; keep each start and end cache-line aligned. */
#define G3_EXPERT_RAW_BYTES ((X5V6_MOE_EXPERT * 4u + 63u) & ~63u)
_Static_assert(sizeof(((e_state *)0)->kdots) >= 2u * G3_EXPERT_RAW_BYTES + 63u,
               "attention scratch too small for expert outputs");
static uint16_t *g3_expert_raw(e_state *s, unsigned k) {
    uintptr_t p = ((uintptr_t)s->kdots + 63u) & ~(uintptr_t)63u;
    return (uint16_t *)(p + k * G3_EXPERT_RAW_BYTES);
}
static int16_t g3_expert_act[E_D] __attribute__((aligned(64)));
static int32_t g3_expert_sums[E_D/64];
static int16_t g3_expert_scaled_act[2][E_D] __attribute__((aligned(64)));
static int32_t g3_expert_scaled_sums[2][E_D/64] __attribute__((aligned(64)));
static float g3_expert_scale;
static unsigned g3_expert_layer;
static bool g3_expert_pending;

static bool g3_ffn_overlap(void *ctx, const void *model_ptr, void *state_ptr, unsigned layer) {
    e_state *s=state_ptr; const e_model *m=model_ptr;
    const e_mat *w=m->w[layer], *ex=m->moe_w[layer];
    const e_quant *q=&s->quant;
    if (w[M_WG].rows!=E_F || w[M_WU].rows!=E_F ||
        ex[0].rows!=X5V6_MOE_EXPERT || ex[1].rows!=X5V6_MOE_EXPERT ||
        ex[0].cols!=E_D || ex[1].cols!=E_D || E_D%64) return false;
    g3_expert_pending=false;
#ifdef G3_FFN_TILE
    if (!g3_tile_epilogue(ctx,&w[M_WG],q,s->gate)) return false;
    if (!g3_tile_epilogue(ctx,&w[M_WU],q,s->up)) return false;
#else
    if (!rsp_gemv(ctx,&w[M_WG],q,s->q6)) return false;
    float f=q->scale/64.0f;
    for (unsigned i=0;i<E_F;i++) s->gate[i]=(float)s->q6[i]*f;
    if (!rsp_gemv(ctx,&w[M_WU],q,s->q6)) return false;
    for (unsigned i=0;i<E_F;i++) s->up[i]=(float)s->q6[i]*f;
#endif
    memcpy(g3_expert_act,q->act,sizeof g3_expert_act);
    memcpy(g3_expert_sums,q->sums,sizeof g3_expert_sums);
    g3_expert_scale=q->scale; g3_expert_layer=layer;
    kernel_cache_wb(q->act,E_D*sizeof(q->act[0]));
    kernel_cache_wb(q->sums,(E_D/64)*sizeof(q->sums[0]));
    kernel_cache_wbi(g3_expert_raw(s,0),2u * G3_EXPERT_RAW_BYTES);
#ifdef G3_EDGE_GROUP_COUNT
    uint32_t edge_ids[2];
    unsigned edge_shapes[2]={g3_edge_group_shape_for(&ex[0],2),
                             g3_edge_group_shape_for(&ex[1],3)};
#endif
    for (unsigned k=0;k<2;k++) {
        const int16_t *act; const int32_t *sums;
        if (!e_quant_exp_inputs(q,E_D,ex[k].scale_exp,g3_expert_scaled_act[k],
                               g3_expert_scaled_sums[k],&act,&sums)) return false;
        kernel_cache_wb((void *)act,E_D*sizeof(*act));
        kernel_cache_wb((void *)sums,(E_D/64)*sizeof(*sums));
        rspq_write(scaled_overlay,1,w7_phys24(ex[k].codes),w7_phys24(act),
                   w7_phys24(g3_expert_raw(s,k)),ex[k].rows,w7_phys24(ex[k].scales),
                   w7_phys24(sums),E_D/64,0);
#ifdef G3_EDGE_GROUP_COUNT
        edge_ids[k]=g3_edge_command_submit(edge_shapes[k]);
#endif
    }
    rspq_syncpoint_t done=w7_sp_new();
    t64_swiglu(s->gate,s->up,E_F,s->ff);
    uint64_t ticks=0;
    if (!G3_FFN_SP_WAIT(done,&ticks)) return false;
#ifdef G3_EDGE_GROUP_COUNT
    g3_edge_command_complete(edge_ids[0]);
    g3_edge_command_complete(edge_ids[1]);
    /* Two consecutive batch commands leave their completed counts in DMEM. */
    g3_edge_group_observe_value(&ex[0], 2, *G3_GROUP_COUNTER_PREV);
    g3_edge_group_observe(&ex[1], 3);
#endif
    g3_expert_pending=true;
    return true;
}

static bool g3_ffn_expert_cached(void *ctx, const void *model_ptr, void *state_ptr, unsigned layer) {
    (void)ctx; (void)model_ptr;
    e_state *s=state_ptr; const e_quant *q=&s->quant;
    if (!g3_expert_pending || g3_expert_layer!=layer ||
        memcmp(&q->scale,&g3_expert_scale,sizeof q->scale) ||
        memcmp(q->act,g3_expert_act,sizeof g3_expert_act) ||
        memcmp(q->sums,g3_expert_sums,sizeof g3_expert_sums)) return false;
    g3_expert_pending=false;
    float f=q->scale/64.0f;
    for (unsigned k=0;k<2;k++) {
        kernel_cache_inv(g3_expert_raw(s,k),G3_EXPERT_RAW_BYTES);
        unpack_dots(g3_expert_raw(s,k),X5V6_MOE_EXPERT,s->q6);
        float *dst=k?s->up:s->gate;
        for (unsigned i=0;i<X5V6_MOE_EXPERT;i++) dst[i]=(float)s->q6[i]*f;
    }
    t64_swiglu(s->gate,s->up,X5V6_MOE_EXPERT,s->ff);
    return true;
}
