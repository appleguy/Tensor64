/* Guest-only experimental tile epilogue. The fenced overlay publishes a count
 * only after each 128-byte output DMA is idle. This word is in the overlay's
 * saved DMEM, not RDRAM; the init command and its syncpoint make its ownership
 * unambiguous even after a different overlay ran. */
/* GV_PARAM+36: DMEM 0x220 (GV_STATE) + 0xCE0 (D512) or 0xA00 (D640), +36. */
#if E_D_CFG == 640
#define G3_GV_PARAM_DMEM 0xA4000C20u
#else
#define G3_GV_PARAM_DMEM 0xA4000F00u
#endif
#define G3_TILE_COUNTER ((volatile uint32_t *)(G3_GV_PARAM_DMEM+36u))
#define G3_GROUP_COUNTER ((volatile uint32_t *)(G3_GV_PARAM_DMEM+40u))
#define G3_GROUP_COUNTER_PREV ((volatile uint32_t *)(G3_GV_PARAM_DMEM+44u))
#ifdef G3_EDGE_GROUP_COUNT
static unsigned g3_edge_group_shape_for(const e_mat *m, unsigned path) {
    if (!g3_edge_capture) return UINT32_MAX;
    unsigned matrix=13, layer=UINT32_MAX;
    for (unsigned l=0;l<E_LAYERS;l++) {
        for (unsigned i=0;i<7;i++) if (m==&model.w[l][i]) { matrix=i; layer=l; }
        for (unsigned i=0;i<3;i++) if (m==&model.moe_w[l][i]) { matrix=7+i; layer=l; }
    }
    if (m==&model.g3_head_a) matrix=10;
    else if (m==&model.g3_head_b) matrix=11;
    else if (m==&engram_mat) matrix=12;
    return g3_edge_group_shape(matrix,layer,path,m->rows,m->cols);
}
static void g3_edge_group_observe_value(const e_mat *m, unsigned path, uint32_t groups) {
    g3_edge_group_record(g3_edge_group_shape_for(m,path),groups);
}
static void g3_edge_group_observe(const e_mat *m, unsigned path) {
    g3_edge_group_observe_value(m,path,*G3_GROUP_COUNTER);
}
#endif
static int16_t g3_tile_exp_act[E_MAXCOLS] __attribute__((aligned(64)));
static int32_t g3_tile_exp_sums[(E_MAXCOLS + 63) / 64] __attribute__((aligned(64)));
static bool g3_tile_epilogue(void *ctx, const e_mat *m, const e_quant *q, float *out) {
    (void)ctx;
    const int16_t *act; const int32_t *sums;
    if (!e_quant_exp_inputs(q, m->cols, m->scale_exp, g3_tile_exp_act, g3_tile_exp_sums, &act, &sums)) return false;
    if (m->rows % 32 || m->cols % 64 || m->rows * 4u > DOT_BYTES) {
        int32_t *dots = state.q6;
        if (!rsp_gemv(ctx,m,q,dots)) return false;
        float f=q->scale/64.0f;
        for (unsigned i=0;i<m->rows;i++) out[i]=(float)dots[i]*f;
        return true;
    }
    uint64_t waited=0;
    rspq_write(scaled_overlay,2,0);
    rspq_syncpoint_t init=w7_sp_new();
    if (!G3_TILE_SP_WAIT(init,&waited)) { X5_STEP_FAIL("tile_init_timeout", "rows=%u,sp_status=%08x,sp_pc=%08x",m->rows,*(volatile uint32_t *)0xA4040010u,*(volatile uint32_t *)0xA4080000u); return false; }
    if (*G3_TILE_COUNTER != 0) { X5_STEP_FAIL("tile_init_counter", "rows=%u,value=%u",m->rows,*G3_TILE_COUNTER); return false; }
    kernel_cache_wb((void *)act,m->cols*sizeof(q->act[0]));
    kernel_cache_wb((void *)sums,(m->cols/64)*sizeof(q->sums[0]));
    rspq_write(scaled_overlay,1,w7_phys24(m->codes),w7_phys24(act),w7_phys24(raw),m->rows,
               w7_phys24(m->scales),w7_phys24(sums),m->cols/64,0);
#ifdef G3_EDGE_GROUP_COUNT
    uint32_t edge_id=g3_edge_command_submit(g3_edge_group_shape_for(m,0));
#endif
    rspq_flush();
    float f=q->scale/64.0f;
    for (unsigned tile=0;tile<m->rows/32;tile++) {
        uint32_t start=TICKS_READ();
        G3_TILE_WAIT_BEGIN();
        while (*G3_TILE_COUNTER < tile+1) {
            if (w7_expired(start,(uint32_t)TICKS_FROM_MS(W7_RSP_TIMEOUT_MS))) {
                G3_TILE_WAIT_END(); X5_STEP_FAIL("tile_wait_timeout", "rows=%u,tile=%u,value=%u",m->rows,tile,*G3_TILE_COUNTER); return false;
            }
        }
        G3_TILE_WAIT_END();
        kernel_cache_inv(raw+tile*64,128);
        int32_t dots[32];
        unpack_dots(raw+tile*64,32,dots);
        for (unsigned j=0;j<32;j++) out[tile*32+j]=(float)dots[j]*f;
    }
    /* The output DMA finished, but keep the overlay live until the command
     * itself has returned before another overlay can reuse its DMEM. */
    rspq_syncpoint_t done=w7_sp_new();
    if (!G3_TILE_SP_WAIT(done,&waited)) { X5_STEP_FAIL("tile_done_timeout", "rows=%u",m->rows); return false; }
#ifdef G3_EDGE_GROUP_COUNT
    g3_edge_command_complete(edge_id);
    g3_edge_group_observe(m, 0);
#endif
    if (stream.policy == POL_SD_SCHED && sd_pending &&
        w7_chain_sd_gap_ready(&chain) && !sd_service(false)) return false;
    return true;
}
