#include "moe_contract.h"
#include <math.h>
#include <string.h>
#include "../kernels/t64_kernels.h"

enum { WG=4, WU=5, WD=6 };

unsigned t64_moe_matrix_bytes(unsigned rows, unsigned cols) { return rows*cols/2 + rows*cols/32; }
unsigned t64_moe_bank_bytes(unsigned f_e) { return 2*t64_moe_matrix_bytes(f_e,E_D) + t64_moe_matrix_bytes(E_D,f_e); }

uint32_t t64_moe_crc32(uint32_t crc, const void *data, size_t bytes) {
    const uint8_t *p=(const uint8_t *)data; crc=~crc;
    while(bytes--) { crc^=*p++; for(unsigned k=0;k<8;k++) crc=(crc>>1)^(0xedb88320u&-(crc&1u)); }
    return ~crc;
}

void t64_moe_reset(t64_moe_context *m) {
    unsigned experts=m->experts, top_k=m->top_k, f_e=m->f_e, slot_bytes=m->slot_bytes;
    uint8_t *slots[3][T64_MOE_MAX_TOPK]; memcpy(slots,m->slots,sizeof slots);
    const uint8_t *router=m->router,*all=m->all_banks;
    t64_moe_io io=m->io;
    memset(m,0,sizeof(*m)); m->experts=experts; m->top_k=top_k; m->f_e=f_e; m->slot_bytes=slot_bytes;
    memcpy(m->slots,slots,sizeof slots); m->router=router; m->all_banks=all;
    m->io=io; m->dma_layer=-1; m->dma_slot=-1;
}

static uint32_t now(t64_moe_context *m) { return m->io.clock?m->io.clock(m->io.opaque):0; }

bool t64_moe_finish_pending(t64_moe_context *m,const t64_moe_io *io) {
    if(!m->dma_pending) return true;
    uint32_t start=io&&io->clock?io->clock(io->opaque):0, fence_end=start;
    if(io&&io->wait) io->wait(io->opaque);
    if(io&&io->clock) fence_end=io->clock(io->opaque);
    if(m->dma_layer<0||m->dma_layer>=3||m->dma_slot<0||(unsigned)m->dma_slot>=m->top_k) return false;
    if(io&&io->post_cache) io->post_cache(io->opaque,m->slots[m->dma_layer][m->dma_slot],m->slot_bytes);
    uint32_t end=io&&io->clock?io->clock(io->opaque):fence_end;
    /* pi_wait / pi_ticks keep the v2.3 meaning (fence plus post-fence cache op; issue incl. pre-DMA op to end). */
    uint32_t waited=(uint32_t)(end-start), transfer=(uint32_t)(end-m->dma_start_tick);
    m->dma_wait_ticks+=waited; m->prefetched_wait_ticks+=waited; m->prefetched_pi_ticks+=transfer;
    m->cum_fence_ticks+=(uint32_t)(fence_end-start); m->cum_post_cache_ticks+=(uint32_t)(end-fence_end);
    m->cum_pi_fence_ticks+=(uint32_t)(fence_end-m->dma_issue_tick);
    m->loaded[m->dma_layer][m->dma_slot]=true; m->loaded_expert[m->dma_layer][m->dma_slot]=m->dma_expert;
    m->dma_pending=false; m->dma_layer=-1; m->dma_slot=-1; m->inflight--; return true;
}

void t64_moe_route_topk(t64_moe_context *m,unsigned l,const float *h,unsigned *out) {
    const int8_t *w=(const int8_t *)(m->router+l*m->experts*E_D);
    uint32_t t0=now(m);
    for(unsigned e=0;e<m->experts;e++) {
        float sum=0.0f; const int8_t *row=w+e*E_D;
        for(unsigned d=0;d<E_D;d++) sum+=(float)row[d]*h[d];
        m->router_scores[e]=sum;
    }
    unsigned first=0; float best=-INFINITY;
    for(unsigned e=0;e<m->experts;e++) if(m->router_scores[e]>best) { best=m->router_scores[e]; first=e; }
    out[0]=first;
    if(m->top_k>1) {
        unsigned second=(first==0)?1:0; float s2=-INFINITY;
        for(unsigned e=0;e<m->experts;e++) if(e!=first&&m->router_scores[e]>s2) { s2=m->router_scores[e]; second=e; }
        out[1]=second;
    }
    uint32_t dt=(uint32_t)(now(m)-t0); m->router_ticks+=dt; m->prefetched_router_ticks+=dt; m->cum_router_ticks+=dt;
}

static bool issue_expert(t64_moe_context *m,unsigned l,unsigned k,unsigned e) {
    if(m->dma_pending && !t64_moe_finish_pending(m,&m->io)) return false;
    if(!m->io.issue) return false;
    uint8_t *dst=m->slots[l][k];
    m->dma_start_tick=now(m);
    if(m->io.pre_cache) m->io.pre_cache(m->io.opaque,dst,m->slot_bytes);
    m->dma_issue_tick=now(m); m->cum_pre_cache_ticks+=(uint32_t)(m->dma_issue_tick-m->dma_start_tick);
    m->io.issue(m->io.opaque,l,e,dst);
    m->dma_pending=true; m->dma_layer=(int)l; m->dma_slot=(int)k; m->dma_expert=e;
    if(++m->inflight>m->max_inflight) m->max_inflight=m->inflight;
    m->pi_bytes+=m->slot_bytes; m->pi_fetches++; m->cum_fetches++;
    m->prefetched_bytes+=m->slot_bytes; m->prefetched_fetches++; return true;
}

bool t64_moe_prepare_first_token(t64_moe_context *m,const e_model *model,const t64_moe_io *io) {
    (void)model; if(!m||!io||!m->experts||!m->router||!m->top_k||m->top_k>T64_MOE_MAX_TOPK) return false;
    m->io=*io; m->decode_active=true; m->next_routes_ready=false;
    for(unsigned l=0;l<3;l++) {
        if(!m->have_hidden[l]) return false;
        unsigned pick[T64_MOE_MAX_TOPK]; t64_moe_route_topk(m,l,m->previous_hidden[l],pick);
        for(unsigned k=0;k<m->top_k;k++) {
            m->route_cur[l][k]=pick[k]; m->route_next[l][k]=pick[k];
            if(m->loaded[l][k]&&m->loaded_expert[l][k]==pick[k]) continue;
            m->loaded[l][k]=false;
            if(!issue_expert(m,l,k,pick[k])||!t64_moe_finish_pending(m,&m->io)) return false;
        }
    }
    m->routes_from_first=true; m->next_routes_ready=true; return true;
}

void t64_moe_begin_token(t64_moe_context *m) {
    if(!m->next_routes_ready) return;
    for(unsigned l=0;l<3;l++) for(unsigned k=0;k<m->top_k;k++) m->route_cur[l][k]=m->route_next[l][k];
    m->current_from_first=m->routes_from_first; m->routes_from_first=false;
    m->current_token_pi_bytes=m->prefetched_bytes; m->prefetched_bytes=0;
    m->current_token_fetches=m->prefetched_fetches; m->prefetched_fetches=0;
    m->current_token_wait_ticks=m->prefetched_wait_ticks; m->prefetched_wait_ticks=0;
    m->current_token_router_ticks=m->prefetched_router_ticks; m->prefetched_router_ticks=0;
    m->current_token_pi_ticks=m->prefetched_pi_ticks; m->prefetched_pi_ticks=0;
    m->current_token_reuse_saved=m->prefetched_reuse_saved; m->prefetched_reuse_saved=0;
    m->next_routes_ready=false; m->decode_active=true;
}

void t64_moe_set_prefetch_next(t64_moe_context *m,bool enabled) { m->prefetch_next=enabled; }

static uint32_t ticks(e_state *s) { return s->clock?s->clock():0; }
static void stage_add(e_state *s,unsigned stage,uint32_t start,uint64_t *sub) {
    uint32_t dt=s->clock?(uint32_t)(ticks(s)-start):0; s->ticks[stage]+=dt; *sub+=dt;
}

static bool do_linear(e_state *s,const e_backend *be,const e_mat *mat,const float *x,float *y,
                      uint64_t *quant_t,uint64_t *gemv_t,uint64_t *epi_t) {
    uint32_t t=ticks(s);
    t64_quant q={s->quant.act,s->quant.sums,0.0f,mat->cols};
    if(!t64_quantize_act(x,mat->cols,&q)) return false;
    s->quant.scale=q.scale;
    stage_add(s,S_QUANT,t,quant_t); t=ticks(s);
    if(!be->gemv(be->ctx?be->ctx:s,mat,&s->quant,s->q6)) return false;
    stage_add(s,S_GEMV,t,gemv_t); t=ticks(s);
    float f=s->quant.scale/64.0f;
    for(unsigned r=0;r<mat->rows;r++) y[r]=(float)s->q6[r]*f;
    stage_add(s,S_EPI,t,epi_t); return true;
}

static e_mat expert_mat(const uint8_t *bank,unsigned f_e,unsigned which) {
    unsigned off=0; e_mat m={0};
    for(unsigned i=0;i<=which;i++) {
        unsigned rows=i<2?f_e:E_D,cols=i<2?E_D:f_e;
        e_mat cur={rows,cols,bank+off,bank+off+rows*cols/2,0};
        if(i==which) m=cur;
        off+=t64_moe_matrix_bytes(rows,cols);
    }
    return m;
}

int t64_moe_ffn_override(void *opaque,const e_model *model,e_state *s,
                         const e_backend *be,unsigned l,unsigned loop) {
    t64_moe_context *m=(t64_moe_context *)opaque;
    if(!m||!m->decode_active) return 0;
    if(l>=3||loop>=E_LOOPS) return -1;
    if(loop==0) {
        if(m->dma_pending&&m->dma_layer==(int)l && !t64_moe_finish_pending(m,&m->io)) return -1;
        for(unsigned k=0;k<m->top_k;k++) if(!m->loaded[l][k]||m->loaded_expert[l][k]!=m->route_cur[l][k]) return -1;
    }
    const unsigned sf=model->ffn,fe=m->f_e;
    const e_mat *sw=&model->w[l][WG],*su=&model->w[l][WU],*sd=&model->w[l][WD];
    uint32_t total=ticks(s),t=ticks(s);
    t64_quant tq={s->quant.act,s->quant.sums,0.0f,E_D};
    bool ok=t64_norm_quant(s->x,model->ffn_norm[l],E_D,&tq,s->n);
    s->quant.scale=tq.scale; if(!ok)return -1;
    stage_add(s,S_NORM,t,&m->shared_norm_ticks); t=ticks(s);
    uint32_t sh0=total;
    if(!be->gemv(be->ctx?be->ctx:s,sw,&s->quant,s->q6))return -1;
    stage_add(s,S_GEMV,t,&m->shared_gemv_ticks); t=ticks(s);
    t=ticks(s); for(unsigned i=0;i<sf;i++)s->gate[i]=(float)s->q6[i]*(s->quant.scale/64.0f);
    stage_add(s,S_EPI,t,&m->shared_epilogue_ticks);
    for(unsigned i=512;i<E_F;i++)s->gate[i]=0;
    t=ticks(s); if(!be->gemv(be->ctx?be->ctx:s,su,&s->quant,s->q6))return -1;
    stage_add(s,S_GEMV,t,&m->shared_gemv_ticks); t=ticks(s);
    t=ticks(s); for(unsigned i=0;i<sf;i++)s->up[i]=(float)s->q6[i]*(s->quant.scale/64.0f);
    stage_add(s,S_EPI,t,&m->shared_epilogue_ticks);
    for(unsigned i=512;i<E_F;i++)s->up[i]=0;
    t=ticks(s); t64_swiglu(s->gate,s->up,sf,s->ff); stage_add(s,S_ACT,t,&m->shared_act_ticks);
    if(!do_linear(s,be,sd,s->ff,s->down,&m->shared_quant_ticks,&m->shared_gemv_ticks,&m->shared_epilogue_ticks))return -1;
    memcpy(m->shared_down,s->down,sizeof m->shared_down);
    m->shared_ticks+=(uint32_t)(ticks(s)-sh0);

    uint32_t ex0=ticks(s);
    for(unsigned k=0;k<m->top_k;k++) {
        e_mat ew=expert_mat(m->slots[l][k],fe,0),eu=expert_mat(m->slots[l][k],fe,1),ed=expert_mat(m->slots[l][k],fe,2);
        t=ticks(s);
        t64_quant exq={s->quant.act,s->quant.sums,s->quant.scale,E_D};
        if(!t64_quantize_act(s->n,E_D,&exq))return -1;
        s->quant.scale=exq.scale;
        stage_add(s,S_QUANT,t,&m->expert_quant_ticks); t=ticks(s);
        if(!be->gemv(be->ctx?be->ctx:s,&ew,&s->quant,s->q6))return -1;
        stage_add(s,S_GEMV,t,&m->expert_gemv_ticks); t=ticks(s);
        t=ticks(s); for(unsigned i=0;i<fe;i++)s->gate[i]=(float)s->q6[i]*(s->quant.scale/64.0f);
        stage_add(s,S_EPI,t,&m->expert_epilogue_ticks);
        t=ticks(s); if(!be->gemv(be->ctx?be->ctx:s,&eu,&s->quant,s->q6))return -1;
        stage_add(s,S_GEMV,t,&m->expert_gemv_ticks); t=ticks(s);
        t=ticks(s); for(unsigned i=0;i<fe;i++)s->up[i]=(float)s->q6[i]*(s->quant.scale/64.0f);
        stage_add(s,S_EPI,t,&m->expert_epilogue_ticks);
        t=ticks(s); t64_swiglu(s->gate,s->up,fe,s->ff); stage_add(s,S_ACT,t,&m->expert_act_ticks);
        if(!do_linear(s,be,&ed,s->ff,s->down,&m->expert_quant_ticks,&m->expert_gemv_ticks,&m->expert_epilogue_ticks))return -1;
        if(k+1<m->top_k) memcpy(m->expert_down[k],s->down,sizeof m->expert_down[k]);
    }
    t=ticks(s);
    if(m->top_k==1) for(unsigned i=0;i<E_D;i++)s->x[i]=s->x[i]+m->shared_down[i]+s->down[i];
    else for(unsigned i=0;i<E_D;i++)s->x[i]=s->x[i]+m->shared_down[i]+m->expert_down[0][i]+s->down[i];
    stage_add(s,S_ACT,t,&m->expert_act_ticks);
    m->expert_ticks+=(uint32_t)(ticks(s)-ex0);
    return 1;
}

bool t64_moe_after_layer(void *opaque,const e_model *model,e_state *s,unsigned l,unsigned loop) {
    (void)model; t64_moe_context *m=(t64_moe_context *)opaque;
    if(!m||l>=3||loop+1!=E_LOOPS) return true;
    memcpy(m->previous_hidden[l],s->x,sizeof m->previous_hidden[l]); m->have_hidden[l]=true;
    if(!m->prefetch_next) return true;
    unsigned pick[T64_MOE_MAX_TOPK]; t64_moe_route_topk(m,l,m->previous_hidden[l],pick);
    for(unsigned k=0;k<m->top_k;k++) {
        m->route_next[l][k]=pick[k];
        for(unsigned j=0;j<m->top_k;j++) if(m->loaded[l][j]&&m->loaded_expert[l][j]==pick[k]) { m->reuse_saved++; m->prefetched_reuse_saved++; break; }
    }
    for(unsigned k=0;k<m->top_k;k++) m->loaded[l][k]=false;
    for(unsigned k=0;k<m->top_k;k++) if(!issue_expert(m,l,k,pick[k])) return false;
    m->routes_from_first=false; m->next_routes_ready=true; return true;
}
