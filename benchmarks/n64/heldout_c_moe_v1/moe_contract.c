#include "moe_contract.h"
#include <math.h>
#include <string.h>
#include "../kernels/t64_kernels.h"

enum { WG=4, WU=5, WD=6, MAT_BYTES=139264 };

uint32_t t64_moe_crc32(uint32_t crc, const void *data, size_t bytes) {
    const uint8_t *p=(const uint8_t *)data; crc=~crc;
    while(bytes--) { crc^=*p++; for(unsigned k=0;k<8;k++) crc=(crc>>1)^(0xedb88320u&-(crc&1u)); }
    return ~crc;
}

void t64_moe_reset(t64_moe_context *m) {
    unsigned experts=m->experts, slot_bytes=m->slot_bytes;
    uint8_t *slots[3]={m->slots[0],m->slots[1],m->slots[2]};
    const uint8_t *router=m->router,*all=m->all_banks;
    uint32_t addresses[3][T64_MOE_MAX_EXPERTS]; memcpy(addresses,m->rom_addr,sizeof addresses);
    t64_moe_io io=m->io;
    memset(m,0,sizeof(*m)); m->experts=experts; m->slot_bytes=slot_bytes;
    memcpy(m->slots,slots,sizeof slots); m->router=router; m->all_banks=all;
    memcpy(m->rom_addr,addresses,sizeof addresses); m->io=io; m->dma_layer=-1;
}

static uint32_t now(t64_moe_context *m) { return m->io.clock?m->io.clock(m->io.opaque):0; }

bool t64_moe_finish_pending(t64_moe_context *m,const t64_moe_io *io) {
    if(!m->dma_pending) return true;
    uint32_t start=io&&io->clock?io->clock(io->opaque):0;
    if(io&&io->wait) io->wait(io->opaque);
    uint32_t end=io&&io->clock?io->clock(io->opaque):start;
    uint32_t waited=(uint32_t)(end-start), transfer=(uint32_t)(end-m->dma_start_tick);
    m->dma_wait_ticks+=waited; m->prefetched_wait_ticks+=waited; m->prefetched_pi_ticks+=transfer;
    if(m->dma_layer<0||m->dma_layer>=3) return false;
    m->loaded[m->dma_layer]=true; m->loaded_expert[m->dma_layer]=m->dma_expert;
    m->dma_pending=false; m->dma_layer=-1; return true;
}

static unsigned route_pick(t64_moe_context *m,unsigned l) {
    const int8_t *w=(const int8_t *)(m->router+l*m->experts*E_D);
    const float *h=m->previous_hidden[l]; unsigned best=0; float best_score=-INFINITY;
    uint32_t t0=now(m);
    for(unsigned e=0;e<m->experts;e++) {
        float sum=0.0f; const int8_t *row=w+e*E_D;
        for(unsigned d=0;d<E_D;d++) sum+=(float)row[d]*h[d];
        m->router_scores[e]=sum;
        if(sum>best_score) { best_score=sum; best=e; }
    }
    uint32_t dt=(uint32_t)(now(m)-t0); m->router_ticks+=dt; m->prefetched_router_ticks+=dt; return best;
}

static bool issue_expert(t64_moe_context *m,unsigned l,unsigned e) {
    if(m->dma_pending && !t64_moe_finish_pending(m,&m->io)) return false;
    if(!m->io.issue) return false;
    m->dma_start_tick=now(m); m->io.issue(m->io.opaque,l,e,m->slots[l]);
    m->dma_pending=true; m->dma_layer=(int)l; m->dma_expert=e;
    m->pi_bytes+=m->slot_bytes; m->pi_fetches++;
    m->prefetched_bytes+=m->slot_bytes; m->prefetched_fetches++; return true;
}

bool t64_moe_prepare_first_token(t64_moe_context *m,const e_model *model,const t64_moe_io *io) {
    (void)model; if(!m||!io||!m->experts||!m->router) return false;
    m->io=*io; m->decode_active=true; m->next_routes_ready=false;
    for(unsigned l=0;l<3;l++) {
        if(!m->have_hidden[l]) return false;
        unsigned e=route_pick(m,l); m->route_cur[l]=e;
        if(m->loaded[l]&&m->loaded_expert[l]==e) continue;
        if(!issue_expert(m,l,e)||!t64_moe_finish_pending(m,&m->io)) return false;
    }
    m->next_routes_ready=true; return true;
}

void t64_moe_begin_token(t64_moe_context *m) {
    if(!m->next_routes_ready) return;
    for(unsigned l=0;l<3;l++) m->route_cur[l]=m->route_next[l];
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
                      uint64_t *quant_t,uint64_t *gemv_t,uint64_t *epi_t,
                      uint64_t *overall) {
    (void)overall; uint32_t t=ticks(s);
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

static bool expert_cpu_gemv(const e_mat *m,const e_quant *q,int32_t *out) {
    t64_mat a={m->rows,m->cols,m->codes,m->scales};
    t64_quant tq={(int16_t *)q->act,(int32_t *)q->sums,q->scale,m->cols};
    return t64_gemv_i4_q6(&a,&tq,out);
}

static e_mat expert_mat(const uint8_t *bank,unsigned which) {
    unsigned off=0; e_mat m={0};
    for(unsigned i=0;i<=which;i++) {
        unsigned rows=i<2?512:512,cols=i<2?512:512;
        e_mat cur={rows,cols,bank+off,bank+off+rows*cols/2};
        if(i==which) m=cur;
        off+=rows*cols/2+rows*cols/64*2;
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
        if(!m->loaded[l]||m->loaded_expert[l]!=m->route_cur[l]) return -1;
    }
    const e_mat *sw=&model->w[l][WG],*su=&model->w[l][WU],*sd=&model->w[l][WD];
    e_mat ew=expert_mat(m->slots[l],0),eu=expert_mat(m->slots[l],1),ed=expert_mat(m->slots[l],2);
    uint32_t total=ticks(s),t=ticks(s);
    t64_quant tq={s->quant.act,s->quant.sums,0.0f,E_D};
    bool ok=t64_norm_quant(s->x,model->ffn_norm[l],E_D,&tq,s->n);
    s->quant.scale=tq.scale; if(!ok)return -1;
    stage_add(s,S_NORM,t,&m->shared_norm_ticks); t=ticks(s);
    uint32_t sh0=total;
    if(!be->gemv(be->ctx?be->ctx:s,sw,&s->quant,s->q6))return -1;
    stage_add(s,S_GEMV,t,&m->shared_gemv_ticks); t=ticks(s);
    t=ticks(s); for(unsigned i=0;i<512;i++)s->gate[i]=(float)s->q6[i]*(s->quant.scale/64.0f);
    stage_add(s,S_EPI,t,&m->shared_epilogue_ticks);
    for(unsigned i=512;i<E_F;i++)s->gate[i]=0;
    /* The same normalized input feeds a separate up GEMV. */
    t=ticks(s); if(!be->gemv(be->ctx?be->ctx:s,su,&s->quant,s->q6))return -1;
    stage_add(s,S_GEMV,t,&m->shared_gemv_ticks); t=ticks(s);
    t=ticks(s); for(unsigned i=0;i<512;i++)s->up[i]=(float)s->q6[i]*(s->quant.scale/64.0f);
    stage_add(s,S_EPI,t,&m->shared_epilogue_ticks);
    for(unsigned i=512;i<E_F;i++)s->up[i]=0;
    t=ticks(s); t64_swiglu(s->gate,s->up,512,s->ff); stage_add(s,S_ACT,t,&m->shared_act_ticks);
    if(!do_linear(s,be,sd,s->ff,s->down,&m->shared_quant_ticks,&m->shared_gemv_ticks,&m->shared_epilogue_ticks,&m->shared_ticks))return -1;
    memcpy(m->shared_down,s->down,sizeof m->shared_down);
    m->shared_ticks+=(uint32_t)(ticks(s)-sh0);

    uint32_t ex0=ticks(s); t=ticks(s);
    t64_quant exq={s->quant.act,s->quant.sums,s->quant.scale,E_D};
    if(!t64_quantize_act(s->n,E_D,&exq))return -1;
    s->quant.scale=exq.scale;
    stage_add(s,S_QUANT,t,&m->expert_quant_ticks); t=ticks(s);
    if(!expert_cpu_gemv(&ew,&s->quant,s->q6))return -1;
    stage_add(s,S_GEMV,t,&m->expert_gemv_ticks); t=ticks(s);
    t=ticks(s); for(unsigned i=0;i<512;i++)s->gate[i]=(float)s->q6[i]*(s->quant.scale/64.0f);
    stage_add(s,S_EPI,t,&m->expert_epilogue_ticks);
    t=ticks(s); if(!expert_cpu_gemv(&eu,&s->quant,s->q6))return -1;
    stage_add(s,S_GEMV,t,&m->expert_gemv_ticks); t=ticks(s);
    t=ticks(s); for(unsigned i=0;i<512;i++)s->up[i]=(float)s->q6[i]*(s->quant.scale/64.0f);
    stage_add(s,S_EPI,t,&m->expert_epilogue_ticks);
    t=ticks(s); t64_swiglu(s->gate,s->up,512,s->ff); stage_add(s,S_ACT,t,&m->expert_act_ticks);
    if(!do_linear(s,be,&ed,s->ff,s->down,&m->expert_quant_ticks,&m->expert_gemv_ticks,&m->expert_epilogue_ticks,&m->expert_ticks))return -1;
    t=ticks(s); for(unsigned i=0;i<E_D;i++)s->x[i]=s->x[i]+m->shared_down[i]+s->down[i];
    stage_add(s,S_ACT,t,&m->expert_act_ticks);
    m->expert_ticks+=(uint32_t)(ticks(s)-ex0);
    return 1;
}

bool t64_moe_after_layer(void *opaque,const e_model *model,e_state *s,unsigned l,unsigned loop) {
    (void)model; t64_moe_context *m=(t64_moe_context *)opaque;
    if(!m||l>=3||loop+1!=E_LOOPS) return true;
    memcpy(m->previous_hidden[l],s->x,sizeof m->previous_hidden[l]); m->have_hidden[l]=true;
    if(!m->prefetch_next) return true;
    unsigned e=route_pick(m,l);
    m->route_next[l]=e;
    if(m->loaded[l]&&m->route_cur[l]==e) { m->reuse_saved++; m->prefetched_reuse_saved++; }
    m->loaded[l]=false;
    if(!issue_expert(m,l,e)) return false;
    m->next_routes_ready=true; return true;
}
