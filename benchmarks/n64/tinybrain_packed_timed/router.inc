#else
#include <rsp.h>
static bool compact=false,irq_saved,irq_enabled;
static unsigned used,boot_tuple,pack_ticks;
static _Alignas(64) uint8_t matrix_le[24*768*4],packet[CAP];
static struct tb_pk_router packed_matrix;
static struct tb_pk_input gate_vector;
static float gate_x[768],activation[768],rt_expected[24],scores[24],out[64];
static struct {
    unsigned route,project,end,score_hash,out_hash,top;
    unsigned prep,load,stage,launch,wait,ret,finish;
} runs[TIMED_CASES];
/* CLOCKS */
/* READER */
/* GATE */
static void emit(void)
{
    debugf("TBPT,PACK,count=%u,source=%u,packed=%u\n",pack_ticks,(unsigned)sizeof matrix_le,(unsigned)sizeof packed_matrix);
    for (unsigned k=0;k<used;++k) {
        debugf("TBPT,RUN,k=%u,rsp=%u,route=%u,project=%u,end=%u,s=0x%08x,y=0x%08x,top=0x%08x\n",
               k,k==1||k==2,runs[k].route,runs[k].project,runs[k].end,
               runs[k].score_hash,runs[k].out_hash,runs[k].top);
        debugf("TBPT,SP,k=%u,prep=%u,load=%u,stage=%u,launch=%u,wait=%u,ret=%u,finish=%u\n",
               k,runs[k].prep,runs[k].load,runs[k].stage,runs[k].launch,
               runs[k].wait,runs[k].ret,runs[k].finish);
    }
}
/* FINISH */
static void setup(void)
{
    memcpy(packet,produce(0),28416);
    data_cache_hit_writeback(packet,28416);
    reference(descriptor(0));
    memcpy(gate_x,inputs,sizeof gate_x);
    if (!tb_pk_prepare(&gate_vector,TB_PK_Q4,gate_x,768)) finish_guest(1);
    /* Dyadic operands with exact FP32 partial sums. No route quality inference. */
    uint32_t seed=137;
    for (unsigned i=0;i<768;++i) {
        seed=seed*1664525u+1013904223u;
        activation[i]=((int)(seed>>26)-32)*0x1p-5f;
    }
    for (unsigned r=0;r<24;++r) {
        int sum=0;
        for (unsigned i=0;i<768;++i) {
            seed=seed*1664525u+1013904223u;
            int w=(int)(seed>>26)-32;
            sum+=w*(int)(activation[i]*32);
            uint32_t u=bits(w*0x1p-9f);
            for (unsigned j=0;j<4;++j) matrix_le[4*(r*768+i)+j]=(uint8_t)(u>>(8*j));
        }
        rt_expected[r]=sum*0x1p-14f;
    }
    unsigned begin=tbpt_count();
    if (!tb_pk_router_pack(&packed_matrix,matrix_le)) finish_guest(1);
    pack_ticks=tbpt_count()-begin;
}
static void trial(unsigned k)
{
    unsigned epoch=sc64aux_pi_reset_count();
    if (sp.loaded || (*PI_STATUS&7u) || timing_tuple()!=boot_tuple ||
        !tb_pk_project(&sp,&gate_vector,packet,28416,64,out) || !sp.loaded) finish_guest(1);
    for (unsigned i=0;i<64;++i) if (bits(out[i])!=bits(expected[i])) finish_guest(1);
    unsigned prior=sp.loaded;
    bool rsp=k==1||k==2;
    memset(scores,0xa5,sizeof scores);
    memset(out,0xa5,sizeof out);
    unsigned begin=tbpt_count();
    if (rsp) {
        if (tb_pk_router_scores(&sp,&packed_matrix,activation,scores)!=TB_PK_RT_OK ||
            !sp.loaded || prior==sp.loaded) finish_guest(1);
    } else tb_pk_router_cpu(matrix_le,activation,scores);
    runs[k].route=tbpt_count()-begin;
    if (!tb_pk_project(&sp,&gate_vector,packet,28416,64,out) || sp.loaded!=prior) finish_guest(1);
    runs[k].project=tbpt_count()-begin;
    if (!tb_pk_drain(&sp)) finish_guest(1);
    runs[k].end=tbpt_count()-begin;
    if (sp.loaded || sp.failed || (*PI_STATUS&7u) || timing_tuple()!=boot_tuple ||
        sc64aux_pi_reset_count()!=epoch) finish_guest(1);
    if (rsp) {
        const struct tb_pk_rt_stamps t=tb_pk_rt_times;
        runs[k].prep=t.prepared-t.start;
        runs[k].load=t.loaded-t.prepared;
        runs[k].stage=t.staged-t.loaded;
        runs[k].launch=t.launched-t.staged;
        runs[k].wait=t.halted-t.launched;
        runs[k].ret=t.returned-t.halted;
        runs[k].finish=t.end-t.returned;
    }
    for (unsigned i=0;i<64;++i) {
        if (bits(out[i])!=bits(expected[i])) finish_guest(1);
        runs[k].out_hash=runs[k].out_hash*33u+bits(out[i]);
    }
    unsigned seen=0;
    for (unsigned i=0;i<24;++i) {
        if (bits(scores[i])!=bits(rt_expected[i])) finish_guest(1);
        runs[k].score_hash=runs[k].score_hash*33u+bits(scores[i]);
    }
    for (unsigned r=0;r<4;++r) {
        unsigned best=24;
        for (unsigned i=0;i<24;++i)
            if (!(seen&(1u<<i)) && (best==24 || scores[i]>scores[best])) best=i;
        seen|=1u<<best;
        runs[k].top=runs[k].top*256u+best;
    }
    ++used;
}
/* MAIN */
#endif
