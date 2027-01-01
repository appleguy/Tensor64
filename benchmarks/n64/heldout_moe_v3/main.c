#include "e2e_core.h"
#include "moe_contract.h"
#include <libdragon.h>
#include "../common/t64_pwd0.h"
#include <libcart/cart.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../hardware_telemetry.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "../sd_probe_geometry.h"
#include "heldout_expected.h"
#include "../kernels/t64_kernels.h"

#ifndef T64_MOE_REPS
#define T64_MOE_REPS 3
#endif
#ifndef T64_MOE_PROMPTS
#define T64_MOE_PROMPTS 5
#endif
#ifndef T64_MOE_GEN
#define T64_MOE_GEN 6
#endif
enum { MAX_GEN=16 };

DEFINE_RSP_UCODE(rsp_scaled_i4);
DEFINE_RSP_UCODE(rsp_attention_kv);
enum { DOT_BYTES=65536, GUARD_BYTES=64,
       SD_LBA_MIN=8192, SD_LBA_MAX=524288, SD_LBA_SPAN=SD_LBA_MAX-SD_LBA_MIN+1,
       SD_GEOMETRY_LAST=SD_LBA_MAX+256 };
#undef PI_STATUS
#define PI_STATUS (*(volatile uint32_t*)0xa4600010u)
#define PI_LAT (*(volatile uint32_t*)0xa4600014u)
#define PI_PWD (*(volatile uint32_t*)0xa4600018u)
#define PI_PGS (*(volatile uint32_t*)0xa460001cu)
#define PI_RLS (*(volatile uint32_t*)0xa4600020u)
static uint32_t gemv_overlay,kv_overlay;
static e_state *state;
static uint8_t *guard_mem;
static uint16_t *raw;
static t64_moe_context moe;
static uint8_t *router_blob;
static unsigned heap_peak,rdram_peak,case_heap_peak,case_rdram_peak,heap_total;
static bool moe_case;
typedef struct { const char *name,*weights,*prefix; unsigned shared,top_k,f_e; bool moe,cheap; } case_cfg;
static const case_cfg CASES[4]={
    {"ctrl_resident","weights1024.bin","",1024,0,0,false,false},
    {"t2_moe8","weights512.bin","t2_",512,2,256,true,false},
    {"t2_moe8_cr","weights512.bin","t2_",512,2,256,true,true},
    {"x3w_moe8","weights256.bin","w_",256,1,768,true,false}};
static const char *cur_prefix="";
static unsigned slot_count,slot_size;
typedef struct {
    uint64_t total_ticks,stage_ticks[S_NSTAGE];
    uint64_t router_ticks,pi_bytes,pi_ticks,pi_wait_ticks,expert_fetches,reuse_saved;
    uint64_t fence_ticks,pi_fence_ticks,pre_cache_ticks,post_cache_ticks;
    uint64_t shared_norm,shared_quant,shared_gemv,shared_epilogue,shared_act;
    uint64_t expert_norm,expert_quant,expert_gemv,expert_epilogue,expert_act;
    uint32_t tokens,rdram_highwater,max_inflight;
} heldout_metrics;
static heldout_metrics metrics[3][4];
typedef struct { uint32_t fence,pi_fence,pre,post,router,fetches; uint8_t src,issues; } token_rec;
static token_rec toks[MAX_GEN];

static uint32_t ticks(void){return TICKS_READ();}
/* USB-only progress (debugf); never the SRAM telemetry, and never inside the timed decode window. */
static void moe_progress(unsigned c,unsigned rep,unsigned prompt,const char *phase,unsigned step){
    if(step)debugf("MOEP,case=%u,rep=%u,prompt=%u,phase=%s,step=%u,ticks=%u\n",c,rep,prompt,phase,step,(unsigned)TICKS_READ());
    else debugf("MOEP,case=%u,rep=%u,prompt=%u,phase=%s,ticks=%u\n",c,rep,prompt,phase,(unsigned)TICKS_READ());
}
static uint32_t tick_cb(void *p){(void)p;return ticks();}
static uint32_t phys24(const void *p){return PhysicalAddr(p)&0xffffffu;}
static void sample_heap(void){heap_stats_t s;sys_get_heap_stats(&s);unsigned a=(unsigned)get_memory_size()-(unsigned)s.total+(unsigned)s.used;if((unsigned)s.used>heap_peak)heap_peak=(unsigned)s.used;if((unsigned)s.used>case_heap_peak)case_heap_peak=(unsigned)s.used;if(a>rdram_peak)rdram_peak=a;if(a>case_rdram_peak)case_rdram_peak=a;heap_total=(unsigned)s.total;}
static inline void unpack_dots(const uint16_t *r,unsigned rows,int32_t *out){for(unsigned i=0;i<rows;i+=8){const uint16_t *d=r+(i/8)*16;for(unsigned k=0;k<8;k++)out[i+k]=(int32_t)(((uint32_t)d[8+k]<<16)|d[k]);}}
static bool guards_ok(void){const uint8_t *p=UncachedAddr(guard_mem);for(unsigned i=0;i<GUARD_BYTES;i++)if(p[i]!=0xa5||p[GUARD_BYTES+DOT_BYTES+i]!=0xa5)return false;return true;}
static bool rsp_gemv(void *ctx,const e_mat *m,const e_quant *q,int32_t *out){(void)ctx;if(m->rows%32||m->cols%64||m->rows*4u>DOT_BYTES)return false;data_cache_hit_writeback((void*)q->act,m->cols*2);data_cache_hit_writeback((void*)q->sums,m->cols/64*4);rspq_write(gemv_overlay,1,phys24(m->codes),phys24(q->act),phys24(raw),m->rows,phys24(m->scales),phys24(q->sums),m->cols/64,0);rspq_flush();rspq_wait();data_cache_hit_invalidate(raw,m->rows*4);unpack_dots(raw,m->rows,out);return true;}
static bool rsp_key(void *ctx,unsigned l,const int16_t *qc,int32_t *dots){(void)ctx;for(unsigned h=0;h<E_NH;h++)rspq_write(kv_overlay,0,phys24(state->kc[l][h/4]),phys24(qc+h*E_HD),phys24(raw+h*E_CTX*2),E_CTX);rspq_flush();rspq_wait();data_cache_hit_invalidate(raw,E_NH*E_CTX*4);for(unsigned h=0;h<E_NH;h++)unpack_dots(raw+h*E_CTX*2,E_CTX,dots+h*E_CTX);return true;}
static bool rsp_val(void *ctx,unsigned l,const int16_t *wc,int32_t *dots){(void)ctx;for(unsigned h=0;h<E_NH;h++)rspq_write(kv_overlay,1,phys24(state->vc[l][h/4]),phys24(wc+h*E_CTX),phys24(raw+h*E_HD*2),E_CTX);rspq_flush();rspq_wait();data_cache_hit_invalidate(raw,E_NH*E_HD*4);for(unsigned h=0;h<E_NH;h++)unpack_dots(raw+h*E_HD*2,E_HD,dots+h*E_HD);return true;}
static void rsp_sync(void *ctx,const void *p,size_t n){(void)ctx;data_cache_hit_writeback((void*)p,n);}
static e_backend backend={.ctx=NULL,.gemv=rsp_gemv,.key_dots=rsp_key,.value_dots=rsp_val,.sync_out=rsp_sync};

static bool load_asset(const char *name,void **out,size_t *n){uint32_t addr=dfs_rom_addr(name);int z=dfs_rom_size(name);if(!addr||z<=0)return false;size_t cap=((size_t)z+63)&~(size_t)63;void *p=memalign(64,cap);if(!p)return false;size_t done=0;while(done<(size_t)z){uint32_t a=addr+(uint32_t)done;size_t chunk=65536-(a&0xffffu);if(chunk>(size_t)z-done)chunk=(size_t)z-done;dma_read((uint8_t*)p+done,a,chunk);done+=chunk;}data_cache_hit_invalidate(p,cap);*out=p;*n=(size_t)z;return true;}
static bool sd_geometry_check(void){
    int cart_rc=cart_init();
    if(cart_rc!=0||cart_type!=CART_SC){t64_hwtelemetry_logf("ERROR,sd_cart_init,code=%d,cart_type=%d\n",cart_rc,cart_type);return false;}
    int sd_rc=cart_card_init();
    if(sd_rc!=0){t64_hwtelemetry_logf("ERROR,sd_card_init,code=%d\n",sd_rc);return false;}
    static uint8_t sector[512] __attribute__((aligned(16)));
    if(cart_card_rd_dram(sector,0,1u)!=0){t64_hwtelemetry_logf("ERROR,sd_geometry,lba0_read=1\n");return false;}
    t64_sd_geometry_t g;if(!t64_sd_geometry_from_sector0(sector,SD_LBA_MIN,SD_GEOMETRY_LAST,&g)){t64_hwtelemetry_logf("ERROR,sd_geometry,range_not_covered=1\n");return false;}
    t64_hwtelemetry_logf("T64BENCH,HELDOUT_SD_GEOMETRY,read_only=1,sector_bytes=512,lba_min=%u,lba_max=%u,layout=%u,partition_first=%u,partition_last=%u,declared_sectors=%u\n",(unsigned)SD_LBA_MIN,(unsigned)SD_LBA_MAX,(unsigned)g.layout,(unsigned)g.partition_first_lba,(unsigned)g.partition_last_lba,(unsigned)g.declared_sectors);return true;}

static void moe_issue(void *opaque,unsigned layer,unsigned expert,void *dst){(void)opaque;char name[32];snprintf(name,sizeof name,"%sl%u_e%02u.bin",cur_prefix,layer,expert);uint32_t addr=dfs_rom_addr(name);if(!addr)return;dma_read_async(dst,addr&0x1fffffffu,slot_size);}
static void moe_wait(void *opaque){(void)opaque;dma_wait();}
static void moe_pre_cache(void *opaque,void *slot,unsigned bytes){(void)opaque;data_cache_hit_writeback_invalidate(slot,bytes);}
static void moe_post_cache(void *opaque,void *slot,unsigned bytes){(void)opaque;data_cache_hit_invalidate(slot,bytes);}
static void idle(void){for(;;){sc64aux_poll();wait_ms(10);}}
static uint32_t read_be32(const uint8_t *p){return (uint32_t)p[0]<<24|(uint32_t)p[1]<<16|(uint32_t)p[2]<<8|p[3];}
static void free_slots(void){for(unsigned l=0;l<3;l++)for(unsigned k=0;k<T64_MOE_MAX_TOPK;k++){free(moe.slots[l][k]);moe.slots[l][k]=NULL;}slot_count=0;slot_size=0;}
static bool ensure_slots(unsigned top_k,unsigned bytes){
    if(slot_count==top_k&&slot_size==bytes)return true;
    free_slots();
    for(unsigned l=0;l<3;l++)for(unsigned k=0;k<top_k;k++){moe.slots[l][k]=memalign(64,bytes);if(!moe.slots[l][k]){free_slots();return false;}}
    slot_count=top_k;slot_size=bytes;return true;
}
static void emit_summary(unsigned c,unsigned rep){
    const heldout_metrics *m=&metrics[rep][c];char line[1700];
    unsigned denom=m->tokens?m->tokens:1;double ms=(double)m->total_ticks*1000.0/(double)TICKS_PER_SECOND/(double)denom;
    double pi_mbs=m->pi_ticks?(double)m->pi_bytes*(double)TICKS_PER_SECOND/((double)m->pi_ticks*1000000.0):0.0;
    int n=snprintf(line,sizeof line,"T64BENCH,HELDOUT_MOE_SUMMARY,case=%s,case_id=%u,rep=%u,tokens=%u,total_ticks=%llu,ms_per_token=%.6f,router_ticks=%llu,expert_fetches=%llu,pi_bytes=%llu,pi_ticks=%llu,pi_mb_s=%.6f,pi_wait_ticks=%llu,sd_reads=0,sd_ticks=0,sd_checksum=00000000,reuse_saved=%llu,rdram_highwater_bytes=%u,top_k=%u,slot_bytes=%u,max_dma_in_flight=%u,fence_ticks=%llu,pi_fence_ticks=%llu,pre_cache_ticks=%llu,post_cache_ticks=%llu",
        CASES[c].name,c,rep,(unsigned)m->tokens,(unsigned long long)m->total_ticks,ms,(unsigned long long)m->router_ticks,
        (unsigned long long)m->expert_fetches,(unsigned long long)m->pi_bytes,(unsigned long long)m->pi_ticks,pi_mbs,
        (unsigned long long)m->pi_wait_ticks,(unsigned long long)m->reuse_saved,(unsigned)m->rdram_highwater,
        CASES[c].top_k,CASES[c].moe?t64_moe_bank_bytes(CASES[c].f_e):0u,(unsigned)m->max_inflight,
        (unsigned long long)m->fence_ticks,(unsigned long long)m->pi_fence_ticks,(unsigned long long)m->pre_cache_ticks,(unsigned long long)m->post_cache_ticks);
    for(unsigned k=0;k<S_NSTAGE&&n>0&&(size_t)n<sizeof line;k++)n+=snprintf(line+n,sizeof line-(size_t)n,",%s=%llu",e_stage_names[k],(unsigned long long)m->stage_ticks[k]);
    const char *labels[]={"shared_norm","shared_quant","shared_gemv","shared_epilogue","shared_act","expert_norm","expert_quant","expert_gemv","expert_epilogue","expert_act"};
    const uint64_t values[]={m->shared_norm,m->shared_quant,m->shared_gemv,m->shared_epilogue,m->shared_act,m->expert_norm,m->expert_quant,m->expert_gemv,m->expert_epilogue,m->expert_act};
    for(unsigned k=0;k<10&&n>0&&(size_t)n<sizeof line;k++)n+=snprintf(line+n,sizeof line-(size_t)n,",%s=%llu",labels[k],(unsigned long long)values[k]);
    if(n>0&&(size_t)n+2<sizeof line){line[n++]='\n';line[n]='\0';t64_hwtelemetry_logf("%s",line);}
}

static int run_case(unsigned c,unsigned rep,unsigned prompt,const uint16_t *ids,unsigned prompt_tokens,unsigned gen){
    const case_cfg *cc=&CASES[c];
    case_heap_peak=0;case_rdram_peak=0;
    void *blob=NULL;size_t blob_n=0;if(!load_asset(cc->weights,&blob,&blob_n))return -1;
    e_model *model=memalign(64,sizeof(*model));if(!model||!e_model_load_width(model,blob,blob_n,cc->shared))return -2;
    sample_heap();state->clock=ticks;e_state_reset(state);state->clock=ticks;
    if(moe_case){
        /* Cheap cache maintenance: one writeback+invalidate of every slot here (allocation time, outside the timed window); none per fetch. */
        if(cc->cheap)for(unsigned l=0;l<3;l++)for(unsigned k=0;k<cc->top_k;k++)data_cache_hit_writeback_invalidate(moe.slots[l][k],slot_size);
        t64_moe_reset(&moe);moe.decode_active=false;moe.prefetch_next=false;backend.extension_ctx=&moe;backend.ffn_override=t64_moe_ffn_override;backend.after_layer=t64_moe_after_layer;
    }
    else {backend.extension_ctx=NULL;backend.ffn_override=NULL;backend.after_layer=NULL;}
    for(unsigned i=0;i+1<prompt_tokens;i++){
        if(moe_case)t64_moe_set_prefetch_next(&moe,(i+2==prompt_tokens));
        if(e_step(model,state,&backend,ids[i],false)<0)return -3;
        if(moe_case)t64_moe_set_prefetch_next(&moe,false);
        if((i+1)%32==0)moe_progress(c,rep,prompt,"prefill",i+1);
        sc64aux_poll();
    }
    state->clock=ticks;memset(state->ticks,0,sizeof state->ticks);unsigned token=ids[prompt_tokens-1];
    heldout_metrics *sum=&metrics[rep][c];
    for(unsigned j=0;j<gen;j++){
        uint32_t input=token,end=0;uint64_t pi_bytes=0,pi_ticks=0,wait_ticks=0,router_ticks=0,fetches=0,reuse=0;
        uint32_t route[2][3]={{0,0,0},{0,0,0}};uint64_t detail[10]={0};
        uint64_t k_fence=moe.cum_fence_ticks,k_pif=moe.cum_pi_fence_ticks,k_pre=moe.cum_pre_cache_ticks,k_post=moe.cum_post_cache_ticks,k_router=moe.cum_router_ticks,k_fetch=moe.cum_fetches;
        uint32_t start=ticks();
        if(moe_case){
            if(moe.dma_pending&&!t64_moe_finish_pending(&moe,&moe.io))return -4;
            t64_moe_begin_token(&moe);if(!moe.decode_active)return -6;t64_moe_set_prefetch_next(&moe,j+1<gen);
            pi_bytes=moe.current_token_pi_bytes;fetches=moe.current_token_fetches;router_ticks=moe.current_token_router_ticks;
            wait_ticks=moe.current_token_wait_ticks;reuse=moe.current_token_reuse_saved;pi_ticks=moe.current_token_pi_ticks;
            uint64_t sh_norm0=moe.shared_norm_ticks,sh_q0=moe.shared_quant_ticks,sh_g0=moe.shared_gemv_ticks,sh_e0=moe.shared_epilogue_ticks,sh_a0=moe.shared_act_ticks;
            uint64_t ex_norm0=moe.expert_norm_ticks,ex_q0=moe.expert_quant_ticks,ex_g0=moe.expert_gemv_ticks,ex_e0=moe.expert_epilogue_ticks,ex_a0=moe.expert_act_ticks;
            int id=e_step(model,state,&backend,token,true);end=ticks();t64_moe_set_prefetch_next(&moe,false);if(id<0)return -7;
            toks[j]=(token_rec){(uint32_t)(moe.cum_fence_ticks-k_fence),(uint32_t)(moe.cum_pi_fence_ticks-k_pif),(uint32_t)(moe.cum_pre_cache_ticks-k_pre),(uint32_t)(moe.cum_post_cache_ticks-k_post),(uint32_t)(moe.cum_router_ticks-k_router),(uint32_t)(moe.cum_fetches-k_fetch),(uint8_t)(moe.current_from_first?1:0),(uint8_t)(j+1<gen)};
            sum->fence_ticks+=toks[j].fence;sum->pi_fence_ticks+=toks[j].pi_fence;sum->pre_cache_ticks+=toks[j].pre;sum->post_cache_ticks+=toks[j].post;
            for(unsigned l=0;l<3;l++)for(unsigned k=0;k<cc->top_k;k++)route[k][l]=moe.route_cur[l][k];
            detail[0]=moe.shared_norm_ticks-sh_norm0;detail[1]=moe.shared_quant_ticks-sh_q0;detail[2]=moe.shared_gemv_ticks-sh_g0;detail[3]=moe.shared_epilogue_ticks-sh_e0;detail[4]=moe.shared_act_ticks-sh_a0;
            detail[5]=moe.expert_norm_ticks-ex_norm0;detail[6]=moe.expert_quant_ticks-ex_q0;detail[7]=moe.expert_gemv_ticks-ex_g0;detail[8]=moe.expert_epilogue_ticks-ex_e0;detail[9]=moe.expert_act_ticks-ex_a0;
            uint32_t vc=e_crc32_be_floats(state->x,E_D),lc=e_crc32_be_floats(state->logits,E_VOCAB);
            if(id!=(int)heldout_expected[c][rep][prompt][j].id||vc!=heldout_expected[c][rep][prompt][j].vector_crc||lc!=heldout_expected[c][rep][prompt][j].logit_crc){t64_hwtelemetry_logf("ERROR,oracle_mismatch,case=%u,rep=%u,prompt=%u,gen=%u\n",c,rep,prompt,j);return -10;}
            t64_hwtelemetry_logf("T64BENCH,HM_ORACLE,%u,%u,%u,%u,%u,%u,%08x,%08x,%u,%u,%u,%u,%u,%u,%u\n",rep,prompt,c,j,(unsigned)input,(unsigned)id,(unsigned)vc,(unsigned)lc,route[0][0],route[0][1],route[0][2],route[1][0],route[1][1],route[1][2],(unsigned)reuse);
            token=(unsigned)id;
        }else{
            int id=e_step(model,state,&backend,token,true);end=ticks();if(id<0)return -8;
            uint32_t vc=e_crc32_be_floats(state->x,E_D),lc=e_crc32_be_floats(state->logits,E_VOCAB);
            if(id!=(int)heldout_expected[c][rep][prompt][j].id||vc!=heldout_expected[c][rep][prompt][j].vector_crc||lc!=heldout_expected[c][rep][prompt][j].logit_crc){t64_hwtelemetry_logf("ERROR,oracle_mismatch,case=%u,rep=%u,prompt=%u,gen=%u\n",c,rep,prompt,j);return -11;}
            t64_hwtelemetry_logf("T64BENCH,HM_ORACLE,%u,%u,%u,%u,%u,%u,%08x,%08x,0,0,0,0,0,0,0\n",rep,prompt,c,j,(unsigned)input,(unsigned)id,(unsigned)vc,(unsigned)lc);token=(unsigned)id;
        }
        uint32_t elapsed=(uint32_t)(end-start);sum->total_ticks+=elapsed;sum->tokens++;for(unsigned k=0;k<S_NSTAGE;k++)sum->stage_ticks[k]+=state->ticks[k];
        sum->router_ticks+=router_ticks;sum->expert_fetches+=fetches;sum->pi_bytes+=pi_bytes;sum->pi_ticks+=pi_ticks;sum->pi_wait_ticks+=wait_ticks;sum->reuse_saved+=reuse;
        sum->shared_norm+=detail[0];sum->shared_quant+=detail[1];sum->shared_gemv+=detail[2];sum->shared_epilogue+=detail[3];sum->shared_act+=detail[4];
        sum->expert_norm+=detail[5];sum->expert_quant+=detail[6];sum->expert_gemv+=detail[7];sum->expert_epilogue+=detail[8];sum->expert_act+=detail[9];
        memset(state->ticks,0,sizeof state->ticks);sc64aux_poll();if(sc64aux_halted())return -9;
    }
    /* Per-token instrumentation was buffered in RAM; print it now, after every timed window of this case/prompt. */
    if(moe_case){
        for(unsigned j=0;j<gen;j++)t64_hwtelemetry_logf("T64BENCH,HM_TOKEN,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u\n",rep,prompt,c,j,(unsigned)toks[j].src,(unsigned)toks[j].issues,(unsigned)toks[j].fence,(unsigned)toks[j].pi_fence,(unsigned)toks[j].pre,(unsigned)toks[j].post,(unsigned)toks[j].router,(unsigned)toks[j].fetches);
        if(moe.max_inflight>sum->max_inflight)sum->max_inflight=moe.max_inflight;
    }
    free(blob);free(model);sample_heap();if(case_rdram_peak>sum->rdram_highwater)sum->rdram_highwater=case_rdram_peak;return 0;
}

int main(void){
    t64_crash_recovery_install();
    debug_init_usblog();sc64aux_init(NULL);t64_hwtelemetry_init();
    t64_hwtelemetry_logf("META,schema=heldout_moe_v3\n");
    t64_hwtelemetry_logf("T64BENCH,START,rdram_bytes=%u,ticks_per_sec=%u\n",(unsigned)get_memory_size(),(unsigned)TICKS_PER_SECOND);
    if(get_memory_size()!=8388608){t64_hwtelemetry_logf("ERROR,rdram_size\n");goto failed;}
    if(dfs_init(DFS_DEFAULT_LOCATION)!=DFS_ESUCCESS){t64_hwtelemetry_logf("ERROR,dfs_init\n");goto failed;}
    void *prompt_blob=NULL;size_t prompt_bytes=0;if(!load_asset("prompts.bin",&prompt_blob,&prompt_bytes)||prompt_bytes<16||memcmp(prompt_blob,"T64PRM01",8)){t64_hwtelemetry_logf("ERROR,prompts_asset\n");goto failed;}
    unsigned prompt_count=read_be32((uint8_t*)prompt_blob+8),gen=read_be32((uint8_t*)prompt_blob+12);if(!prompt_count||gen!=T64_MOE_GEN||gen>MAX_GEN||prompt_count<T64_MOE_PROMPTS){t64_hwtelemetry_logf("ERROR,prompts_header,count=%u,gen=%u\n",prompt_count,gen);goto failed;}
    state=memalign(64,sizeof(*state));guard_mem=memalign(64,DOT_BYTES+2*GUARD_BYTES);
    if(!state||!guard_mem){t64_hwtelemetry_logf("ERROR,state_alloc\n");goto failed;}
    memset(guard_mem,0xa5,DOT_BYTES+2*GUARD_BYTES);data_cache_hit_writeback_invalidate(guard_mem,DOT_BYTES+2*GUARD_BYTES);raw=(uint16_t*)(guard_mem+GUARD_BYTES);
    rspq_init();gemv_overlay=rspq_overlay_register(&rsp_scaled_i4);kv_overlay=rspq_overlay_register(&rsp_attention_kv);
    if(!load_asset("router.bin",(void**)&router_blob,&prompt_bytes)||prompt_bytes!=3*T64_MOE_EXPERTS*E_D){t64_hwtelemetry_logf("ERROR,router_asset\n");goto failed;}
    for(unsigned f=0;f<2;f++)for(unsigned l=0;l<3;l++)for(unsigned e=0;e<T64_MOE_EXPERTS;e++){char n[32];snprintf(n,sizeof n,"%sl%u_e%02u.bin",f?"w_":"t2_",l,e);if(!dfs_rom_addr(n)||dfs_rom_size(n)!=(int)t64_moe_bank_bytes(f?768:256)){t64_hwtelemetry_logf("ERROR,bank_asset,name=%s\n",n);goto failed;}}
    dma_wait();if(!t64_pwd0_arm()){t64_hwtelemetry_logf("ERROR,pi_pwd0_arm\n");goto failed;}PI_LAT=40;PI_PWD=0;PI_PGS=15;PI_RLS=0;if(PI_LAT!=40||PI_PWD!=0||PI_PGS!=15||PI_RLS!=0){t64_hwtelemetry_logf("ERROR,pi_dom1_readback\n");goto failed;}
    t64_hwtelemetry_logf("T64BENCH,PI_DOM1,lat=%u,pwd=%u,pgs=%u,rls=%u,status=%u\n",(unsigned)PI_LAT,(unsigned)PI_PWD,(unsigned)PI_PGS,(unsigned)PI_RLS,(unsigned)PI_STATUS);
    /* boot-time SD init and read-only geometry check, as v2.3 (no SD reads in the decode cases of v3) */
    if(!sd_geometry_check())goto failed;
    for(unsigned rep=0;rep<T64_MOE_REPS;rep++)for(unsigned p=0;p<T64_MOE_PROMPTS;p++){
        uint8_t *cur=(uint8_t*)prompt_blob+16;for(unsigned x=0;x<p;x++){unsigned len=read_be32(cur);cur+=4+((len*2+3)&~3u);}unsigned len=read_be32(cur);if(len!=T64_MOE_PROMPT_LEN){t64_hwtelemetry_logf("ERROR,prompt_length\n");goto failed;}uint16_t *ids=memalign(16,len*2);if(!ids){t64_hwtelemetry_logf("ERROR,ids_alloc\n");goto failed;}for(unsigned i=0;i<len;i++)ids[i]=(uint16_t)(((unsigned)cur[4+2*i]<<8)|cur[5+2*i]);
        for(unsigned c=0;c<4;c++){
            const case_cfg *cc=&CASES[c];moe_case=cc->moe;backend.extension_ctx=NULL;backend.ffn_override=NULL;backend.after_layer=NULL;
            if(moe_case){
                if(!ensure_slots(cc->top_k,t64_moe_bank_bytes(cc->f_e))){t64_hwtelemetry_logf("ERROR,slot_alloc,case=%u\n",c);goto failed;}
                cur_prefix=cc->prefix;
                moe.experts=T64_MOE_EXPERTS;moe.top_k=cc->top_k;moe.f_e=cc->f_e;moe.slot_bytes=slot_size;moe.router=router_blob;
                moe.io=(t64_moe_io){moe_issue,moe_wait,cc->cheap?NULL:moe_pre_cache,cc->cheap?NULL:moe_post_cache,tick_cb,&moe};
                t64_moe_reset(&moe);sample_heap();
            }else free_slots();
            moe_progress(c,rep,p,"start",0);
            int rc=run_case(c,rep,p,ids,len,gen);
            if(rc!=0){t64_hwtelemetry_logf("ERROR,run_case,case=%u,rep=%u,prompt=%u,rc=%d\n",c,rep,p,rc);goto failed;}
            moe_progress(c,rep,p,"end",0);
        }
        free(ids);sc64aux_poll();if(sc64aux_halted())goto failed;
    }
    for(unsigned rep=0;rep<T64_MOE_REPS;rep++)for(unsigned c=0;c<4;c++)emit_summary(c,rep);
    dma_wait();
    sample_heap();t64_hwtelemetry_logf("T64BENCH,HELDOUT_HEAP,rdram_accounted_highwater_bytes=%u,heap_peak_used_bytes=%u,heap_total_bytes=%u\n",rdram_peak,heap_peak,heap_total);
    t64_hwtelemetry_logf("T64BENCH,HELDOUT_MOE_DONE,guard=%u,sd_case=0\n",(unsigned)guards_ok());
    if(!guards_ok())goto failed;
    t64_hwtelemetry_logf("STATUS,heldout_moe_v3,passed\n");t64_hwtelemetry_flush(true);idle();
failed:
    t64_hwtelemetry_logf("STATUS,heldout_moe_v3,failed\n");t64_hwtelemetry_flush(true);idle();return 1;
}
