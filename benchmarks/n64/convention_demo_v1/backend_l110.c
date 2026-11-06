/* Reuse the G1 L110 RSP adapter source without editing it. The benchmark main
 * is discarded by --gc-sections; e2e_core.o and both RSP objects are linked
 * directly from the pinned T-68 build. */
#define main demo_legacy_benchmark_main
#include "../e2e_decoder_v1/main.c"
#undef main
#include "demo.h"
#include "tokenizer.h"
static e_model *demo_model;
static unsigned input_ids[E_CTX],input_count,input_at,next_input;
static bool runtime_ready,runtime_attempted,output_started;
static bool missing_row;
static e_backend live_backend;
volatile uint32_t demo_commits[256]; /* Ares observation: committed IDs only */
volatile uint32_t demo_commits_n;
static void menu_cart_read(void *ctx,void *dst,uint32_t address,size_t bytes) {
    if(engram_map_lookup(address)==address) {
        missing_row=true; memset(dst,0,bytes); return;
    }
    n64_cart_read(ctx,dst,address,bytes);
}
static bool runtime_init(void) {
    if(runtime_ready) return true;
    if(runtime_attempted) return false;
    runtime_attempted=true;
    if(dfs_init(DFS_DEFAULT_LOCATION)!=DFS_ESUCCESS) return false;
    void *blob=0; size_t bytes=0;
    if(!load_asset("weights.bin",&blob,&bytes)) return false;
    demo_model=memalign(64,sizeof(*demo_model)); g_state=memalign(64,sizeof(*g_state));
    guard_mem=memalign(64,DOT_BYTES+2*GUARD_BYTES);
    if(!demo_model||!g_state||!guard_mem||!e_model_load(demo_model,blob,bytes)) return false;
    memset(g_state,0,sizeof(*g_state));
    if(demo_model->is_v2) {
        engram_map_init(0x10800000);
        if(!g_engram_map_count) return false;
        e_model_set_engram_tables(demo_model,NULL,0x10800000);
    }
    live_backend=rsp_backend; live_backend.cart_read=menu_cart_read;
    memset(guard_mem,0xa5,DOT_BYTES+2*GUARD_BYTES);
    data_cache_hit_writeback_invalidate(guard_mem,DOT_BYTES+2*GUARD_BYTES);
    raw=(uint16_t *)(guard_mem+GUARD_BYTES);
    rspq_init(); scaled_overlay=rspq_overlay_register(&rsp_scaled_i4); kv_overlay=rspq_overlay_register(&rsp_attention_kv);
    runtime_ready=true; return true;
}
static bool live_begin(const uint8_t *s,size_t n,unsigned cap) {
    if(!runtime_init()) return false;
    input_count=demo_tokenize(s,n,input_ids,E_CTX);
    if(!input_count||input_count+cap>E_CTX) return false;
    e_state_reset(g_state); input_at=0; output_started=false; missing_row=false;
    data_cache_hit_writeback(g_state->kc,sizeof g_state->kc);
    data_cache_hit_writeback(g_state->vc,sizeof g_state->vc);
    demo_commits_n=0; data_cache_hit_writeback((void *)&demo_commits_n,4);
    return true;
}
static int live_next(unsigned *id,char piece[DEMO_PIECE_MAX]) {
    unsigned token=output_started?next_input:input_ids[input_at];
    bool logits=output_started||input_at+1==input_count;
    int result=e_step(demo_model,g_state,&live_backend,token,logits);
    if(result<0||missing_row||!guards_ok()) return -1;
    if(!logits) { input_at++; return 0; }
    if(result==0) return 2; /* tokenizer's exact EOS */
    const uint8_t *bytes; size_t n=demo_token_bytes((unsigned)result,&bytes);
    if(!n||n>=DEMO_PIECE_MAX||memchr(bytes,0,n)) return -1;
    memcpy(piece,bytes,n); piece[n]=0; *id=(unsigned)result;
    next_input=(unsigned)result; output_started=true;
    e_engram_prefetch(demo_model,g_state,next_input,&live_backend);
    if(demo_commits_n<256) {
        demo_commits[demo_commits_n++]=next_input;
        data_cache_hit_writeback((void *)demo_commits,sizeof demo_commits);
        data_cache_hit_writeback((void *)&demo_commits_n,4);
    }
    return 1;
}
static void live_cancel(void) { if(runtime_ready) { rspq_wait(); e_state_reset(g_state); } }
const demo_backend_api demo_backend={live_begin,live_next,live_cancel,"G1 historical L110; UNCLEAN; greedy; EOS=0"};
