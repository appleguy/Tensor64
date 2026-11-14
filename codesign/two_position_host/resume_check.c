/* Opt-in experiment: suspend the preserved C call stack, never rewrite core. */
#include <pthread.h>
#include "verify_for_resume.inc"

enum phase { IDLE, RUNNING, PAUSED, RESUMING, DONE, ABORTING, POISONED };
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static pthread_t worker, owner;
static bool owner_set;
static enum phase phase;
static struct snapshot owned, guard_state;
static e_model guard_model;
static e_backend guard_backend;
static uint8_t guard_ids[sizeof sustained_ids], guard_rows[sizeof sustained_rows];
static float guard_norms[sizeof g_norms / sizeof *g_norms];
static uint32_t guard_crc[4], guard_rewritten;
static unsigned guard_tok, guard_select, guard_expected, guard_count, guard_after, guard_pos;
static int guard_timed;
static uint8_t guard_published[E_LAYERS];
static struct select_event guard_trace[MAX_SELECT_TRACE];
static bool guard_invalid;
static e_state *guard_g_state;
static const uint8_t *guard_fused, *guard_g_rows;
static FILE *guard_bank;
static long guard_offset;
static uint8_t *guard_moe;
static size_t guard_moe_bytes, guard_moe_record;
static void (*guard_hook)(unsigned, unsigned);
static unsigned job_input;
static struct result job_result;
static bool job_ok;

static void capture_guard(void) {
    guard_state=owned; guard_model=model; guard_backend=backend;
    memcpy(guard_ids,sustained_ids,sizeof guard_ids); memcpy(guard_rows,sustained_rows,sizeof guard_rows);
    memcpy(guard_norms,g_norms,sizeof guard_norms); memcpy(guard_crc,g_crc,sizeof guard_crc);
    guard_rewritten=g_rewritten; guard_tok=g_tok_pass; guard_timed=g_timed;
    guard_select=select_calls; guard_expected=expected_publish_pos; guard_count=publish_count;
    guard_after=publish_after_selects; guard_pos=published_pos; guard_invalid=publish_invalid;
    memcpy(guard_published,published_routes,sizeof guard_published); memcpy(guard_trace,select_trace,sizeof guard_trace);
    guard_g_state=g_state; guard_fused=g_fused; guard_g_rows=g_rows; guard_bank=sustained_bank;
    guard_offset=ftell(sustained_bank); guard_moe=moe_bank; guard_moe_bytes=moe_bytes; guard_moe_record=moe_record;
    guard_hook=e_stage_hook;
}
static bool guard_ok(void) {
    return same_snapshot(&owned,&guard_state) && !memcmp(&model,&guard_model,sizeof model) &&
      !memcmp(&backend,&guard_backend,sizeof backend) && !memcmp(sustained_ids,guard_ids,sizeof guard_ids) &&
      !memcmp(sustained_rows,guard_rows,sizeof guard_rows) && !memcmp(g_norms,guard_norms,sizeof guard_norms) &&
      !memcmp(g_crc,guard_crc,sizeof guard_crc) && g_rewritten==guard_rewritten && g_tok_pass==guard_tok && g_timed==guard_timed &&
      select_calls==guard_select && expected_publish_pos==guard_expected && publish_count==guard_count &&
      publish_after_selects==guard_after && published_pos==guard_pos && publish_invalid==guard_invalid &&
      !memcmp(published_routes,guard_published,sizeof guard_published) && !memcmp(select_trace,guard_trace,sizeof guard_trace) &&
      g_state==guard_g_state && g_fused==guard_fused && g_rows==guard_g_rows && sustained_bank==guard_bank &&
      guard_offset>=0 && ftell(sustained_bank)==guard_offset && moe_bank==guard_moe && moe_bytes==guard_moe_bytes &&
      moe_record==guard_moe_record && e_stage_hook==guard_hook;
}
static void paused_routes(void *ctx,unsigned pos,const uint8_t *routes,unsigned n) {
    tracked_routes_ready(ctx,pos,routes,n);
    pthread_mutex_lock(&lock);
    if(phase!=RUNNING || publish_invalid || publish_count!=1 || select_calls!=1 || select_trace[0].layer!=0) {
        phase=POISONED; pthread_cond_signal(&changed); pthread_mutex_unlock(&lock); pthread_exit(NULL);
    }
    capture_guard(); phase=PAUSED; pthread_cond_signal(&changed);
    while(phase==PAUSED) pthread_cond_wait(&changed,&lock);
    if(phase!=RESUMING) { pthread_mutex_unlock(&lock); pthread_exit(NULL); }
    pthread_mutex_unlock(&lock);
}
static void *execute(void *unused) {
    (void)unused;
    bool ok=step(&owned,job_input,&job_result);
    pthread_mutex_lock(&lock); job_ok=ok; phase=DONE; pthread_cond_signal(&changed); pthread_mutex_unlock(&lock);
    return NULL;
}
/* Only this private adapter may use model/backend/replay globals until finish. */
static bool start(const struct snapshot *input,unsigned token) {
    pthread_mutex_lock(&lock);
    if(owner_set && !pthread_equal(owner,pthread_self())) { pthread_mutex_unlock(&lock); return false; }
    if(!owner_set) { owner=pthread_self(); owner_set=true; }
    if(phase!=IDLE) { pthread_mutex_unlock(&lock); return false; }
    e_backend allowed=e_cpu_backend;
    allowed.prepare_layer=replay_prepare_layer; allowed.moe_select=tracked_select;
    allowed.moe_routes_ready=backend.moe_routes_ready;
    if ((backend.moe_routes_ready!=tracked_routes_ready && backend.moe_routes_ready!=paused_routes) ||
        memcmp(&backend,&allowed,sizeof backend) || e_stage_hook) {
        phase=POISONED; pthread_mutex_unlock(&lock); return false;
    }
    if(input->stopped || input->state.pos==0 || input->state.pos>=E_CTX || token>=E_VOCAB) {
        pthread_mutex_unlock(&lock); return false;
    }
    owned=*input; job_input=token; job_ok=false; backend.moe_routes_ready=paused_routes; phase=RUNNING;
    if(pthread_create(&worker,NULL,execute,NULL)) { phase=POISONED; pthread_mutex_unlock(&lock); return false; }
    while(phase==RUNNING) pthread_cond_wait(&changed,&lock);
    bool ok=phase==PAUSED;
    pthread_mutex_unlock(&lock);
    if(!ok) { pthread_join(worker,NULL); phase=POISONED; }
    return ok;
}
static bool finish(struct snapshot *out,struct result *result) {
    pthread_mutex_lock(&lock);
    if(!owner_set || !pthread_equal(owner,pthread_self()) || phase!=PAUSED) { pthread_mutex_unlock(&lock); return false; }
    if(!guard_ok()) {
        phase=ABORTING; pthread_cond_signal(&changed); pthread_mutex_unlock(&lock);
        pthread_join(worker,NULL); phase=POISONED; return false;
    }
    phase=RESUMING; pthread_cond_signal(&changed); pthread_mutex_unlock(&lock);
    pthread_join(worker,NULL);
    if(phase!=DONE || !job_ok || !emit(&owned,job_result.winner)) { phase=POISONED; return false; }
    *out=owned; *result=job_result; phase=IDLE; return true;
}
static bool intruder_rejected;
static void *intruder(void *unused) {
    (void)unused;
    struct snapshot *unused_out=&trial; struct result unused_result;
    intruder_rejected=!start(&base,0) && !finish(unused_out,&unused_result);
    return NULL;
}
static struct snapshot actual, before;
static e_model initial_model, serial_model;
static struct result serial_result, actual_result, saved_result;
static uint8_t serial_ids[sizeof sustained_ids], serial_rows[sizeof sustained_rows];
static uint32_t serial_crc[sizeof g_crc / sizeof *g_crc], serial_rewritten;
static unsigned serial_tok;
static int serial_timed;
static bool compare_one(unsigned input) {
    before=base; initial_model=model;
    backend.moe_routes_ready=tracked_routes_ready;
    reference=base;
    if(!step(&reference,input,&serial_result) || !emit(&reference,serial_result.winner)) return false;
    serial_model=model;
    memcpy(serial_ids,sustained_ids,sizeof serial_ids); memcpy(serial_rows,sustained_rows,sizeof serial_rows);
    memcpy(serial_crc,g_crc,sizeof serial_crc); serial_rewritten=g_rewritten; serial_tok=g_tok_pass; serial_timed=g_timed;
    model=initial_model;
    if(!start(&base,input)) return false;
    if(start(&base,input) || !same_snapshot(&base,&before) || !guard_ok() ||
       published_pos!=base.state.pos+1 || publish_after_selects!=1 ||
       memcmp(published_routes,owned.state.moe_next,E_LAYERS)) return false;
    if(!finish(&actual,&actual_result) || !same_result(&serial_result,&actual_result) ||
       !same_snapshot(&reference,&actual) || memcmp(&serial_model,&model,sizeof model) ||
       memcmp(serial_ids,sustained_ids,sizeof serial_ids) || memcmp(serial_rows,sustained_rows,sizeof serial_rows) ||
       memcmp(serial_crc,g_crc,sizeof serial_crc) || serial_rewritten!=g_rewritten ||
       serial_tok!=g_tok_pass || serial_timed!=g_timed) return false;
    printf("resume position=%u winner=%u logits_crc=%08x q6_crc=%08x selects=%u state_kv_sampler_ids=identical model_replay_buffers=identical routes_gates=identical\n",
           before.state.pos,actual_result.winner,actual_result.logits,actual_result.q6,actual_result.calls);
    base=reference;
    return true;
}
#ifndef T64_RESUME_NO_MAIN
int main(int argc,char **argv) {
    if(argc!=9 || strcmp(argv[1],"--run")) return 2;
    char *end; unsigned long parsed=strtoul(argv[8],&end,10);
    if(!*argv[8] || *end || parsed>=E_VOCAB) return 2; eos_id=(unsigned)parsed;
    size_t wn=0,pn=0,fn=0,nn=0;
    uint8_t *weights=read_file(argv[2],&wn), *prompts=read_file(argv[3],&pn);
    uint8_t *fused=read_file(argv[4],&fn), *norms=read_file(argv[5],&nn);
    sustained_bank=fopen(argv[6],"rb");
    if(!weights || !prompts || !fused || !norms || !sustained_bank || pn<276 ||
       memcmp(prompts,"T64PRM01",8) || rd32be(prompts+8)!=1 || rd32be(prompts+12)!=1 ||
       rd32be(prompts+16)!=128 || fn!=X5R_KV_BYTES || nn!=2*X5E_VEC*4) return 3;
    for(unsigned i=0;i<2*X5E_VEC;i++) { uint32_t u=rd32be(norms+4*i); memcpy(&g_norms[i],&u,4); }
    g_fused=fused; g_rows=sustained_rows;
    if(!e_model_load(&model,weights,wn) || model.n_layers!=E_LAYERS || !g3_host_setup(&model) || !load_experts(argv[7],model.n_layers)) return 4;
    model.is_streamed=true; backend=e_cpu_backend; backend.prepare_layer=replay_prepare_layer; backend.moe_select=tracked_select;
    e_state_reset(&base.state); memcpy(base.ids,prompts+20,256);
    if(!t64_t75_init(&base.sampler,E_VOCAB)) return 5;
    for(unsigned i=0;i<128;i++) { unsigned id=((unsigned)base.ids[2*i]<<8)|base.ids[2*i+1]; if(!t64_t75_observe(&base.sampler,id)) return 5; }
    memcpy(sustained_ids,base.ids,sizeof base.ids);
    for(unsigned pos=0;pos<127;pos++) {
        if((pos&15u)==0) fprintf(stderr,"prefill_position=%u\n",pos);
        unsigned id=((unsigned)base.ids[2*pos]<<8)|base.ids[2*pos+1];
        if(!sustained_load_rows(pos)) return 6;
        g_state=&base.state; g_tok_pass=0; g_timed=0; select_calls=0;
        if(e_step(&model,&base.state,&backend,id,false)<0) return 7;
    }
    unsigned input=((unsigned)base.ids[254]<<8)|base.ids[255];
    if(!compare_one(input) || serial_result.winner!=468 || serial_result.logits!=0x9e56d48b) return 8;
    if(!compare_one(serial_result.winner) || serial_result.winner!=1416 || serial_result.logits!=0x671f6a47) return 9;
    /* Probe individual guarded fields, then leave a state mutation in place. */
    if(!start(&base,serial_result.winner) || !guard_ok()) return 10;
    pthread_t other;
    if(pthread_create(&other,NULL,intruder,NULL) || pthread_join(other,NULL) || !intruder_rejected || !guard_ok()) return 10;
    owned.state.pos ^= 1; if(guard_ok()) return 11; owned.state.pos ^= 1;
    sustained_ids[0] ^= 1; if(guard_ok()) return 11; sustained_ids[0] ^= 1;
    ((unsigned char *)&model)[0] ^= 1; if(guard_ok()) return 11; ((unsigned char *)&model)[0] ^= 1;
    ((unsigned char *)&backend)[0] ^= 1; if(guard_ok()) return 11; ((unsigned char *)&backend)[0] ^= 1;
    if(!guard_ok()) return 11;
    owned.state.pos ^= 1; before=actual; saved_result=actual_result;
    if(finish(&actual,&actual_result) || !same_snapshot(&before,&actual) ||
       memcmp(&saved_result,&actual_result,sizeof actual_result) || phase!=POISONED ||
       select_calls!=1 || start(&base,serial_result.winner)) return 12;
    printf("interference=detected state_ids_model_backend=pass abort_before_resume=pass output_unchanged=pass owner_poisoned=pass competing_start_and_foreign_owner_rejected=pass\n");
    return 0;
}

#endif
