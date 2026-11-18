/* Included in the staged sustained guest after run_case; uses its scheduler,
 * model and hardware helpers. Callbacks return with PI and SD quiescent. */
#include "visitor_backend.h"
#include "visitor_demo_bridge.h"
#include "visitor_tokenizer.h"
#include "visitor_controls.h"
#include "tokenizer.h"
_Static_assert((unsigned)VISITOR_VOCAB == E_VOCAB, "visitor sampler/model vocabulary mismatch");
static void *visitor_resident;
static uint8_t visitor_sd_history[2 * VISITOR_CONTEXT];
static bool visitor_ready;
static void visitor_guest_cancel(void *opaque) {
    (void)opaque;
    e_stage_hook=NULL; eng_apply=false; w7_in_window=0; x5t_on=0;
#if X5V6_PI_FAST
    if (p5_active) (void)x5_pi_fast_set(false);
#endif
    if (p5_active) {
        if (!chain_quiesce()) {
            /* Never free DMA buffers with an unquiesced PI. */
            debugf("ERROR,VISITOR,quiesce_failed\n");
            for (;;) { sc64aux_poll(); }
        }
        p5_stop();
    }
    if (stream.pending) { dma_wait(); stream.pending=false; }
#ifdef VISITOR_TRACE_PARITY
    if (visitor_ready) {
        /* Before dropping resident allocations; do not hide a final failure. */
        bool intact = guards_ok() && g3_guard_check();
        sample_heap();
        debugf("VISITOR,GUARDS,steps=%u,checks=%u,ok=%u,peak=%u,heap_used=%u,heap_total=%u,samples=%u\n",
               state.pos, g3_guard_checks, (unsigned)intact, rdram_peak, heap_peak, heap_total, heap_samples);
    }
#endif
    free_case_memory(&visitor_resident);
    visitor_ready=false;
}
/* VISITOR_RESET_BODY is injected by stage_visitor_guest.py from the same
 * sustained run_case prologue that is already exercised on the console. */
static bool visitor_guest_reset(void *opaque) {
    (void)opaque;
    const case_cfg *cfg=&CASES[0]; const char *name=cfg->name;
    unsigned rep=0; bool irq=policy_irq(cfg->policy), sd=policy_sd(cfg->policy);
    size_t resident_n=0;
    if (visitor_ready || visitor_resident || core_buffer) return false;
#ifdef VISITOR_TRAINED_GUARDS
    if (!g3_guard_check()) {
        debugf("ERROR,VISITOR,runtime_guard_before_reset\n");
        return false;
    }
#endif
    /* AUX keyboard IRQs deliberately restore boot PI timing.  All typing
     * has finished and no model DMA is active at reset: re-establish the
     * proven normal profile before SD bring-up and any model asset read. */
#if X5V6_PI_FAST
    if (!x5_pi_fast_set(false)) return false;
#endif
#define resident visitor_resident
    /* VISITOR_RESET_BODY */
#undef resident
    memset(g3_val_second,0,sizeof g3_val_second);
    kernel_cache_wbi(g3_val_second,sizeof g3_val_second);
    memset(visitor_sd_history,0,sizeof visitor_sd_history); sd_ids=visitor_sd_history;
    eng_timed=false; eng_apply=true; e_stage_hook=stage_hook;
#ifdef VISITOR_TRAINED_GUARDS
    g3_guard_checks=0;  /* one check per successful visitor step */
#endif
    visitor_ready=true;
    if (!chain_quiesce()) goto fail;
    return true;
fail:
    visitor_guest_cancel(NULL);
    return false;
}
static bool visitor_guest_step(void *opaque,const unsigned *ids,unsigned pos,
                               bool logits,const int32_t **q6) {
    (void)opaque;
    if (!visitor_ready || !ids || pos>=VISITOR_CONTEXT || state.pos!=pos ||
        ids[pos]>=E_VOCAB || (logits && !q6)) return false;
    visitor_sd_history[2*pos]=(uint8_t)(ids[pos]>>8);
    visitor_sd_history[2*pos+1]=(uint8_t)ids[pos];
    stream.model_pass_index=pos; stream.tok_pass=0;
    sd_stats_reset(); g3_stage_sd_overlap=0; g3_stage_eng_overlap=0;
    memset(state.ticks,0,sizeof state.ticks);
    chain_resume();
#if X5V6_PI_FAST
    if (!x5_pi_fast_set(true)) return false;
#endif
    bool ok=sd_token_start(&stream,pos);
    int next=ok?e_step(&model,&state,&rsp_backend,ids[pos],logits):-1;
#if X5V6_PI_FAST
    bool held=x5_dom1_is(4u,0u);
    bool cleared=x5_pi_fast_set(false);
    if (!held || !cleared) next=-1;
#endif
    if (!chain_quiesce()) {
        debugf("ERROR,VISITOR,step_quiesce_failed\n");
        for (;;) { sc64aux_poll(); }
    }
    if (next<0 || sd_pending || !sd_done || sd_failed || sd_jobs!=1 ||
        sc64aux_halted() || !guards_ok()) return false;
#ifdef VISITOR_TRAINED_GUARDS
    if (!g3_guard_check()) {
        debugf("ERROR,VISITOR,runtime_guard_corrupt,pos=%u\n",pos);
        return false;
    }
#endif
    sample_heap();
    if (rdram_peak>X5V6_RDRAM_LIMIT) return false;
#ifdef VISITOR_TRACE_PARITY
    if (!logits) debugf("VISITOR,PREFILL,pos=%u,in=%u\n",pos,ids[pos]);
#endif
    if (logits) {
#if defined(VISITOR_TRACE_PARITY)
        debugf("VISITOR,LOGITS,pos=%u,in=%u,crc=%08x\n",pos,ids[pos],
               (unsigned)e_crc32_be_floats(state.logits,E_VOCAB));
#elif defined(VISITOR_VALIDATE_128)
        debugf("VISITOR,LOGITS,pos=%u,crc=%08x\n",pos,(unsigned)e_crc32_be_floats(state.logits,E_VOCAB));
#endif
        *q6=state.q6;
    }
    return true;
}
static bool visitor_guest_configure(void) {
#ifdef VISITOR_TRAINED_GUARDS
    /* The benchmark only arms these inside its run_case, which the visitor
     * never calls. Arm exactly once; repeated prompts must not shrink the heap. */
    if (!g3_guard_init()) {
        debugf("ERROR,VISITOR,runtime_guard_init\n");
        return false;
    }
#endif
#ifdef VISITOR_CART_TOKENIZER
    if (!visitor_tokenizer_init()) return false;
#endif
    visitor_driver d={visitor_guest_reset,visitor_guest_step,visitor_guest_cancel,
                      demo_token_bytes,NULL};
    return visitor_demo_configure(&d,&visitor_bound_controls,visitor_encode_ascii,NULL,0);
}
