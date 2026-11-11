"""Fail-closed staging of the 128-prompt/128-output real SD decoder loop."""


def stage(s: str, diagnostic: bool = False, profiler=None, compact_profile: bool = False, synthetic: bool = True) -> str:
    before = '    unsigned traffic_steps = 0;\n'
    after = '\nfail:\n'
    if s.count(before) != 1 or s.count(after) != 1:
        raise ValueError('sustained guest run_case source drift')
    left, remainder = s.split(before, 1)
    _, right = remainder.split(after, 1)
    # The shared overlay is fixed at 128 positions regardless of its a3 argument.
    # Split the 256-position KV banks into independent commands; never read an
    # unwritten second half of the key output or omit the second value sum.
    key_start = 'static bool rsp_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {'
    key_end = 'static void rsp_sync(void *ctx, const void *p, size_t n)'
    if left.count(key_start) != 1 or left.count(key_end) != 1:
        raise ValueError('sustained KV driver source drift')
    a, rest = left.split(key_start, 1)
    _, b = rest.split(key_end, 1)
    left = a + r'''static uint16_t g3_val_second[E_NH * E_HD * 2] __attribute__((aligned(64)));
static bool rsp_key(void *ctx, unsigned l, const int16_t *qc, int32_t *dots) {
    (void)ctx;
    if (E_CTX != 256) return false;
    for (unsigned h=0; h<E_NH; h++) for (unsigned half=0; half<2; half++)
        rspq_write(kv_overlay, 0, w7_phys24(state.kc[l][h/4] + half*128*E_HD),
                   w7_phys24(qc+h*E_HD), w7_phys24(raw+h*E_CTX*2+half*128*2), 128);
    uint16_t id=rsp_arg(1); x5t(EV_RSP_SUBMIT,id);
    rspq_flush(); x5t(EV_RSP_WAIT_BEG,id); rspq_wait(); x5t(EV_RSP_WAIT_END,id);
    kernel_cache_inv(raw,E_NH*E_CTX*4u);
    for (unsigned h=0; h<E_NH; h++) unpack_dots(raw+h*E_CTX*2,E_CTX,dots+h*E_CTX);
    return true;
}
static bool rsp_val(void *ctx, unsigned l, const int16_t *wc, int32_t *dots) {
    (void)ctx;
    if (E_CTX != 256) return false;
    for (unsigned h=0; h<E_NH; h++) for (unsigned half=0; half<2; half++)
        rspq_write(kv_overlay, 1, w7_phys24(state.vc[l][h/4]+half*128*E_HD),
                   w7_phys24(wc+h*E_CTX+half*128),
                   w7_phys24((half ? g3_val_second : raw)+h*E_HD*2), 128);
    uint16_t id=rsp_arg(2); x5t(EV_RSP_SUBMIT,id);
    rspq_flush(); x5t(EV_RSP_WAIT_BEG,id); rspq_wait(); x5t(EV_RSP_WAIT_END,id);
    kernel_cache_inv(raw,E_NH*E_HD*4u);
    kernel_cache_inv(g3_val_second,sizeof g3_val_second);
    for (unsigned h=0; h<E_NH; h++) {
        int32_t second[E_HD];
        unpack_dots(raw+h*E_HD*2,E_HD,dots+h*E_HD);
        unpack_dots(g3_val_second+h*E_HD*2,E_HD,second);
        for (unsigned d=0; d<E_HD; d++) {
            int64_t sum=(int64_t)dots[h*E_HD+d]+second[d];
            if (sum<INT32_MIN || sum>INT32_MAX) return false;
            dots[h*E_HD+d]=(int32_t)sum;
        }
    }
    return true;
}
''' + key_end + b
    old_hook = 'static void stage_hook(unsigned stage, unsigned begin) { x5t(begin ? EV_STAGE_BEG : EV_STAGE_END, (uint16_t)stage); }'
    if left.count(old_hook) != 1: raise ValueError('sustained stage hook source drift')
    left = left.replace(old_hook, '''static uint32_t g3_stage_sd_begin, g3_stage_sd_overlap;
static uint64_t g3_stage_eng_begin, g3_stage_eng_overlap;
static void stage_hook(unsigned stage, unsigned begin) {
    if (begin) { g3_stage_sd_begin = sd_job_ticks + sd_pi_wait_ticks; g3_stage_eng_begin = stream.engram_ticks; }
    else { g3_stage_sd_overlap += sd_job_ticks + sd_pi_wait_ticks - g3_stage_sd_begin;
           g3_stage_eng_overlap += stream.engram_ticks - g3_stage_eng_begin; }
    x5t(begin ? EV_STAGE_BEG : EV_STAGE_END, (uint16_t)stage);
}''')
    body = r'''    /* All 128 prompt inputs and 127 generated inputs use real SD Engram. */
    static uint8_t history[512];
    static struct { uint32_t id, in, crc, total, sd_job, sd_pi_wait, model_stages, engram; } rec[128];
    if (!sd || prompt_len != 128 || E_CTX < 255) { X5_STEP_FAIL("sustained_shape", "ctx=%u,prompt=%u", E_CTX,prompt_len); goto fail; }
    memset(g3_val_second,0,sizeof g3_val_second); kernel_cache_wbi(g3_val_second,sizeof g3_val_second);
    memcpy(history,prompt_ids,256); sd_ids=history;
    eng_timed=false; eng_apply=true; e_stage_hook=stage_hook;
    uint64_t screen_pi_start=stream.pi_bytes;
    x5_screen.total_ticks=0; x5_screen.measured_tokens=0;
    for (unsigned pos=0; pos<255; ++pos) {
        unsigned id=((unsigned)history[2*pos]<<8)|history[2*pos+1];
        stream.model_pass_index=pos; stream.tok_pass=0;
        sd_stats_reset(); g3_stage_sd_overlap=0; g3_stage_eng_overlap=0; memset(state.ticks,0,sizeof state.ticks);
        uint64_t eng_begin=stream.engram_ticks;
        if (pos==127) screen_pi_start=stream.pi_bytes;
        uint32_t t0=TICKS_READ();
#if X5V6_PI_FAST
        /* Include both timing switches in committed latency; AUX polling stays
         * at normal timing. Check every token, not just the final register. */
        if (pos>=127 && !x5_pi_fast_set(true)) { X5_STEP_FAIL("pi_fast_set", "pos=%u",pos); goto fail; }
#endif
        bool ok=sd_token_start(&stream,pos);
        int next=ok ? e_step(&model,&state,&rsp_backend,id,pos>=127) : -1;
#if X5V6_PI_FAST
        if (pos>=127) {
            bool held=x5_dom1_is(4u,0u);
            bool cleared=x5_pi_fast_set(false);
            if (!held || !cleared) { X5_STEP_FAIL("pi_fast_held_or_clear", "pos=%u,held=%u,cleared=%u",pos,held,cleared); goto fail; }
        }
#endif
        uint32_t elapsed=TICKS_READ()-t0;
        if (next<0 || sd_pending || !sd_done || sd_failed || sd_jobs != 1) {
            X5_STEP_FAIL("sustained_step", "pos=%u,rc=%d,pending=%u,done=%u,sd_failed=%u,jobs=%u",pos,next,(unsigned)sd_pending,(unsigned)sd_done,(unsigned)sd_failed,(unsigned)sd_jobs); goto fail;
        }
        if (pos>=127) {
            unsigned j=pos-127;
            rec[j].id=(unsigned)next; rec[j].in=id;
            rec[j].crc=e_crc32_be_floats(state.logits,E_VOCAB);
            rec[j].total=elapsed; rec[j].sd_job=sd_job_ticks; rec[j].sd_pi_wait=sd_pi_wait_ticks;
            uint64_t stages=0; for (unsigned k=0;k<S_NSTAGE;k++) stages+=state.ticks[k];
            if (stages < g3_stage_sd_overlap) { X5_STEP_FAIL("sustained_stage_overlap", "pos=%u",pos); goto fail; }
            stages -= g3_stage_sd_overlap;
            if (stages + sd_job_ticks + sd_pi_wait_ticks > elapsed) { X5_STEP_FAIL("sustained_timing_overlap", "pos=%u",pos); goto fail; }
            uint64_t eng=stream.engram_ticks-eng_begin;
            if (eng < g3_stage_eng_overlap) { X5_STEP_FAIL("sustained_eng_overlap", "pos=%u",pos); goto fail; }
            eng-=g3_stage_eng_overlap;
            if (stages + eng + sd_job_ticks + sd_pi_wait_ticks > elapsed) { X5_STEP_FAIL("sustained_compute_overlap", "pos=%u",pos); goto fail; }
            rec[j].model_stages=(uint32_t)stages; rec[j].engram=(uint32_t)eng;
            history[2*(pos+1)]=(uint8_t)((unsigned)next>>8); history[2*(pos+1)+1]=(uint8_t)next;
        }
        x5_screen.phase=pos<127 ? "PREFILL" : "DECODE";
        x5_screen.token=pos<127 ? pos+1 : pos-126; x5_screen.tokens=128;
        if (pos>=127) {
            x5_screen.measured_tokens++; x5_screen.last_ticks=elapsed; x5_screen.total_ticks+=elapsed;
            x5_screen.pi_bytes=stream.pi_bytes-screen_pi_start; x5_screen.verification="host pending";
        }
        t64_status_update(&x5_screen);
        sample_heap(); sc64aux_poll();
        if (sc64aux_halted()) { X5_STEP_FAIL("sustained_aux_halted", "pos=%u",pos); goto fail; }
        if ((pos+1)%16==0 && pos<127) {
            if (!chain_quiesce()) { X5_STEP_FAIL("sustained_quiesce", "pos=%u",pos); goto fail; }
            x5_progress(name,rep,pos+1); chain_resume();
        }
    }
    e_stage_hook=NULL; eng_apply=false;
    if (!chain_quiesce()) { X5_STEP_FAIL("sustained_finish_quiesce", "rep=%u",rep); goto fail; }
    if (stream.transfers != stream.total_loads * 2u || chain.max_in_flight != 1 || chain.in_flight != 0 || !guards_ok()) {
        X5_STEP_FAIL("sustained_accounting", "transfers=%llu,loads=%u,max_in_flight=%u,in_flight=%u",(unsigned long long)stream.transfers,(unsigned)stream.total_loads,chain.max_in_flight,chain.in_flight); goto fail;
    }
    if (rdram_peak > X5V6_RDRAM_LIMIT) { X5_STEP_FAIL("rdram_limit", "peak=%u,limit=%u",rdram_peak,(unsigned)X5V6_RDRAM_LIMIT); goto fail; }
    for (unsigned j=0;j<128;j++)
        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,index=%u,input=%u,id=%u,crc=%08x,total_ticks=%u,sd_job_ticks=%u,sd_pi_wait_ticks=%u,model_stage_ticks=%u,engram_ticks=%u,other_ticks=%u,ticks_per_sec=%u\n",j,rec[j].in,rec[j].id,rec[j].crc,rec[j].total,rec[j].sd_job,rec[j].sd_pi_wait,rec[j].model_stages,rec[j].engram,rec[j].total-rec[j].sd_job-rec[j].sd_pi_wait-rec[j].model_stages-rec[j].engram,(unsigned)TICKS_PER_SECOND);
    w7_log("T64BENCH,G3_SUSTAINED_DONE,tokens=128,prompt=128,kv_positions=%u,rdram_highwater_bytes=%u,heap_peak_used_bytes=%u,transfers=%llu,synthetic=1\n",state.pos,rdram_peak,heap_peak,(unsigned long long)stream.transfers);
    if (irq) p5_stop();
    free_case_memory(&resident);
    return CASE_OK;
'''
    if not synthetic:
        marker = 'synthetic=1\\n",state.pos'
        if body.count(marker) != 1: raise ValueError('sustained synthetic marker drift')
        body = body.replace(marker, 'synthetic=0\\n",state.pos')
    if diagnostic:
        body = body.replace('pos<255', 'pos<137').replace('j<128;j++', 'j<10;j++').replace('tokens=128,prompt=128', 'tokens=10,prompt=128')
        body = body.replace('stream.model_pass_index=pos; stream.tok_pass=0;',
                            'stream.model_pass_index=pos; stream.tok_pass=0; eng_timed=(pos==136); eng_tok_j=0;')
        anchor = '        if (next<0 || sd_pending || !sd_done || sd_failed || sd_jobs != 1) {'
        if body.count(anchor) != 1: raise ValueError('diagnostic source drift')
        body = body.replace(anchor, r'''        if (pos==136 && next>=0) {
            uint32_t qk=0,qv=0;
            for (unsigned i=0;i<X5E_VEC;i++) {
                uint32_t a=(uint32_t)eng_q6[0][i], b=(uint32_t)eng_q6[0][X5E_VEC+i];
                uint8_t ka[4]={a>>24,a>>16,a>>8,a}, va[4]={b>>24,b>>16,b>>8,b};
                qk=x5e_crc32(qk,ka,4); qv=x5e_crc32(qv,va,4);
            }
            char rows[X5E_LOOKUPS*X5R_ROW_BYTES*2+1];
            for (unsigned r=0;r<X5E_LOOKUPS;r++) hex_line(rows+r*X5R_ROW_BYTES*2,eng_rows[0][r],X5R_ROW_BYTES);
            w7_log("T64BENCH,G3_DIAG,pos=%u,x_before_crc=%08x,k_crc=%08x,v_crc=%08x,x_after_crc=%08x,rows=%s\n",pos,
                   (unsigned)e_crc32_be_floats(eng_xb[0],X5E_VEC),qk,qv,
                   (unsigned)e_crc32_be_floats(eng_xa[0],X5E_VEC),rows);
        }
''' + anchor)
    left = left.replace('stream.total_loads = (uint64_t)LOADS_PER_STEP * prompt_len;',
                        'stream.total_loads = (uint64_t)LOADS_PER_STEP * 255u;')
    if diagnostic:
        left = left.replace('LOADS_PER_STEP * 255u', 'LOADS_PER_STEP * 137u')
        left = left.replace('static uint16_t g3_val_second[', 'static int32_t g3_diag_ref[E_NH*E_CTX];\nstatic uint16_t g3_val_second[')
        k = '    for (unsigned h=0; h<E_NH; h++) unpack_dots(raw+h*E_CTX*2,E_CTX,dots+h*E_CTX);'
        if left.count(k)!=1: raise ValueError('diagnostic key anchor drift')
        left = left.replace(k, k + r'''
    if (state.pos==136) {
        if (!e_cpu_backend.key_dots(&state,l,qc,g3_diag_ref)) return false;
        for (unsigned h=0;h<E_NH;h++) for (unsigned t=0;t<=state.pos;t++)
            if (dots[h*E_CTX+t]!=g3_diag_ref[h*E_CTX+t]) {
                w7_log("T64BENCH,G3_DIAG_KEY,l=%u,h=%u,t=%u,rsp=%d,cpu=%d\n",l,h,t,dots[h*E_CTX+t],g3_diag_ref[h*E_CTX+t]);
                goto key_diag_done;
            }
        key_diag_done: ;
    }''')
        v = '    return true;\n}\nstatic void rsp_sync'
        if left.count(v)!=1: raise ValueError('diagnostic value anchor drift')
        left = left.replace(v, r'''    if (state.pos==136) {
        if (!e_cpu_backend.value_dots(&state,l,wc,g3_diag_ref)) return false;
        for (unsigned i=0;i<E_NH*E_HD;i++) if (dots[i]!=g3_diag_ref[i]) {
            w7_log("T64BENCH,G3_DIAG_VAL,l=%u,i=%u,rsp=%d,cpu=%d\n",l,i,dots[i],g3_diag_ref[i]); break;
        }
    }
''' + v)

    if profiler is not None:
        left, body = profiler.stage(left, body, compact=compact_profile)
    return left + body + after + right
