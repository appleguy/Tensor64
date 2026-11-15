"""Opt-in sustained profiling; overlapping PI/RSP counters are not additive."""


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError('sustained profiler source drift: ' + old[:90])
    return s.replace(old, new, 1)


def stage(left, body, compact=False):
    left = once(left, 'static uint32_t g3_stage_sd_begin, g3_stage_sd_overlap;', r'''/* PI completion is observed by the interrupt or the first idle poll.  These
 * are chain-DMA intervals, not all PI traffic; a delayed observation is an
 * upper bound on that transfer.  RSP queue wait is not RSP utilization. */
static bool g3_busy_on, g3_busy_pi, g3_busy_wait;
static uint32_t g3_busy_last;
static uint64_t g3_busy_bins[4];
static unsigned g3_prof_layer=E_LAYERS;
static uint64_t g3_busy_lbins[E_LAYERS+1][4];
static void g3_busy_update(bool pi, bool wait) {
    uint32_t now=TICKS_READ();
    if (g3_busy_on) { unsigned bi=(g3_busy_pi?2:0)|(g3_busy_wait?1:0); uint32_t dt=(uint32_t)(now-g3_busy_last); g3_busy_bins[bi]+=dt; g3_busy_lbins[g3_prof_layer][bi]+=dt; }
    g3_busy_last=now; g3_busy_pi=pi; g3_busy_wait=wait;
}
static bool g3_prof_on;
static unsigned g3_prof_stage=S_NSTAGE;
static uint32_t g3_prof_start;
static uint64_t g3_prof_stage_ticks[E_LAYERS+1][S_NSTAGE];
static uint64_t g3_prof_rsp_wait[E_LAYERS+1][S_NSTAGE+1];
static uint64_t g3_prof_pi_wait, g3_prof_pi_window, g3_prof_pi_bytes;
static unsigned g3_prof_op=7;
static uint64_t g3_prof_op_ticks[E_LAYERS+1][7], g3_prof_op_wait[E_LAYERS+1][7];
static uint32_t g3_stage_sd_begin, g3_stage_sd_overlap;''')
    left = once(left, '    if (begin) { g3_stage_sd_begin = sd_job_ticks + sd_pi_wait_ticks; g3_stage_eng_begin = stream.engram_ticks; }',
                '    if (begin) { if (g3_prof_on) { g3_prof_stage=stage; g3_prof_start=TICKS_READ(); } g3_stage_sd_begin = sd_job_ticks + sd_pi_wait_ticks; g3_stage_eng_begin = stream.engram_ticks; }')
    left = once(left, '           g3_stage_eng_overlap += stream.engram_ticks - g3_stage_eng_begin; }',
                '''           g3_stage_eng_overlap += stream.engram_ticks - g3_stage_eng_begin;
           if (g3_prof_on) { uint32_t dt=TICKS_READ()-g3_prof_start;
             uint32_t sd=sd_job_ticks+sd_pi_wait_ticks-g3_stage_sd_begin;
             if (dt>=sd) g3_prof_stage_ticks[g3_prof_layer][stage]+=dt-sd;
             g3_prof_stage=S_NSTAGE; } }''')
    anchor='static bool rsp_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {'
    left = once(left, anchor, r'''static void g3_prof_rspq_wait(void) {
    disable_interrupts(); g3_busy_update(g3_busy_pi,true); enable_interrupts();
    uint32_t t=TICKS_READ(); rspq_wait();
    disable_interrupts(); g3_busy_update(g3_busy_pi,false); enable_interrupts();
    if (g3_prof_on) {
        uint32_t dt=TICKS_READ()-t; g3_prof_rsp_wait[g3_prof_layer][g3_prof_stage]+=dt;
        if (g3_prof_op<7) g3_prof_op_wait[g3_prof_layer][g3_prof_op]+=dt;
    }
}
static bool g3_prof_sp_wait(rspq_syncpoint_t sp, uint64_t *acc) {
    disable_interrupts(); g3_busy_update(g3_busy_pi,true); enable_interrupts();
    uint32_t t=TICKS_READ(); bool ok=w7_sp_wait(sp,acc);
    disable_interrupts(); g3_busy_update(g3_busy_pi,false); enable_interrupts();
    if (g3_prof_on) g3_prof_rsp_wait[g3_prof_layer][g3_prof_stage]+=(uint32_t)(TICKS_READ()-t);
    return ok;
}
''' + anchor)
    # Chain callbacks run either in the PI ISR or with interrupts masked.
    left = once(left, '    PI_REG_WR_LEN = bytes - 1u;',
                '    PI_REG_WR_LEN = bytes - 1u;\n    g3_busy_update(true,g3_busy_wait);')
    left = once(left, '    PI_REG_WR_LEN = im->expert_bytes[l] - 1u;',
                '    PI_REG_WR_LEN = im->expert_bytes[l] - 1u;\n    g3_busy_update(true,g3_busy_wait);')
    left = once(left, '    return (PI_REG_STATUS & PI_STATUS_BUSY) != 0 ||\n           (chain.pending && sc64aux_pi_reset_count() != stream.pi_reset_at_issue);',
                '    bool busy = (PI_REG_STATUS & PI_STATUS_BUSY) != 0 ||\n           (chain.pending && sc64aux_pi_reset_count() != stream.pi_reset_at_issue);\n    if (!busy && g3_busy_pi) g3_busy_update(false,g3_busy_wait);\n    return busy;')
    start = anchor
    end = 'static uint16_t g3_val_second['
    if left.count(start)!=1 or left.count(end)!=1: raise ValueError('profile GEMV source drift')
    a, rem = left.split(start,1); fn, tail = rem.split(end,1)
    fn = r'''
    uint32_t g3_op_start=0; unsigned op=6;
    if (g3_prof_on) {
        if (m==&engram_mat) op=5;
        else if (m==&model.g3_head_a || m==&model.g3_head_b) op=4;
        else if (g3_prof_layer<E_LAYERS) {
            for (unsigned i=0;i<7;i++) if (m==&model.w[g3_prof_layer][i]) op=i<3?0:i==3?1:2;
            for (unsigned i=0;i<3;i++) if (m==&model.moe_w[g3_prof_layer][i]) op=3;
        }
        g3_prof_op=op; g3_op_start=TICKS_READ();
    }
''' + fn
    marker = '    return true;\n}\n'
    if fn.count(marker)!=1: raise ValueError('profile GEMV return drift')
    fn = fn.replace(marker, r'''    if (g3_prof_on) { g3_prof_op_ticks[g3_prof_layer][op]+=(uint32_t)(TICKS_READ()-g3_op_start); g3_prof_op=7; }
    return true;
}
''')
    left = a + start + fn + end + tail
    if left.count('rspq_wait(); x5t(EV_RSP_WAIT_END') != 3:
        raise ValueError('sustained profiler RSP wait source drift')
    left = left.replace('rspq_wait(); x5t(EV_RSP_WAIT_END', 'g3_prof_rspq_wait(); x5t(EV_RSP_WAIT_END')
    left = once(left, '    s->prepare_visits++;\n    unsigned pidx = s->tok_pass++;',
                '    s->prepare_visits++;\n    disable_interrupts(); g3_busy_update(g3_busy_pi,g3_busy_wait); enable_interrupts();\n    g3_prof_layer=group*LAYERS_PER_GROUP+layer;\n    unsigned pidx = s->tok_pass++;')
    left = once(left, 'static bool stream_token_end(void *ctx, e_model *m) {',
                'static bool stream_token_end(void *ctx, e_model *m) {\n    disable_interrupts(); g3_busy_update(g3_busy_pi,g3_busy_wait); enable_interrupts();\n    g3_prof_layer=E_LAYERS;')
    body = once(body, '        uint64_t eng_begin=stream.engram_ticks;',
                '''        g3_prof_on=(pos>=127); g3_prof_layer=E_LAYERS; g3_prof_stage=S_NSTAGE;
        disable_interrupts();
        g3_busy_on=g3_prof_on;
        g3_busy_pi=chain.pending && (PI_REG_STATUS & PI_STATUS_BUSY);
        g3_busy_wait=false; g3_busy_last=TICKS_READ();
        enable_interrupts();
        uint64_t pi_wait_begin=stream.pi_wait_ticks, pi_window_begin=stream.pi_window_ticks, pi_bytes_begin=stream.pi_bytes;
        uint64_t eng_begin=stream.engram_ticks;''')
    body = once(body, '        uint32_t elapsed=TICKS_READ()-t0;', '''        uint32_t elapsed=TICKS_READ()-t0;
        disable_interrupts(); g3_busy_update(g3_busy_pi,g3_busy_wait); g3_busy_on=false; enable_interrupts();
        if (g3_prof_on) { g3_prof_pi_wait+=stream.pi_wait_ticks-pi_wait_begin;
          g3_prof_pi_window+=stream.pi_window_ticks-pi_window_begin; g3_prof_pi_bytes+=stream.pi_bytes-pi_bytes_begin; }
        g3_prof_on=false;''')
    body = once(body, '    w7_log("T64BENCH,G3_SUSTAINED_DONE,', r'''    w7_log("T64BENCH,G3_BUSY_CHAIN,bins_ticks=%llu:%llu:%llu:%llu,ticks_per_sec=%u\n",
           (unsigned long long)g3_busy_bins[0],(unsigned long long)g3_busy_bins[1],
           (unsigned long long)g3_busy_bins[2],(unsigned long long)g3_busy_bins[3],(unsigned)TICKS_PER_SECOND);
    for (unsigned layer=0;layer<=E_LAYERS;layer++)  /* compact: ticks>>8 of bins 1..3 (SRAM receipt is small) */
        w7_log("T64BENCH,BL,%u,%llu:%llu:%llu\n",layer,(unsigned long long)(g3_busy_lbins[layer][1]>>8),(unsigned long long)(g3_busy_lbins[layer][2]>>8),(unsigned long long)(g3_busy_lbins[layer][3]>>8));
    w7_log("T64BENCH,G3_PROFILE_IO,tokens=128,pi_bytes=%llu,pi_wait_ticks=%llu,pi_window_ticks=%llu,ticks_per_sec=%u\n",
           (unsigned long long)g3_prof_pi_bytes,(unsigned long long)g3_prof_pi_wait,(unsigned long long)g3_prof_pi_window,(unsigned)TICKS_PER_SECOND);
    for (unsigned layer=0;layer<=E_LAYERS;layer++) for (unsigned st=0;st<=S_NSTAGE;st++) {
        uint64_t t=st<S_NSTAGE ? g3_prof_stage_ticks[layer][st] : 0;
        uint64_t w=g3_prof_rsp_wait[layer][st];
        if (t || w) w7_log("T64BENCH,G3_PROFILE_STAGE,layer=%u,stage=%u,ticks=%llu,rsp_wait_ticks=%llu\n",layer,st,(unsigned long long)t,(unsigned long long)w);
    }
    uint64_t total=0,sd_total=0,eng=0,model_total=0;
    for(unsigned j=0;j<128;j++) { total+=rec[j].total; sd_total+=rec[j].sd_job+rec[j].sd_pi_wait; eng+=rec[j].engram; model_total+=rec[j].model_stages; }
    w7_log("T64BENCH,G3_PROFILE_TOTAL,tokens=128,total_ticks=%llu,sd_ticks=%llu,engram_ticks=%llu,model_ticks=%llu\n",(unsigned long long)total,(unsigned long long)sd_total,(unsigned long long)eng,(unsigned long long)model_total);
    w7_log("T64BENCH,G3_SUSTAINED_DONE,''')
    body = once(body, '    w7_log("T64BENCH,G3_SUSTAINED_DONE,', r'''    for (unsigned layer=0;layer<=E_LAYERS;layer++) for (unsigned op=0;op<7;op++)
        if (g3_prof_op_ticks[layer][op]) w7_log("T64BENCH,G3_PROFILE_OP,layer=%u,op=%u,ticks=%llu,rsp_wait_ticks=%llu\n",layer,op,(unsigned long long)g3_prof_op_ticks[layer][op],(unsigned long long)g3_prof_op_wait[layer][op]);
    w7_log("T64BENCH,G3_SUSTAINED_DONE,''')
    if not compact:
        # Preserve the detailed profiler's compact token records so its
        # per-stage rows continue to fit the fixed SRAM telemetry receipt.
        start = '    for (unsigned j=0;j<128;j++)\n        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,'
        end = '    w7_log("T64BENCH,G3_BUSY_CHAIN,'
        if body.count(start) != 1 or body.count(end) != 1: raise ValueError('profile token telemetry drift')
        a, r = body.split(start, 1); _, b = r.split(end, 1)
        body = a + r'''    for (unsigned j=0;j<128;j++)
        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,index=%u,input=%u,id=%u,crc=%08x\n",j,rec[j].in,rec[j].id,rec[j].crc);
''' + end + b
    if compact:
        # Keep the full 128 timed token rows needed by the physical runner;
        # the 32 KiB SRAM receipt cannot also hold every per-layer profile row.
        start = '    for (unsigned layer=0;layer<=E_LAYERS;layer++) for (unsigned st=0;st<=S_NSTAGE;st++) {'
        end = '    uint64_t total=0,sd_total=0,eng=0,model_total=0;'
        if body.count(start) != 1 or body.count(end) != 1: raise ValueError('compact stage telemetry drift')
        a, r = body.split(start, 1); _, b = r.split(end, 1)
        body = a + end + b
        start = '    for (unsigned layer=0;layer<=E_LAYERS;layer++) for (unsigned op=0;op<7;op++)'
        end = '    w7_log("T64BENCH,G3_SUSTAINED_DONE,'
        if body.count(start) != 1 or body.count(end) != 1: raise ValueError('compact op telemetry drift')
        a, r = body.split(start, 1); _, b = r.split(end, 1)
        body = a + end + b
    return left, body
