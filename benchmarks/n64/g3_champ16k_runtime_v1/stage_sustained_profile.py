"""Opt-in sustained profiling; overlapping PI/RSP counters are not additive."""


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError('sustained profiler source drift: ' + old[:90])
    return s.replace(old, new, 1)


def stage(left, body):
    left = once(left, 'static uint32_t g3_stage_sd_begin, g3_stage_sd_overlap;', r'''static bool g3_prof_on;
static unsigned g3_prof_layer=E_LAYERS, g3_prof_stage=S_NSTAGE;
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
    uint32_t t=TICKS_READ(); rspq_wait();
    if (g3_prof_on) {
        uint32_t dt=TICKS_READ()-t; g3_prof_rsp_wait[g3_prof_layer][g3_prof_stage]+=dt;
        if (g3_prof_op<7) g3_prof_op_wait[g3_prof_layer][g3_prof_op]+=dt;
    }
}
''' + anchor)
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
                '    s->prepare_visits++;\n    g3_prof_layer=group*LAYERS_PER_GROUP+layer;\n    unsigned pidx = s->tok_pass++;')
    left = once(left, 'static bool stream_token_end(void *ctx, e_model *m) {',
                'static bool stream_token_end(void *ctx, e_model *m) {\n    g3_prof_layer=E_LAYERS;')
    body = once(body, '        uint64_t eng_begin=stream.engram_ticks;',
                '''        g3_prof_on=(pos>=127); g3_prof_layer=E_LAYERS; g3_prof_stage=S_NSTAGE;
        uint64_t pi_wait_begin=stream.pi_wait_ticks, pi_window_begin=stream.pi_window_ticks, pi_bytes_begin=stream.pi_bytes;
        uint64_t eng_begin=stream.engram_ticks;''')
    body = once(body, '        uint32_t elapsed=TICKS_READ()-t0;', '''        uint32_t elapsed=TICKS_READ()-t0;
        if (g3_prof_on) { g3_prof_pi_wait+=stream.pi_wait_ticks-pi_wait_begin;
          g3_prof_pi_window+=stream.pi_window_ticks-pi_window_begin; g3_prof_pi_bytes+=stream.pi_bytes-pi_bytes_begin; }
        g3_prof_on=false;''')
    start='    for (unsigned j=0;j<128;j++)\n        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,'
    end='    w7_log("T64BENCH,G3_SUSTAINED_DONE,'
    if body.count(start)!=1 or body.count(end)!=1: raise ValueError('profile telemetry source drift')
    a, r=body.split(start,1); _, b=r.split(end,1)
    body=a+r'''    for (unsigned j=0;j<128;j++)
        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,index=%u,input=%u,id=%u,crc=%08x\n",j,rec[j].in,rec[j].id,rec[j].crc);
    uint64_t total=0,sd_total=0,eng=0,model_total=0;
    for(unsigned j=0;j<128;j++) { total+=rec[j].total; sd_total+=rec[j].sd_job+rec[j].sd_pi_wait; eng+=rec[j].engram; model_total+=rec[j].model_stages; }
    w7_log("T64BENCH,G3_PROFILE_TOTAL,tokens=128,total_ticks=%llu,sd_ticks=%llu,engram_ticks=%llu,model_ticks=%llu\n",(unsigned long long)total,(unsigned long long)sd_total,(unsigned long long)eng,(unsigned long long)model_total);
    w7_log("T64BENCH,G3_PROFILE_IO,tokens=128,pi_bytes=%llu,pi_wait_ticks=%llu,pi_window_ticks=%llu,ticks_per_sec=%u\n",
           (unsigned long long)g3_prof_pi_bytes,(unsigned long long)g3_prof_pi_wait,(unsigned long long)g3_prof_pi_window,(unsigned)TICKS_PER_SECOND);
    for (unsigned layer=0;layer<=E_LAYERS;layer++) for (unsigned st=0;st<=S_NSTAGE;st++) {
        uint64_t t=st<S_NSTAGE ? g3_prof_stage_ticks[layer][st] : 0;
        uint64_t w=g3_prof_rsp_wait[layer][st];
        if (t || w) w7_log("T64BENCH,G3_PROFILE_STAGE,layer=%u,stage=%u,ticks=%llu,rsp_wait_ticks=%llu\n",layer,st,(unsigned long long)t,(unsigned long long)w);
    }
    w7_log("T64BENCH,G3_SUSTAINED_DONE,''' + b
    body = once(body, '    w7_log("T64BENCH,G3_SUSTAINED_DONE,', r'''    for (unsigned layer=0;layer<=E_LAYERS;layer++) for (unsigned op=0;op<7;op++)
        if (g3_prof_op_ticks[layer][op]) w7_log("T64BENCH,G3_PROFILE_OP,layer=%u,op=%u,ticks=%llu,rsp_wait_ticks=%llu\n",layer,op,(unsigned long long)g3_prof_op_ticks[layer][op],(unsigned long long)g3_prof_op_wait[layer][op]);
    w7_log("T64BENCH,G3_SUSTAINED_DONE,''')
    return left, body
