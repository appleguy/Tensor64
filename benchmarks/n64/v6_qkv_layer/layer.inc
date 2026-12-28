_Static_assert(SCORES-64>=QK_OUT+N_QK*ROWS*sizeof(float)+64 &&
               SCORES+3*CAP*sizeof(float)+64<=V_OUT-64,"score scratch in guarded gap");
_Static_assert(KV_LOW>=0x0fd3e0 && KV_LOW+sizeof(block_kv)<=0x27d3e0 &&
               KV_LOW+sizeof(block_kv)<0x27dec0,"L3 low expanded KV");

static void seed_layer(void)
{
    memset(cached(KV_LOW-64),0xa5,64);
    memset(cached(KV_LOW+sizeof(block_kv)),0xa5,64);
    seed_history((block_kv *)cached(KV_LOW));
    data_cache_hit_writeback_invalidate(cached(KV_LOW-64),sizeof(block_kv)+128);
    cached_poison(SCORES-64,3*CAP*sizeof(float)+128);
}

static unsigned check_landings(void)
{
    unsigned bad=0;
    for (unsigned slot=0;slot<5;++slot) {
        const unsigned band=slot==4 ? V0 : O0+8+slot;
        if (band!=V0)
            k_fixture(shapes[0],band);
        const volatile uint8_t *data=uncached(landing[slot]);
        for (unsigned i=0;i<size_for(band);++i)
            bad+=data[i]!=expected_byte(band,i);
        for (unsigned i=size_for(band);i<capacity[slot];++i)
            bad+=data[i]!=v_byte(i,V0+slot);
        for (unsigned i=capacity[slot];i<capacity[slot]+64;++i)
            bad+=data[i]!=0xa5;
        for (unsigned i=1;i<=64;++i)
            bad+=data[-(int)i]!=0xa5;
    }
    return bad;
}

typedef struct { unsigned act_lo,act_hi,phase_lo,phase_hi; } setup_row;

static setup_row setup(void)
{
    setup_row row;
    k_fixture(shapes[0],0);
    row.act_lo=count();
    memcpy(vmap.x,inputs,sizeof vmap.x);
    prepare_from(shapes[0],(const float (*)[K])vmap.x);
    data_cache_hit_writeback(acts4,sizeof acts4);
    row.act_hi=count();
    row.phase_lo=count();
    build_phase(LIVE-1);
    row.phase_hi=count();
    return row;
}

static void report_layer(unsigned id,const run_state *r,const timeline *time,setup_row setup_time,bool restored)
{
    const float *q=(const float *)cached(QK_OUT), *v=(const float *)cached(V_OUT);
    const unsigned qkv_bad=float_bad(q+12*ROWS,k_ref,KV*WIDTH)+float_bad(v,v_ref,KV*WIDTH);
    const unsigned attn_bad=float_bad(vmap.x,attn_ref,D);
    const unsigned kv_bad=history_bad((const block_kv *)cached(KV_LOW));
    const unsigned o_bad=float_bad(q,o_ref,D);
    const unsigned dmem=dmem_check(shapes[0],&dual4,tile_count(shapes[0]));
    k_fixture(shapes[0],O0+11);
    output_reference(shapes[0],(const float (*)[K])attn_ref);
    const checks raw=verify(shapes[0]);
    unsigned guard=raw.guards+raw_guards();
    guard+=check_guard(cached(QK_OUT-64),64)+check_guard(cached(QK_OUT+N_QK*ROWS*sizeof(float)),64);
    guard+=check_guard(cached(V_OUT-64),64)+check_guard(cached(V_OUT+4*ROWS*sizeof(float)),64);
    guard+=check_guard(cached(SCORES-64),64)+check_guard(cached(SCORES+3*CAP*sizeof(float)),64);
    guard+=check_guard(cached(KV_LOW-64),64)+check_guard(cached(KV_LOW+sizeof(block_kv)),64);
    guard+=check_guard(vmap.middle,sizeof vmap.middle)+check_guard(vmap.high,sizeof vmap.high)
        +check_guard(vmap.guard,sizeof vmap.guard);
    const unsigned bytes_bad=check_landings();
    const bool ok=restored && !(qkv_bad|attn_bad|kv_bad|o_bad|dmem|raw.raw|raw.logits|guard|bytes_bad);
    emit_profile(id,restored);
    debugf("V6QL,PRE,id=%u,seed=%u,q_lo=%u,q_hi=%u,v_lo=%u,v_hi=%u,pi_lo=%u,pi_hi=%u,"
           "q_status=0x%08x,v_status=0x%08x,q_lines=%u,v_lines=%u\n",
           id,pre.seed,pre.q_lo,pre.q_hi,pre.v_lo,pre.v_hi,pre.pi_lo,pre.pi_hi,pre.q_status,pre.v_status,
           Q_LINES,r->full ? V_LINES : V_MIN_LINES);
    debugf("V6QL,SETUP,id=%u,act_lo=%u,act_hi=%u,const_lo=%u,const_hi=%u,phase_lo=%u,phase_hi=%u\n",
           id,setup_time.act_lo,setup_time.act_hi,const_lo,const_hi,setup_time.phase_lo,setup_time.phase_hi);
    debugf("V6QL,CASE,id=%u,arm=%c,diag=%u,start=%u,qkv_end=%u,end=%u,qkv_lens=%u,qkv_bytes=%u,"
           "o_lens=%u,o_bytes=%u,qk_mask=0x%04x,v_mask=0x%x,o_mask=0x%03x,weight_lines=%u,o_lines=%u\n",
           id,policies[id],r->diagnostic,r->start,time->qkv_end,r->end,TRAIN_LENS,BYTES,LENS-TRAIN_LENS,
           O_BYTES,r->qk,r->v,time->o_mask,r->weight_lines,r->o_lines);
    debugf("V6QL,PHASE,id=%u,rope=%u,append=%u,attention=%u,attention_end=%u,prep=%u,prep_end=%u,o=%u\n",
           id,time->rope,time->append,time->attention,time->attention_end,time->prep,time->prep_end,time->o);
    emit_owned_diagnostics(id,r);
    if (r->diagnostic)
        for (unsigned i=0;i<12;++i)
            debugf("V6QL,O,id=%u,band=%u,lo=%u,hi=%u\n",id,i,time->work[i].lo,time->work[i].hi);
    debugf("V6QL,CHECK,id=%u,raw_bad=%u,qkv_bad=%u,kv_bad=%u,attn_bad=%u,o_bad=%u,"
           "bytes_bad=%u,guard_bad=%u,dmem_bad=%u,ok=%u\n",
           id,raw.raw,qkv_bad,kv_bad,attn_bad,o_bad+raw.logits,bytes_bad,guard,dmem,ok);
    if (!ok)
        fail("layer_oracle");
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_qkv_layer","v6ql28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 ordered layer"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    if (!geometry() || !owned_geometry() || !claim() || !pipe_profile_init())
        fail("setup");
    const shape p=shapes[0];
    unsigned exceptions_seen;
    k_fixture(p,0);
    set_value_fixture();
    init_frequency();
    build_phase(LIVE-1);
    oracle_layer();
    k_fixture(p,0);
    if (!classify_band(p,2,&exceptions_seen) || exceptions_seen)
        fail("scales");
    selective_scale=true;
    prepare_from(p,(const float (*)[K])vmap.x);
    data_cache_hit_writeback(acts4,sizeof acts4);
    submit(0x1000,q4_start,(unsigned)(q4_end-q4_start),false);
    wait_sp(DMA_FLAGS,0);
    debugf("V6QL,BOOT,build=v6ql28,memory=%u,schema=1,cases=10\n",(unsigned)get_memory_size());
    debugf("V6QL,PLAN,arms=%s,diag_first=8,layer=3,live=%u,qkv_lens=%u,qkv_bytes=%u,o_lens=%u,o_bytes=%u\n",
           policies,LIVE,TRAIN_LENS,BYTES,LENS-TRAIN_LENS,O_BYTES);
    debugf("V6QL,LEASE,start=%u,land_end=%u,scratch_end=%u,land_lines=%u,scratch_lines=%u\n",
           lease_start,lease_land_end,lease_scratch_end,LAND_LINES,SCRATCH_LINES);
    preflight();
    for (unsigned id=0;id<CASES;++id) {
        static run_state state;
        timeline time={0};
        seed_layer();
        const setup_row stamps=setup();
        start_owned(&state,policies[id]=='f',id>=8,id>=8 ? 1 : id/4);
        open_profile();
        run_case(&state,&time);
        const bool restored=close_profile();
        all_restored &= restored;
        report_layer(id,&state,&time,stamps,restored);
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification="PASS"});
    debugf("V6QL,END,mode=%s,cases=10,errors=0,restored=%u\n",pipe_profile_mode(),all_restored);
    hold();
}
