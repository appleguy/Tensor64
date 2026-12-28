typedef struct {
    unsigned q_lo,q_hi,v_lo,v_hi,pi_lo,pi_hi,q_status,v_status,seed;
} pre_row;

typedef struct {
    const float *q,*k,*v;
    const tile4 *o;
    unsigned ready;
} output_view;

static output_view published;
static pre_row pre;
static unsigned lease_start,lease_land_end,lease_scratch_end;
static uint16_t expected_o_meta[24][16];
static const char policies[]="frrfrffrfr";
_Static_assert(sizeof policies==CASES+1,"case policy");

static bool claim(void)
{
    const unsigned low=0x27df00-TRAIN_GUARD, limit=0x65cb40;
    const unsigned vi=*(volatile uint32_t *)0xa4400004u;
    void *before=sbrk(0);
    const unsigned start=PhysicalAddr(before);
    if (get_memory_size()!=8388608 || !vi || vi+320u*512u*4u>low ||
        before==(void *)-1 || start>low)
        return false;
    if (sbrk((intptr_t)(limit-start))!=before || PhysicalAddr(sbrk(0))!=limit)
        return false;
    lease_start=count();
    for (unsigned i=0;i<5;++i)
        data_cache_hit_writeback_invalidate(cached(landing[i]-TRAIN_GUARD),capacity[i]+2*TRAIN_GUARD);
    lease_land_end=count();
    data_cache_hit_writeback_invalidate(cached(SCRATCH),SCRATCH_END-SCRATCH);
    lease_scratch_end=count();
    return true;
}

static __attribute__((noinline,noclone)) void weight_invalidate(unsigned band, unsigned slot, bool full)
{
    if (is_v(band)) {
        data_cache_hit_invalidate(cached(landing[slot]),full ? V_BYTES : 8192);
    } else {
        for (unsigned j=0;j<24;++j)
            data_cache_hit_invalidate(cached(landing[slot]+j*sizeof(tile4)+Q4_DMA),
                                      sizeof(tile4)-Q4_DMA);
    }
}

/* Seed conflicting clean input tags over the incumbent bytes. Seed 1 replaces
 * V0's shared indices with Q0's 48 trailer lines, stressing both masks. */
static void seed_clean(unsigned seed)
{
    const volatile uint32_t *v=(const volatile uint32_t *)cached(landing[4]);
    for (unsigned j=0;j<8192/4;j+=4)
        (void)v[j];
    if (seed) {
        const volatile tile4 *q=(const volatile tile4 *)cached(landing[0]);
        for (unsigned j=0;j<24;++j) {
            (void)q[j].halves[Q4_DMA/2];
            (void)q[j].halves[Q4_DMA/2+8];
        }
    }
    MEMORY_BARRIER();
}

static void cached_poison(unsigned addr,unsigned n)
{
    memset(cached(addr),0xa5,n);
    data_cache_hit_writeback_invalidate(cached(addr),n);
}

static void start_owned(run_state *r, bool full, bool diagnostic, unsigned seed)
{
    *r=(run_state){.grouped=true,.diagnostic=diagnostic,.full=full,.owner={-1,-1,-1,-1,-1},.active=-1};
    published=(output_view){0};
    for (unsigned i=0;i<5;++i)
        memset((void *)uncached(landing[i]-TRAIN_GUARD),0xa5,capacity[i]+2*TRAIN_GUARD);
    cached_poison(QK_OUT-64,N_QK*ROWS*sizeof(float)+128);
    cached_poison(V_OUT-64,4*ROWS*sizeof(float)+128);
    cached_poison(RAW-64,RAW_LEASE+128);
    data_cache_hit_writeback_invalidate(&vmap,sizeof vmap);
    poison_dmem();
    submit(CONST_AT,q4_const,sizeof q4_const,false);
    wait_sp(DMA_FLAGS,0);
    pre=(pre_row){.seed=seed};
    open_profile();
    *PI_STATUS=2;
    seed_clean(seed);
    pre.v_lo=count();
    weight_invalidate(V0,4,full);
    pre.v_hi=count();
    pre.q_lo=count();
    weight_invalidate(0,0,full);
    pre.q_hi=count();
    pre.pi_lo=count();
    flight v=open_piece(r,first[V0],false);
    pre.v_status=*PI_STATUS;
    close_piece(r,v,false,0,0);
    flight q=open_piece(r,first[0],false);
    pre.q_status=*PI_STATUS;
    close_piece(r,q,false,0,0);
    pre.pi_hi=count();
    if ((pre.q_status|pre.v_status)&4u || !close_profile())
        fail("preload_restore");
}

static __attribute__((noinline,noclone)) void run_case(run_state *r)
{
    if (!profile_pi_idle())
        fail("case_pi");
    r->start=count();
    grouped_train(r);
    require_ready(r,O0);
    r->o=1;
    const float *q=(const float *)cached(QK_OUT);
    published=(output_view){q,q+12*ROWS,(const float *)cached(V_OUT),
                            (const tile4 *)cached(landing[0]),0};
    MEMORY_BARRIER();
    published.ready=1;
    MEMORY_BARRIER();
    r->end=count();
    if (r->qk!=QK_MASK || r->v!=V_MASK || r->n!=LENS || r->bytes!=BYTES ||
        r->weight_lines!=(r->full ? FULL_LINES : 0))
        fail("endpoint");
}

static unsigned check_guard(const uint8_t *p,unsigned n)
{
    unsigned bad=0;
    for (unsigned j=0;j<n;++j)
        bad+=p[j]!=0xa5;
    return bad;
}

static unsigned raw_guards(void)
{
    return check_guard(cached(RAW-64),64)+check_guard(cached(RAW+RAW_LEASE),64);
}

static void preflight(void)
{
    static run_state state;
    start_owned(&state,true,false,1);
    run_qk(&state,0);
    k_fixture(shapes[0],0);
    reference(shapes[0]);
    checks c=verify(shapes[0]);
    const unsigned guard=c.guards+raw_guards();
    const bool ok=!(c.raw|c.logits|guard);
    debugf("V6QO,PREFLIGHT,raw_words=384,raw_bad=%u,guard_bad=%u,ok=%u\n",c.raw,guard,ok);
    if (!ok)
        fail("preflight");
}

/* First post-wall consumer of O0 uses the production cached alias. */
static unsigned o_meta_check(void)
{
    const volatile tile4 *p=(const volatile tile4 *)published.o;
    unsigned bad=0;
    for (unsigned j=0;j<24;++j)
        for (unsigned k=0;k<16;++k)
            bad+=p[j].halves[Q4_DMA/2+k]!=expected_o_meta[j][k];
    return bad;
}

static void preload_oracle(void)
{
    k_fixture(shapes[0],O0);
    for (unsigned j=0;j<24;++j)
        for (unsigned k=0;k<16;++k)
            expected_o_meta[j][k]=packed.q4[j].halves[Q4_DMA/2+k];
}

static void report_owned(unsigned id, const run_state *r, bool restored, unsigned o_meta)
{
    const shape p=shapes[0];
    unsigned raw=0,qk=0,v=0,bytes=0,guards=raw_guards();
    const unsigned dmem=dmem_check(p,&dual4,tile_count(p));
    const float *q=(const float *)cached(QK_OUT), *result=(const float *)cached(V_OUT);
    const unsigned out_ready=published.ready && published.q==q && published.k==q+12*ROWS &&
                             published.v==result && published.o==(const tile4 *)cached(landing[0]);
    for (unsigned b=0;b<N_QK;++b) {
        k_fixture(p,b);
        reference(p);
        actual=(float *)q+b*ROWS;
        if (b==N_QK-1) {
            checks c=verify(p);
            raw=c.raw;
            guards+=c.guards;
            qk+=c.logits;
        } else {
            for (unsigned j=0;j<ROWS;++j)
                qk+=bits(actual[j])!=bits(expected[j]);
        }
    }
    for (unsigned b=V0;b<=V3;++b)
        v+=verify_v(b,result+(b-V0)*ROWS);
    guards+=check_guard(cached(QK_OUT-64),64)+check_guard(cached(QK_OUT+N_QK*ROWS*sizeof(float)),64);
    guards+=check_guard(cached(V_OUT-64),64)+check_guard(cached(V_OUT+4*ROWS*sizeof(float)),64);
    k_fixture(p,O0);
    for (unsigned s=0;s<5;++s) {
        const unsigned addr=landing[s], b=(unsigned)r->owner[s];
        const volatile uint8_t *before=uncached(addr-TRAIN_GUARD);
        const volatile uint8_t *after=uncached(addr+capacity[s]);
        for (unsigned j=0;j<TRAIN_GUARD;++j)
            guards+=(before[j]!=0xa5)+(after[j]!=0xa5);
        const volatile uint8_t *data=uncached(addr);
        if (b!=O0 && !is_v(b))
            fail("final_owner");
        for (unsigned j=0;j<size_for(b);++j)
            bytes+=data[j]!=expected_byte(b,j);
        for (unsigned j=size_for(b);j<capacity[s];++j)
            guards+=data[j]!=0xa5;
    }
    bytes+=digest((const void *)uncached(PhysicalAddr(acts4)),sizeof acts4,0)!=act_before;
    for (unsigned i=0;i<256;++i)
        bytes+=bits(byte_float[i])!=bits((float)((int)i-(i>=128?256:0)));
    for (unsigned s=0;s<3;++s)
        for (unsigned j=0;j<K;++j)
            bytes+=bits(vmap.x[s*K+j])!=bits(inputs[s][j]);
    guards+=check_guard(vmap.middle,sizeof vmap.middle)+check_guard(vmap.high,sizeof vmap.high)
        +check_guard(vmap.guard,sizeof vmap.guard);
    emit_profile(id,restored);
    debugf("V6QO,PRE,id=%u,seed=%u,q_lo=%u,q_hi=%u,v_lo=%u,v_hi=%u,pi_lo=%u,pi_hi=%u,"
           "q_status=0x%08x,v_status=0x%08x,q_lines=%u,v_lines=%u\n",
           id,pre.seed,pre.q_lo,pre.q_hi,pre.v_lo,pre.v_hi,pre.pi_lo,pre.pi_hi,pre.q_status,pre.v_status,
           Q_LINES,r->full ? V_LINES : V_MIN_LINES);
    debugf("V6QO,CASE,id=%u,arm=%c,diag=%u,start=%u,end=%u,lens=%u,bytes=%u,qk_mask=0x%04x,"
           "v_mask=0x%x,o_ready=%u,out_ready=%u,weight_lines=%u\n",
           id,policies[id],r->diagnostic,r->start,r->end,r->n,r->bytes,r->qk,r->v,r->o,out_ready,r->weight_lines);
    emit_owned_diagnostics(id,r);
    const bool ok=restored && out_ready && !(raw|qk|v|bytes|guards|dmem|o_meta);
    debugf("V6QO,CHECK,id=%u,raw_bad=%u,qk_bad=%u,v_bad=%u,bytes_bad=%u,guard_bad=%u,dmem_bad=%u,o_meta_bad=%u,ok=%u\n",
           id,raw,qk,v,bytes,guards,dmem,o_meta,ok);
    if (!ok)
        fail("oracle");
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_qkv_owned","v6qo28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 QKV owned"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    if (!geometry() || !owned_geometry() || !claim() || !pipe_profile_init())
        fail("setup");
    const shape p=shapes[0];
    unsigned exceptions_seen;
    preload_oracle();
    k_fixture(p,0);
    if (!classify_band(p,2,&exceptions_seen))
        fail("scales");
    selective_scale=true;
    prepare(p);
    set_value_fixture();
    data_cache_hit_writeback(acts4,sizeof acts4);
    act_before=digest((const void *)uncached(PhysicalAddr(acts4)),sizeof acts4,0);
    submit(0x1000,q4_start,(unsigned)(q4_end-q4_start),false);
    wait_sp(DMA_FLAGS,0);
    debugf("V6QO,BOOT,build=v6qo28,memory=%u,schema=1,cases=10\n",(unsigned)get_memory_size());
    debugf("V6QO,PLAN,arms=%s,diag_first=8,layer=3,live=34,qk=16,v=4,groups=8,lens=24,bytes=611328\n",policies);
    debugf("V6QO,LEASE,start=%u,land_end=%u,scratch_end=%u,land_lines=%u,scratch_lines=%u\n",
           lease_start,lease_land_end,lease_scratch_end,LAND_LINES,SCRATCH_LINES);
    preflight();
    for (unsigned id=0;id<CASES;++id) {
        static run_state state;
        start_owned(&state,policies[id]=='f',id>=8,id>=8 ? 1 : id/4);
        open_profile();
        run_case(&state);
        const unsigned o_meta=o_meta_check();
        const bool restored=close_profile();
        all_restored &= restored;
        report_owned(id,&state,restored,o_meta);
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification="PASS"});
    debugf("V6QO,END,mode=%s,cases=10,errors=0,restored=%u\n",pipe_profile_mode(),all_restored);
    hold();
}
