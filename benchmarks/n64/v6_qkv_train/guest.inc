#include <unistd.h>

typedef struct { unsigned open,len,join,idle,clear,status,ready; const cut *part; unsigned dst; } pi_row;
typedef struct { unsigned lo,hi,work; } work_row;
typedef struct {
    bool grouped,diagnostic;
    signed char owner[5],active;
    unsigned joined[N_BAND];
    unsigned qk,v,o,n,bytes,start,end;
    bool v1_hit,v3_hit;
    pi_row pi[LENS];
    work_row qwork[N_QK],vwork[4];
} run_state;
typedef struct { const cut *part; unsigned slot; pi_row *diag; } flight;
static _Alignas(64) struct {uint8_t before[64]; float values[64]; uint8_t after[64];} value_out[4];
static uint32_t act_before;

static uint8_t *cached(unsigned address)
{
    return (uint8_t *)(uintptr_t)(0x80000000u|address);
}
static volatile uint8_t *uncached(unsigned address)
{
    return (volatile uint8_t *)(uintptr_t)(0xa0000000u|address);
}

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
    for (unsigned i=0; i<5; ++i)
        data_cache_hit_writeback_invalidate(cached(landing[i]-TRAIN_GUARD),capacity[i]+2*TRAIN_GUARD);
    return true;
}

static unsigned complete(unsigned band)
{
    return (1u<<(first[band+1]-first[band]))-1;
}

static __attribute__((noinline,noclone)) flight open_piece(run_state *r, unsigned i, bool timed)
{
    const cut *p=&cuts[i];
    const unsigned slot=slot_for(p->band,r->grouped), dest=landing[slot]+p->off;
    if (r->active!=-1)
        fail("pi_owner");
    if (timed && r->n>=LENS)
        fail("extra_len");
    pi_row *d=timed && r->diagnostic ? &r->pi[r->n] : NULL;
    if (d) {
        d->part=p;
        d->dst=dest;
        d->open=count();
    }
    if (r->owner[slot]<0) {
        if (r->joined[p->band])
            fail("reopening_retired_band");
        r->owner[slot]=(signed char)p->band;
        if (is_v(p->band)) {
            data_cache_hit_invalidate(cached(dest-p->off),V_BYTES);
        } else {
            for (unsigned j=0; j<24; ++j)
                data_cache_hit_invalidate(cached(landing[slot]+j*sizeof(tile4)+Q4_DMA),
                                          sizeof(tile4)-Q4_DMA);
        }
    }
    if (r->owner[slot]!=(signed char)p->band ||
        r->joined[p->band]&(1u<<(i-first[p->band])))
        fail("piece_owner");
    r->active=(signed char)i;
    *PI_DRAM_ADDR=dest;
    *PI_CART_ADDR=TRAIN_CART+p->src;
    MEMORY_BARRIER();
    *PI_WR_LEN=p->n-1;
    MEMORY_BARRIER();
    if (d)
        d->len=count();
    if (timed) {
        ++r->n;
        r->bytes+=p->n;
    }
    return (flight){p,slot,d};
}

static __attribute__((noinline,noclone))
bool close_piece(run_state *r, flight f, bool sampled, unsigned status, unsigned sample_lo)
{
    unsigned start=f.diag ? (sampled ? sample_lo : count()) : 0;
    if (!sampled)
        status=*PI_STATUS;
    if (f.diag) {
        f.diag->join=start;
        f.diag->status=status;
    }
    if (status&3u) {
        if (sampled)
            fail("wait_at_checkpoint");
        const unsigned deadline=count();
        do {
            if (count()-deadline>TICKS_FROM_MS(250))
                fail("pi_timeout");
            status=*PI_STATUS;
        } while (status&3u);
    }
    if (f.diag)
        f.diag->idle=count();
    const unsigned i=(unsigned)(f.part-cuts);
    if ((status&4u) || r->active!=(signed char)i || r->owner[f.slot]!=(signed char)f.part->band)
        fail("pi_status");
    *PI_STATUS=2;
    MEMORY_BARRIER();
    r->active=-1;
    const unsigned b=f.part->band;
    r->joined[b]|=1u<<(i-first[b]);
    const bool ready=r->joined[b]==complete(b);
    if (f.diag) {
        f.diag->ready=ready;
        f.diag->clear=count();
    }
    return ready;
}

static void require_ready(run_state *r, unsigned b)
{
    if (r->joined[b]!=complete(b) || r->owner[slot_for(b,r->grouped)]!=(signed char)b)
        fail("reader_before_join");
}

static __attribute__((noinline,noclone)) void run_qk(run_state *r, unsigned b)
{
    require_ready(r,b);
    const unsigned slot=slot_for(b,r->grouped);
    if (r->qk&(1u<<b))
        fail("repeat_qk");
    live_q4=(const tile4 *)cached(landing[slot]);
    returned=raw_bands[b].words;
    actual=qk_out[b].words;
    if (r->diagnostic)
        r->qwork[b].lo=count();
    sweep(shapes[0],&dual4);
    if (r->diagnostic)
        r->qwork[b].hi=count();
    r->qk|=1u<<b;
    r->owner[slot]=-1;
}

static void store_v(run_state *r, unsigned b)
{
    // Pay the actual final write. All four vectors remain live at the fence.
    memcpy(value_out[b-V0].values,vmap.out,sizeof vmap.out);
    r->v|=1u<<(b-V0);
    if (r->diagnostic)
        r->vwork[b-V0].hi=count();
}

static __attribute__((noinline,noclone)) void control(run_state *r)
{
    for (unsigned b=1; b<N_QK; ++b) {
        const flight f=open_piece(r,first[b],true);
        run_qk(r,b-1);
        close_piece(r,f,false,0,0);
        for (unsigned i=first[b]+1; i<first[b+1]; ++i)
            close_piece(r,open_piece(r,i,true),false,0,0);
    }
    run_qk(r,N_QK-1);
    for (unsigned b=V0; b<=V3; ++b) {
        require_ready(r,b);
        const uint8_t *w=cached(landing[slot_for(b,false)]);
        flight f=open_piece(r,first[b+1],true);
        bool hit=false;
        const unsigned lo=r->diagnostic ? count() : 0;
        if (r->diagnostic)
            r->vwork[b-V0].lo=lo;
        project_stripe(w,vmap.out);
        const unsigned first_work=r->diagnostic ? count()-lo : 0;
        if (b==V0 || b==V2) {
            const unsigned sample_lo=r->diagnostic ? count() : 0;
            const unsigned status=*PI_STATUS;
            if (status&4u)
                fail("checkpoint_status");
            hit=!(status&3u);
            if (hit) {
                close_piece(r,f,true,status,sample_lo);
                f=open_piece(r,first[b+1]+1,true);
            }
            if (b==V0)
                r->v1_hit=hit;
            else
                r->v3_hit=hit;
        }
        const unsigned second_lo=r->diagnostic ? count() : 0;
        project_stripe(w+V_BYTES/2,vmap.out+STRIPE);
        if (r->diagnostic)
            r->vwork[b-V0].work=first_work+count()-second_lo;
        store_v(r,b);
        close_piece(r,f,false,0,0);
        if (!hit && first[b+2]-first[b+1]==2)
            close_piece(r,open_piece(r,first[b+1]+1,true),false,0,0);
    }
}

static __attribute__((noinline,noclone)) void grouped_train(run_state *r)
{
    for (unsigned b=V0; b<=V3; ++b) {
        require_ready(r,b);
        const uint8_t *w=cached(landing[slot_for(b,true)]);
        work_row *d=r->diagnostic ? &r->vwork[b-V0] : NULL;
        for (unsigned segment=0; segment<6; ++segment) {
            const flight f=open_piece(r,train[(b-V0)*6+segment],true);
            const unsigned stripe=segment/3;
            const unsigned lo=d ? count() : 0;
            if (d && !segment)
                d->lo=lo;
            project_groups(w+stripe*V_BYTES/2,vmap.out+stripe*STRIPE,(segment%3)*8);
            if (d)
                d->work+=count()-lo;
            const bool ready=close_piece(r,f,false,0,0);
            if (b==V0 && segment==0)
                run_qk(r,0);
            if (ready && f.part->band<N_QK)
                run_qk(r,f.part->band);
        }
        store_v(r,b);
    }
}

static void start_case(run_state *r, char arm, bool diagnostic)
{
    *r=(run_state){.grouped=arm=='t',.diagnostic=diagnostic,.owner={-1,-1,-1,-1,-1},.active=-1};
    for (unsigned i=0; i<5; ++i)
        memset((void *)uncached(landing[i]-TRAIN_GUARD),0xa5,capacity[i]+2*TRAIN_GUARD);
    memset(raw_bands,0xa5,sizeof raw_bands);
    memset(qk_out,0xa5,sizeof qk_out);
    memset(value_out,0xa5,sizeof value_out);
    for (unsigned b=0; b<N_QK; ++b)
        memset(qk_out[b].words,0,sizeof qk_out[b].words);
    data_cache_hit_writeback_invalidate(raw_bands,sizeof raw_bands);
    data_cache_hit_writeback_invalidate(&vmap,sizeof vmap);
    poison_dmem();
    submit(CONST_AT,q4_const,sizeof q4_const,false);
    wait_sp(DMA_FLAGS,0);
    open_profile();
    *PI_STATUS=2;
    close_piece(r,open_piece(r,first[V0],false),false,0,0);
    close_piece(r,open_piece(r,first[0],false),false,0,0);
    if (!close_profile())
        fail("preload_restore");
}

static __attribute__((noinline,noclone)) void run_case(run_state *r)
{
    if (!profile_pi_idle())
        fail("case_pi");
    r->start=count();
    if (r->grouped)
        grouped_train(r);
    else
        control(r);
    require_ready(r,O0);
    r->o=1;
    r->end=count();
    if (r->qk!=QK_MASK || r->v!=V_MASK || r->n!=LENS || r->bytes!=BYTES)
        fail("endpoint");
}

static unsigned check_guard(const uint8_t *p,unsigned n)
{
    unsigned bad=0;
    for (unsigned j=0;j<n;++j)
        bad+=p[j]!=0xa5;
    return bad;
}

static void report(unsigned id, const run_state *r, bool restored)
{
    unsigned raw=0,qk=0,v=0,guards=0,bytes=0;
    const shape p=shapes[0];
    const unsigned dmem=dmem_check(p,&dual4,tile_count(p));
    for (unsigned b=0; b<N_QK; ++b) {
        k_fixture(p,b);
        reference(p);
        returned=raw_bands[b].words;
        actual=qk_out[b].words;
        const checks c=verify(p);
        raw+=c.raw;
        qk+=c.logits;
        guards+=c.guards+check_guard(qk_out[b].before,64)+check_guard(qk_out[b].after,64);
    }
    for (unsigned b=V0; b<=V3; ++b) {
        v+=verify_v(b,value_out[b-V0].values);
        guards+=check_guard(value_out[b-V0].before,64)+check_guard(value_out[b-V0].after,64);
    }
    k_fixture(p,O0);
    for (unsigned s=0; s<5; ++s) {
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
    debugf("V6QT,CASE,id=%u,arm=%c,diag=%u,start=%u,end=%u,lens=%u,bytes=%u,qk_mask=0x%04x,"
           "v_mask=0x%x,o_ready=%u,v1_hit=%u,v3_hit=%u\n",
           id,arms[id],r->diagnostic,r->start,r->end,r->n,r->bytes,r->qk,r->v,r->o,r->v1_hit,r->v3_hit);
    if (r->diagnostic) {
        for (unsigned i=0;i<r->n;++i) {
            const pi_row d=r->pi[i];
            debugf("V6QT,PI,id=%u,seq=%u,band=%u,off=%u,src=0x%08x,dst=0x%08x,bytes=%u,wr=%u,"
                   "open=%u,len=%u,join=%u,idle=%u,clear=%u,status=0x%08x,ready=%u\n",
                   id,i,d.part->band,d.part->off,TRAIN_CART+d.part->src,d.dst,d.part->n,d.part->n-1,
                   d.open,d.len,d.join,d.idle,d.clear,d.status,d.ready);
        }
        for (unsigned b=0;b<N_QK;++b)
            debugf("V6QT,QK,id=%u,band=%u,lo=%u,hi=%u\n",id,b,r->qwork[b].lo,r->qwork[b].hi);
        for (unsigned b=0;b<4;++b)
            debugf("V6QT,V,id=%u,band=%u,lo=%u,hi=%u,work=%u\n",
                   id,V0+b,r->vwork[b].lo,r->vwork[b].hi,r->vwork[b].work);
    }
    const bool ok=restored && !(raw|qk|v|bytes|guards|dmem);
    debugf("V6QT,CHECK,id=%u,raw_bad=%u,qk_bad=%u,v_bad=%u,bytes_bad=%u,guard_bad=%u,dmem_bad=%u,ok=%u\n",
           id,raw,qk,v,bytes,guards,dmem,ok);
    if (!ok)
        fail("oracle");
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_qkv_train","v6qt28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 QKV train"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR|SP_WSTATUS_CLEAR_SSTEP;
    if (!geometry() || !claim() || !pipe_profile_init())
        fail("setup");
    const shape p=shapes[0];
    unsigned exceptions_seen;
    k_fixture(p,0);
    if (!classify_band(p,2,&exceptions_seen))
        fail("scales");
    selective_scale=true;
    prepare(p);
    set_value_fixture();
    data_cache_hit_writeback(acts4,sizeof acts4);
    act_before=digest(acts4,sizeof acts4,0);
    submit(0x1000,q4_start,(unsigned)(q4_end-q4_start),false);
    wait_sp(DMA_FLAGS,0);
    debugf("V6QT,BOOT,build=v6qt28,memory=%u,schema=1,cases=10\n",(unsigned)get_memory_size());
    debugf("V6QT,PLAN,arms=%s,diag_first=8,layer=3,live=34,qk=16,v=4,groups=8,lens=24,bytes=611328\n",arms);
    for (unsigned id=0;id<CASES;++id) {
        static run_state state;
        start_case(&state,arms[id],id>=8);
        open_profile();
        run_case(&state);
        const bool restored=close_profile();
        all_restored &= restored;
        report(id,&state,restored);
    }
    t64_status_update(&(t64_status_data){.phase="Done",.verification="PASS"});
    debugf("V6QT,END,mode=%s,cases=10,errors=0,restored=%u\n",pipe_profile_mode(),all_restored);
    hold();
}
