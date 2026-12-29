/* One already selected expert, preloaded operands. Only the last up projection
 * is reissued before each window, to give both arms identical Q4 residency. */
enum { TIMED_CASES=4, RUNS=4 };
static unsigned used,boot_tuple;
static float gate_ref[512],up_ref[512],cpu_act[512],cpu_down[64],gate[512];
static _Alignas(16) uint8_t warm[28416];
static struct tb_pk_input down;
static struct { unsigned lo[4]; float x[512]; unsigned hi[4]; } work;
static struct { unsigned lo[4]; float x[64]; unsigned hi[4]; } out;
static struct measurement {
    unsigned probe,act,ready,project,end,mid,after,ax,dx,adiff,ddiff,amax,dmax;
    unsigned pack,load,stage,launch,wait,ret,fold;
} samples[TIMED_CASES][RUNS];

static void emit(void)
{
    for (unsigned i=0;i<used;++i) for (unsigned j=0;j<RUNS;++j) {
        struct measurement *m=&samples[i][j];
        debugf("TBSW,CASE,i=%u,j=%u,rsp=%u,mid=%u,after=%u,probe=%u,act=%u,ready=%u,project=%u,end=%u,ax=0x%08x,dx=0x%08x,adiff=%u,ddiff=%u,amax=0x%08x,dmax=0x%08x\n",
               i,j,(unsigned)(j==1||j==2),m->mid,m->after,m->probe,m->act,m->ready,m->project,m->end,
               m->ax,m->dx,m->adiff,m->ddiff,m->amax,m->dmax);
        debugf("TBSW,SP,i=%u,j=%u,pack=%u,load=%u,stage=%u,launch=%u,wait=%u,ret=%u,fold=%u\n",
               i,j,m->pack,m->load,m->stage,m->launch,m->wait,m->ret,m->fold);
    }
}
/* HANDBACK */

static void setup(void)
{
    for (unsigned i=0;i<16;++i) {
        shape p={"input",64,3,1,0};
        band=i;
        make_fixture(p);
        repack(p);
        const uint8_t *payload=trailers(p,TB_PK_Q4);
        reference(p);
        memcpy((i<8?gate_ref:up_ref)+64*(i%8),expected,256);
        if (i==15) {
            memcpy(warm,payload,sizeof warm);
            data_cache_hit_writeback(warm,sizeof warm);
            if (!tb_pk_prepare(&prepared,TB_PK_Q4,inputs[0],768)) finish_guest(1);
        }
    }
}

static void trial(unsigned i,unsigned j)
{
    bool half=i&1, reject=i>=2, rsp=j==1 || j==2;
    struct measurement *m=&samples[i][j];
    shape p={"down",64,2,1,half};
    enum tb_pk_format fmt=half?TB_PK_Q6_HALF:TB_PK_Q4;
    band=16;
    make_fixture(p);
    repack(p);
    const uint8_t *payload=trailers(p,fmt);
    unsigned n=half?26880:18944;
    data_cache_hit_writeback(payload,n);
    memset(&out,0xa5,sizeof out);
    memset(&work,0xa5,sizeof work);
    memcpy(gate,gate_ref,sizeof gate);
    memcpy(work.x,up_ref,sizeof up_ref);
    if (reject) { gate[511]=128.f; work.x[511]=0.25f; }
    if (sp.loaded || !tb_pk_project(&sp,&prepared,warm,sizeof warm,64,result.output)
        || sp.loaded!=1 || memcmp(result.output,up_ref+448,256)) finish_guest(1);
    unsigned resets=sc64aux_pi_reset_count();
    unsigned start=tbpt_count();
    if (rsp) {
        enum tb_pk_sw_result r=tb_pk_swiglu(&sp,gate,work.x);
        m->probe=tbpt_count()-start;
        if (r!=(reject?TB_PK_SW_CPU:TB_PK_SW_OK)) finish_guest(1);
        if (r==TB_PK_SW_CPU) activate(gate,work.x);
    } else activate(gate,work.x);
    m->act=tbpt_count()-start;
    m->mid=sp.loaded;
    if (!tb_pk_prepare(&down,fmt,work.x,512)) finish_guest(1);
    m->ready=tbpt_count()-start;
    if (!tb_pk_project(&sp,&down,payload,n,64,out.x)) finish_guest(1);
    m->project=tbpt_count()-start;
    m->after=sp.loaded;
    if (!tb_pk_drain(&sp)) finish_guest(1);
    m->end=tbpt_count()-start;
    if (sp.loaded || sp.failed || m->mid!=((rsp&&!reject)?6:1) || m->after!=(half?2:1)
        || timing_tuple()!=boot_tuple || (*PI_STATUS&7u) || resets!=sc64aux_pi_reset_count())
        finish_guest(1);
    if (rsp && !reject) {
        struct tb_pk_sw_stamps s=tb_pk_sw_times;
        m->pack=s.prepared-s.start;
        m->load=s.loaded-s.prepared;
        m->stage=s.staged-s.loaded;
        m->launch=s.launched-s.staged;
        m->wait=s.halted-s.launched;
        m->ret=s.returned-s.halted;
        m->fold=s.end-s.returned;
    }
    memcpy(inputs,work.x,sizeof work.x);
    reference(p);
    if (memcmp(expected,out.x,sizeof out.x)) finish_guest(1);
    if (!j) {
        memcpy(cpu_act,work.x,sizeof work.x);
        memcpy(cpu_down,out.x,sizeof out.x);
    }
    for (unsigned k=0;k<512;++k) {
        if (!isfinite(work.x[k])) finish_guest(1);
        m->ax=m->ax*33u+bits(work.x[k]);
        m->adiff+=bits(work.x[k])!=bits(cpu_act[k]);
        unsigned gap=bits(fabsf(work.x[k]-cpu_act[k]));
        if (gap>m->amax) m->amax=gap;
        if (k>=64) continue;
        if (!isfinite(out.x[k])) finish_guest(1);
        m->dx=m->dx*33u+bits(out.x[k]);
        m->ddiff+=bits(out.x[k])!=bits(cpu_down[k]);
        gap=bits(fabsf(out.x[k]-cpu_down[k]));
        if (gap>m->dmax) m->dmax=gap;
    }
    if ((!rsp || reject) && (m->adiff || m->ddiff)) finish_guest(1);
    for (unsigned k=0;k<4;++k)
        if (out.lo[k]!=0xa5a5a5a5u || out.hi[k]!=0xa5a5a5a5u ||
            work.lo[k]!=0xa5a5a5a5u || work.hi[k]!=0xa5a5a5a5u) finish_guest(1);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("tinybrain_sync_swiglu","tbsw28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Sync SwiGLU"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    boot_tuple=timing_tuple();
    if (boot_tuple!=0x03071240u || (*PI_STATUS&7u)) finish_guest(1);
    setup();
    for (;used<TIMED_CASES;++used)
        for (unsigned j=0;j<RUNS;++j) trial(used,j);
    finish_guest(0);
}
