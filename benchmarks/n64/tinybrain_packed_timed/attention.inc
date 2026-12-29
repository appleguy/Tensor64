static unsigned smticks, smcalls;
static void measured_softmax(float *s, int n)
{
    unsigned a=tbpt_count();
    softmax(s,n);
    smticks+=tbpt_count()-a;
    ++smcalls;
}
#define softmax measured_softmax
/* READER */
#undef softmax
/* REFERENCES */

enum { TIMED_CASES=2, RUNS=4 };
static unsigned boot_tuple, used;
static struct measure {
    unsigned n, rsp, append, attend, sm, calls, drain, before, after, peak, diff, word;
} measures[TIMED_CASES][RUNS];

static void emit(void)
{
    for (unsigned i=0;i<used;++i) for (unsigned j=0;j<RUNS;++j) {
        struct measure *r=&measures[i][j];
        debugf("TBAT,RUN,n=%u,k=%u,rsp=%u,append=%u,attend=%u,sm=%u,calls=%u,drain=%u,before=%u,after=%u,peak=0x%08x,diff=%u,word=0x%08x\n",
               r->n,j,r->rsp,r->append,r->attend,r->sm,r->calls,r->drain,
               r->before,r->after,r->peak,r->diff,r->word);
    }
}
/* HANDBACK */

static float last_k[256],last_v[256];
static void trial(unsigned n, unsigned k, const uint8_t *packet)
{
    struct measure *r=&measures[used][k];
    r->n=n;
    const unsigned pos=n-1;
    const bool rsp=k==1 || k==2;
    r->rsp=rsp;
    history.live=pos;
    for (unsigned i=0;i<256;++i) {
        unsigned h=i/64,j=i%64,d=(h*128+pos)*64+j;
        half_k[d]=half_v[d]=0;
        history.key[h][pos/8][j][pos%8]=history.value[h][j/8][pos][j%8]=0;
        history.ks[h][pos]=history.vs[h][pos]=0;
    }
    att_output.lo=att_output.hi=poison_word;
    memset(att_output.y,0xff,sizeof att_output.y);
    if (!tb_pk_project(&sp,&prepared,packet,56832,128,result.output) || sp.loaded!=1)
        finish_guest(1);
    r->before=sp.loaded;
    smticks=smcalls=0;
    bool ok=true;
    unsigned a=tbpt_count();
    if (rsp) ok=tb_pk_kv_append(&history,pos,last_k,last_v);
    else for (unsigned i=0;i<256;++i) {
        unsigned d=(i/64*128+pos)*64+i%64;
        half_k[d]=to_half(last_k[i]);
        half_v[d]=to_half(last_v[i]);
    }
    unsigned b=tbpt_count();
    if (rsp) ok=ok && tb_pk_attend(&sp,&history,n,query,att_output.y,measured_softmax);
    else tb_v6_grouped(query,half_k,half_v,128,n,att_output.y,cpu_scores);
    unsigned c=tbpt_count();
    unsigned loaded=sp.loaded;
    bool drained=tb_pk_drain(&sp);
    unsigned end=tbpt_count();
    r->append=b-a; r->attend=c-b; r->sm=smticks; r->calls=smcalls;
    r->drain=end-c; r->after=loaded;
    if (!ok || !drained || sp.failed || sp.loaded || loaded!=(rsp?5:1) || smcalls!=12 ||
        att_output.lo!=poison_word || att_output.hi!=poison_word) finish_guest(1);
    float peak=0;
    for (unsigned i=0;i<768;++i) {
        float y=att_output.y[i];
        if (!isfinite(y) || bits(y)!=bits(rsp?quant_out[i]:cpu_out[i])) finish_guest(1);
        r->diff+=bits(y)!=bits(cpu_out[i]);
        peak=fmaxf(peak,fabsf(y-cpu_out[i]));
    }
    r->peak=bits(peak); r->word=bits(att_output.y[0]);
    sc64aux_poll();
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("tinybrain_packed_attention_timed","tbat28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Packed attention"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    boot_tuple=timing_tuple();
    if (boot_tuple!=0x03071240u || (*PI_STATUS&7u)) finish_guest(1);
    shape p=shapes[0];
    make_fixture(p);
    repack(p);
    const uint8_t *packet=trailers(p,TB_PK_Q4);
    data_cache_hit_writeback(packet,56832);
    if (!tb_pk_prepare(&prepared,TB_PK_Q4,inputs[0],768)) finish_guest(1);
    for (;used<TIMED_CASES;++used) {
        unsigned n=used?128:24;
        for (unsigned t=0;t<n;++t) append_fixture(t,0);
        if (att_errors) finish_guest(att_errors);
        for (unsigned i=0;i<768;++i) query[i]=att_sample(131071+768*n+i);
        for (unsigned i=0;i<256;++i) {
            last_k[i]=att_sample(1+(n-1)*256+i);
            last_v[i]=att_sample(65537+(n-1)*256+i);
        }
        tb_v6_scalar(query,half_k,half_v,128,n,cpu_out,cpu_scores);
        quantized_reference(n);
        for (unsigned k=0;k<RUNS;++k) trial(n,k,packet);
    }
    finish_guest(0);
}
