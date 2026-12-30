/* Separate kernel TU tails for the original controls, observer and lean link. */
#if defined(Q6D_GUARD)
unsigned qd_raw_guard(bool init, bool strip)
{
    if (init) {
        memset(raw,0x91,sizeof raw);
        memset(strip_raw,0x91,sizeof strip_raw);
        data_cache_hit_writeback_invalidate(raw,sizeof raw);
        data_cache_hit_writeback_invalidate(strip_raw,sizeof strip_raw);
        return 0;
    }
    data_cache_hit_invalidate(raw,sizeof raw);
    data_cache_hit_invalidate(strip_raw,sizeof strip_raw);
    unsigned bad=0;
    for (unsigned i=strip?0:32; i<sizeof raw; ++i)
        bad+=((uint8_t *)raw)[i]!=0x91;
    for (unsigned s=0;s<2;++s)
        for (unsigned t=0;t<13;++t)
            for (unsigned i=(strip && t<8)?32:0;i<STRIP_RAW_STRIDE;++i)
                bad+=((uint8_t *)&strip_raw[s][t])[i]!=0x91;
    return bad;
}
#elif defined(Q6D_DIAG)
void qd_begin(void)
{
    memset(&jcost_bins[1][7],0,sizeof(struct jcost_bin));
    qd_last_fold=qd_nfold=qd_sig=0;
    jcost_begin(7);
}
void qd_finish(unsigned kind, unsigned arm)
{
    jcost_end();
    struct jcost_bin *b=&jcost_bins[1][7];
    debugf("QD,D,%u,%u,%llu,%u,%llu,%llu,%llu,%u,%llu,%llu,%llu,%llu,%u,%u,%u\n",
        kind,arm,(unsigned long long)b->wall,b->launch,(unsigned long long)b->issue,
        (unsigned long long)b->span,(unsigned long long)b->poll,b->dma,
        (unsigned long long)b->dspan,(unsigned long long)b->dpoll,
        (unsigned long long)b->fold,(unsigned long long)b->rsp_fold,
        (unsigned)qd_nfold,(unsigned)qd_last_fold,(unsigned)qd_sig);
}
#else
enum { QD_N=12, QD_BYTES=26880, QD_STRIDE=40960 };
static _Alignas(8192) uint8_t qd_land[QD_N][QD_STRIDE];
static uint32_t qd_want[QD_N][64];
static uint8_t *qd_ptr(unsigned i)
{
    return qd_land[i]+((i&1)?0x1700:0x440);
}

#define QD_FN(name) extern bool name(struct tb_pk_sp *, const struct tb_pk_input *, \
                                  const void *, size_t, unsigned, float *)
QD_FN(tb_pk_project_q6_down);
#ifdef TB_PK_N64_CHECK
QD_FN(qd_plain);
QD_FN(qd_late);
QD_FN(lean_plain);
QD_FN(lean_late);
QD_FN(lean_project);
QD_FN(lean_project_q6_down);
extern bool lean_drain(struct tb_pk_sp *);
extern unsigned qd_raw_guard(bool,bool);
extern void qd_begin(void);
extern void qd_finish(unsigned,unsigned);
static const project_fn qd_lean[]={lean_project,lean_plain,lean_late,lean_project_q6_down};
static const project_fn qd_audit[]={tb_pk_project,qd_plain,qd_late,tb_pk_project_q6_down};
#define QD_LOG debugf
#else
static const project_fn qd_audit[]={tb_pk_project,tb_pk_project_q6_down};
#define QD_LOG printf
#endif

static unsigned qd_prepare(unsigned i, unsigned kind)
{
    current=shapes[2];
    if (current.rows!=64 || current.slabs!=2 || current.matrices!=1 || !current.q6) return 1;
    qd_seed=64*i;
    make_fixture(current);
    if (kind==2)
        for (unsigned s=0;s<2;++s)
            for (unsigned k=1;k<256;++k) inputs[s][k]=s?1.f:-1.f;
    if (kind==3) memset(inputs,0,sizeof inputs);
    repack(current);
    reference(current);
    const uint8_t *p=trailers(current,TB_PK_Q6_HALF);
    if (!p || !tb_pk_prepare(&prepared,TB_PK_Q6_HALF,inputs[0],512)) return 1;
    /* The shared native oracle supplies group dots before packetization.
     * Override only the two matching scale fields. Include nontrivial
     * subnormal signs and cancellation between the two ordered slabs. */
    static const uint16_t edge[]={0,0x8000,1,0x8001,0x3ff,0x83ff,0x400,0x8400,
        0x0401,0xfbff,0x7bff,0xbc00,0x3c00,0x9803,0x1440,0x8017};
    for (unsigned r=0;r<64;++r) {
        float sum=0;
        for (unsigned s=0;s<2;++s) {
            unsigned t=s*8+r/8,l=r%8;
            uint16_t h=kind ? edge[(r+5*s+i)%16] :
                (uint16_t)((outer(r,s)-0x1000) | (((r+s+i)&1u)<<15));
            uint8_t *b=native+(r*2+s)*210;
            b[208]=h&255; b[209]=h>>8;
            write_be(packed.q6[t].bytes+1664+2*l,h);
            float alpha=kind==3 ? 0.0f : (s ? 1.f/127.f : -1.f/127.f);
            float scale=half_reference(read16(b+208));
            sum+=(float)oracle[t][0][l]*(alpha*scale);
        }
        qd_want[i][r]=bits(sum);
    }
    memset(qd_ptr(i)-16,0x65,QD_BYTES+512);
    memcpy(qd_ptr(i),p,QD_BYTES);
#ifdef TB_PK_N64_CHECK
    data_cache_hit_writeback(qd_ptr(i),QD_BYTES);
#endif
    return 0;
}

static unsigned qd_bad_args(void)
{
    struct tb_pk_sp owner={0};
    struct tb_pk_input x=prepared;
    float *out=result.output;
    uint8_t *p=qd_ptr(0);
    unsigned bad=tb_pk_project_q6_down(&owner,&x,p,QD_BYTES-16,64,out);
    bad+=tb_pk_project_q6_down(&owner,&x,p,QD_BYTES+256,64,out);
    bad+=tb_pk_project_q6_down(&owner,&x,p+1,QD_BYTES,64,out);
    bad+=tb_pk_project_q6_down(&owner,&x,p,QD_BYTES,72,out);
    x.format=TB_PK_Q6_FIXED;
    bad+=tb_pk_project_q6_down(&owner,&x,p,QD_BYTES,64,out);
    x.format=TB_PK_Q6_HALF;
    x.cols=768;
    bad+=tb_pk_project_q6_down(&owner,&x,p,QD_BYTES,64,out);
    if (owner.loaded || owner.failed) ++bad;
    owner.failed=true;
    bad+=tb_pk_project_q6_down(&owner,&prepared,p,QD_BYTES,64,out);
    bad+=!tb_pk_drain(&owner) || !owner.failed;
    return bad;
}

static unsigned qd_one(unsigned i,unsigned arm,unsigned test,bool trace)
{
    unsigned bad=0;
    for (unsigned r=0;r<4;++r) result.low[r]=result.high[r]=poison_word;
    for (unsigned r=0;r<TB_PK_MAX_ROWS;++r) result.output[r]=from_bits(poison_word);
    audit_tiles=raw_errors=0;
    qd_skip=trace;
#ifdef TB_PK_N64_CHECK
    void *p=qd_ptr(i);
    data_cache_hit_writeback_invalidate(p,QD_BYTES);
    if (trace) qd_begin();
#else
    const void *p=packed.q6[0].bytes;
    (void)test;
#endif
    if (!qd_audit[arm](&sp,&prepared,p,QD_BYTES,64,result.output)) return 1;
#ifdef TB_PK_N64_CHECK
    if (trace) qd_finish(test,arm);
    bad+=sp.loaded!=(arm?3u:2u);
#endif
    if (!tb_pk_drain(&sp) || sp.failed || sp.loaded) return 1;
    if (!trace) bad+=raw_errors+(audit_tiles!=16);
    for (unsigned r=0;r<TB_PK_MAX_ROWS;++r)
        bad+=bits(result.output[r])!=(r<64?qd_want[i][r]:poison_word);
    for (unsigned r=0;r<4;++r)
        bad+=result.low[r]!=poison_word || result.high[r]!=poison_word;
    qd_skip=false;
    return bad;
}

#ifdef TB_PK_N64_CHECK
static struct {
    uint32_t pre[4];
    float y[QD_N][64];
    uint32_t post[4];
} qd_dst;

static inline unsigned qd_stamp(void)
{
    unsigned t;
    __asm__ volatile(".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                     : "=r"(t) :: "memory");
    return t;
}

static unsigned qd_epoch(unsigned kind,unsigned index,unsigned arm)
{
    if (sp.loaded || sp.failed) return 1;
    project_fn fn=qd_lean[arm];
    unsigned bad=qd_raw_guard(true,arm!=0);
    for (unsigned i=0;i<QD_N;++i)
        data_cache_hit_writeback_invalidate(qd_ptr(i),QD_BYTES);
    memset(&qd_dst,0x55,sizeof qd_dst);
    qd_load=qd_reuse=qd_ticks=qd_end=qd_page=0;
    unsigned lo=qd_stamp();
    if (!tb_pk_prepare(&prepared,TB_PK_Q6_HALF,inputs[0],512)) return 1;
    unsigned go=qd_stamp();
    if (!fn(&sp,&prepared,qd_ptr(0),QD_BYTES,64,qd_dst.y[0])) return 1;
    unsigned warm=qd_stamp();
    for (unsigned i=1;i<QD_N;++i)
        if (!fn(&sp,&prepared,qd_ptr(i),QD_BYTES,64,qd_dst.y[i])) return 1;
    unsigned last=qd_stamp();
    if (!lean_drain(&sp)) return 1;
    unsigned hi=qd_stamp();
    bad+=sp.failed || sp.loaded || qd_load!=1 || qd_reuse!=11 || qd_end!=1 ||
         qd_page!=(arm?3u:2u) || !qd_ticks;
    bad+=qd_raw_guard(false,arm!=0);
    for (unsigned i=0;i<QD_N;++i) {
        for (unsigned r=0;r<64;++r) bad+=bits(qd_dst.y[i][r])!=qd_want[i][r];
        for (int j=-16;j<0;++j) bad+=qd_ptr(i)[j]!=0x65;
        for (int j=0;j<272;++j) bad+=qd_ptr(i)[QD_BYTES+j]!=0x65;
    }
    for (unsigned i=0;i<4;++i)
        bad+=qd_dst.pre[i]!=0x55555555 || qd_dst.post[i]!=0x55555555;
    QD_LOG("QD,W,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u\n",kind,index,arm,
           lo,go,warm,last,hi,qd_page,qd_ticks,bad);
    return bad;
}
#endif

static unsigned qd_test(unsigned *cases)
{
    unsigned bad=0;
#ifdef TB_PK_HOST_TEST
    for (unsigned h=0;h<65536;++h) {
        if (bits(q6d_scale(h))!=bits(half_float(h))) ++bad;
        if ((h&0x7c00)!=0x7c00 && bits(q6d_scale(h))!=bits(half_reference(h))) ++bad;
    }
    QD_LOG("QD,H,encodings=65536,finite=63488,bad=%u\n",bad);
#endif
    for (unsigned kind=0;kind<4 && !bad;++kind) {
        for (unsigned i=0;i<(kind<2?QD_N:1) && !bad;++i) {
            if (qd_prepare(i,kind)) return 1;
            if (!i && !kind) bad+=qd_bad_args();
            for (unsigned a=0;a<sizeof qd_audit/sizeof *qd_audit && !bad;++a) {
                bad+=qd_one(i,a,kind,false);
                ++*cases;
            }
        }
#ifdef TB_PK_N64_CHECK
        if (kind<2 && !bad) {
            static const uint8_t order[]={0,1,2,3,3,2,1,0,2,0,3,1,1,3,0,2};
            for (unsigned i=0;i<sizeof order && !bad;++i)
                bad+=qd_epoch(kind,i,order[i]);
            for (unsigned a=0;a<4 && !bad;++a)
                bad+=qd_one(0,a,kind,true);
        }
#endif
        QD_LOG("QD,A,kind=%u,cases=%u,bad=%u\n",kind,*cases,bad);
    }
    return bad;
}
#endif
