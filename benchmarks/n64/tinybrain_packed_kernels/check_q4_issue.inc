/* Host checks the modeled return and sticky faults. Ares runs both real
 * programs against each native row oracle before the uninstrumented pairs. */
unsigned qi_arm;

static unsigned qi_oracle(unsigned slabs,unsigned test)
{
    const uint8_t *p=test==4 ? qr_extreme(slabs) : qs_prepare(slabs,test);
    if (!p) return 1;
    unsigned bad=0;
    if (!test) bad+=qs_bad_calls(p,slabs*8*1184);
    for (qi_arm=0;qi_arm<2 && !bad;++qi_arm) {
        qs_reset();
        tb_pk_q4s_poison();
        if (!tb_pk_project_q4_strip(&sp,&prepared,p,slabs*8*1184,64,result.output)
            || !tb_pk_drain(&sp)) return 1;
        bad+=qs_verify(qi_arm,true)+!tb_pk_q4s_guards(slabs*256);
    }
    return bad;
}

#ifdef TB_PK_N64_CHECK
enum { QI_N=16, QI_BYTES=28416 };
/* Eight prelanded pairs, matching the actual KSEG0 cache indices.
 * These are independent synthetic packets. No PI or model access. */
static _Alignas(8192) uint8_t qi_land[QI_N][5*8192];
static uint32_t qi_expected[QI_N][64];
static struct {
    uint32_t lo[4];
    float y[QI_N][64];
    uint32_t hi[4];
} qi_dst;

static uint8_t *qi_ptr(unsigned i)
{
    return qi_land[i]+((i&1) ? 0x700 : 0x13c0);
}

static unsigned qi_epoch(unsigned index,unsigned arm)
{
    if (sp.failed || sp.loaded) return 1;
    qi_arm=arm;
    lean_q4s_poison();
    for (unsigned i=0;i<QI_N;++i)
        data_cache_hit_writeback_invalidate(qi_ptr(i),QI_BYTES);
    memset(&qi_dst,0xa5,sizeof qi_dst);
    unsigned lo=qs_stamp();
    if (!tb_pk_prepare(&prepared,TB_PK_Q4,inputs[0],768)) return 1;
    unsigned go=qs_stamp();
    for (unsigned i=0;i<QI_N;++i)
        if (!lean_project_q4_strip(&sp,&prepared,qi_ptr(i),QI_BYTES,64,qi_dst.y[i]))
            return 1;
    unsigned last=qs_stamp();
    if (sp.loaded!=8 || !lean_drain(&sp)) return 1;
    unsigned hi=qs_stamp();
    unsigned bad=sp.loaded || sp.failed || !lean_q4s_guards(768);
    for (unsigned i=0;i<QI_N;++i) {
        for (unsigned j=0;j<64;++j)
            bad+=bits(qi_dst.y[i][j])!=qi_expected[i][j];
        for (int j=0;j<16;++j)
            bad+=qi_ptr(i)[j-16]!=0x5a || qi_ptr(i)[QI_BYTES+j]!=0x5a;
    }
    for (unsigned i=0;i<4;++i)
        bad+=qi_dst.lo[i]!=0xa5a5a5a5u || qi_dst.hi[i]!=0xa5a5a5a5u;
    QS_LOG("QI,W,i=%u,arm=%u,lo=%u,go=%u,last=%u,hi=%u,bad=%u\n",
           index,arm,lo,go,last,hi,bad);
    return bad;
}
#endif

static unsigned qi_checks(void)
{
    unsigned bad=shapes[0].rows!=64 || shapes[0].slabs!=3 ||
                 shapes[0].matrices!=2 || qs_arms[2]!=tb_pk_project_q4_strip;
    for (unsigned slabs=2;slabs<=3 && !bad;++slabs)
        for (unsigned test=0;test<5 && !bad;++test)
            bad+=qi_oracle(slabs,test);
    for (unsigned i=0;i<16 && !bad;++i) {
        qi_seed=64*(i+1);
        bad+=qi_oracle(3,0);
#ifdef TB_PK_N64_CHECK
        if (bad) return bad;
        memset(qi_ptr(i)-16,0x5a,QI_BYTES+32);
        memcpy(qi_ptr(i),packed.q4,QI_BYTES);
        for (unsigned j=0;j<64;++j) qi_expected[i][j]=bits(expected[j]);
        if (((uintptr_t)qi_ptr(i)&8191)!=((i&1)?0x700:0x13c0)) return 1;
#endif
    }
    QS_LOG("QI,A,checks=%u,integer=%u,output=%u,bad=%u\n",
           qs_checked,qs_integers,qs_outputs,bad);
#ifdef TB_PK_N64_CHECK
    const unsigned order[]={0,1,1,0,1,0,0,1};
    for (unsigned i=0;i<8 && !bad;++i)
        bad+=qi_epoch(i,order[i]);
#endif
    return bad;
}
