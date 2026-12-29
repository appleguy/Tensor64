#include "q4_strip.h"

#ifdef TB_PK_N64_CHECK
#define QS_LOG debugf
extern void qs_begin(void);
extern unsigned qs_report(unsigned, unsigned, unsigned, unsigned);
#define QS_DECLARE(name) extern bool name(struct tb_pk_sp *,const struct tb_pk_input *, \
                                          const void *,size_t,unsigned,float *)
QS_DECLARE(lean_project);
QS_DECLARE(lean_project_q4_delayed);
QS_DECLARE(lean_project_q4_strip);
extern void lean_q4s_poison(void);
extern bool lean_q4s_guards(unsigned);
extern bool lean_drain(struct tb_pk_sp *);
static inline unsigned qs_stamp(void)
{
    unsigned t;
    __asm__ volatile(".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                     : "=r"(t) :: "memory");
    return t;
}
#else
#define QS_LOG printf
#endif

static const project_fn qs_arms[]={tb_pk_project,tb_pk_project_q4_delayed,tb_pk_project_q4_strip};
static unsigned qs_checked,qs_integers,qs_outputs;
static uint32_t qs_donor[64];

static const uint8_t *qs_prepare(unsigned slabs,unsigned test)
{
    current=(shape){"q4strip",64,slabs,1,false};
    make_fixture(current);
    if (test==2 || test==3) {
        for (unsigned s=0;s<slabs;++s) {
            for (unsigned k=0;k<256;++k)
                inputs[s][k]=test==3 ? 0.f : (s==1 ? -1.f : 1.f);
        }
    }
    repack(current);
    reference(current);
    const uint8_t *payload=trailers(current,TB_PK_Q4);
    if (test==1) {
        /* Keep the same independent integer oracle. Exercise both halves
         * of the CPU trailer, including non-normal scales and signed zero. */
        static const uint16_t meta[]={0,0x8000,0x8001,0x3ff,0x400,0x8fff,0x3a55,0x7bff,0xbbff};
        for (unsigned r=0;r<64;++r) {
            float sum=0;
            for (unsigned s=0;s<slabs;++s) {
                unsigned t=s*8+r/8,l=r%8;
                uint16_t w=meta[(r+3*s)%9],m=meta[(r+2+s)%9];
                write_be(packed.q4[t].bytes+1152+2*l,w);
                write_be(packed.q4[t].bytes+1168+2*l,m);
                float pos=(float)oracle[t][0][l]*half_reference(w);
                float neg=(float)oracle[t][1][l]*half_reference(m);
                sum+=(1.f/(s==1?127.f:-127.f))*(pos-neg);
            }
            expected[r]=sum;
        }
    }
#ifdef TB_PK_N64_CHECK
    data_cache_hit_writeback(payload,slabs*8*1184);
#endif
    return tb_pk_prepare(&prepared,TB_PK_Q4,inputs[0],256*slabs)?payload:NULL;
}

static void qs_reset(void)
{
    for (unsigned j=0;j<4;++j)
        result.low[j]=result.high[j]=poison_word;
    for (unsigned j=0;j<TB_PK_MAX_ROWS;++j)
        result.output[j]=from_bits(poison_word);
    audit_tiles=raw_errors=0;
}

static unsigned qs_verify(unsigned arm,bool audit)
{
    unsigned bad=0;
    for (unsigned j=0;j<64;++j) {
        const uint32_t got=bits(result.output[j]);
        if (audit && !arm) qs_donor[j]=got;
        bad+=got!=bits(expected[j]) || got!=qs_donor[j] ||
             bits(result.output[j+64])!=poison_word;
    }
    for (unsigned j=0;j<4;++j)
        bad+=result.low[j]!=poison_word || result.high[j]!=poison_word;
    if (audit) {
        bad+=raw_errors+(audit_tiles!=8*current.slabs);
        qs_integers+=16*audit_tiles;
    }
    qs_outputs+=64;
    ++qs_checked;
    return bad;
}

static unsigned qs_bad_calls(const uint8_t *payload,unsigned n)
{
    struct tb_pk_sp clean={0};
    qs_reset();
    unsigned bad=0;
#define TRY_BAD(p,b,r) bad+=tb_pk_project_q4_strip(&clean,&prepared,p,b,r,result.output)
    TRY_BAD(payload,n-16,64);
    TRY_BAD(payload+8,n,64);
    TRY_BAD(payload,n,56);
    prepared.format=TB_PK_Q6_HALF;
    TRY_BAD(payload,n,64);
    prepared.format=TB_PK_Q4;
    prepared.cols=256;
    TRY_BAD(payload,n,64);
    prepared.cols=current.slabs*256;
#undef TRY_BAD
    bad+=clean.failed || clean.loaded || bits(result.output[0])!=poison_word;
#ifdef TB_PK_HOST_TEST
    for (unsigned k=1;k<=9;++k) {
        struct tb_pk_sp fault={0};
        qs_reset();
        tb_pk_q4s_drop=k;
        bad+=tb_pk_project_q4_strip(&fault,&prepared,payload,n,64,result.output);
        tb_pk_q4s_drop=0;
        unsigned released=k==1?0:(k-1)*current.slabs-1;
        bad+=!fault.failed || audit_tiles!=released || raw_errors;
        bad+=!tb_pk_drain(&fault) || !fault.failed;
        bad+=tb_pk_project_q4_strip(&fault,&prepared,payload,n,64,result.output);
        bad+=audit_tiles!=released;
    }
#endif
    return bad;
}

#ifdef TB_PK_N64_CHECK
static const project_fn lean_arms[]={lean_project,lean_project_q4_delayed,lean_project_q4_strip};

static unsigned qs_sample(unsigned arm,unsigned rep,const uint8_t *p,unsigned n,bool diag)
{
    const unsigned slabs=current.slabs;
    project_fn fn=diag?qs_arms[arm]:lean_arms[arm];
    unsigned bad=0;
    if (sp.failed || sp.loaded) return 1;
    if (diag) tb_pk_q4s_poison(); else lean_q4s_poison();
    /* The same prepared input and pre-landed packet each time. Cold and
     * warm refer to executed code residency, not to a cold CPU core. */
    for (unsigned warm=0;warm<=(diag?0u:1u);++warm) {
        bool last=warm || diag;
        qs_reset();
        data_cache_hit_writeback_invalidate(packed.q4,n);
        if (diag) qs_begin();
        unsigned lo=qs_stamp();
        bool ok=fn(&sp,&prepared,p,n,64,result.output);
        unsigned joined=qs_stamp();
        unsigned loaded=sp.loaded;
        if (last) ok=(diag?tb_pk_drain(&sp):lean_drain(&sp)) && ok;
        unsigned hi=qs_stamp();
        if (!ok || sp.failed) {
            QS_LOG("QS,FAIL,arm=%u,diag=%u,loaded=%u\n",arm,(unsigned)diag,loaded);
            return 1;
        }
        if (diag) bad+=qs_report(arm,slabs,lo,joined);
        bad+=loaded!=(arm?8u:1u) || (last && sp.loaded);
        bad+=qs_verify(arm,false);
        bad+=!(diag?tb_pk_q4s_guards(slabs*256):lean_q4s_guards(slabs*256));
        QS_LOG("QS,W,slabs=%u,arm=%u,rep=%u,diag=%u,warm=%u,lo=%u,joined=%u,hi=%u,drain=%u,bad=%u\n",
               slabs,arm,rep,(unsigned)diag,warm,lo,joined,hi,(unsigned)last,bad);
        if (bad) break;
    }
    return bad;
}
#endif

static unsigned qs_checks(void)
{
    unsigned bad=!tb_pk_drain(&sp);
    for (unsigned slabs=2;slabs<=3 && !bad;++slabs) {
        unsigned n=8*slabs*1184;
        for (unsigned test=0;test<4 && !bad;++test) {
            const uint8_t *p=qs_prepare(slabs,test);
            if (!p) return 1;
            for (unsigned arm=0;arm<3 && !bad;++arm) {
                qs_reset();
                tb_pk_q4s_poison();
                if (!qs_arms[arm](&sp,&prepared,p,n,64,result.output) ||
                    !tb_pk_drain(&sp)) return 1;
                bad+=qs_verify(arm,true)+!tb_pk_q4s_guards(slabs*256);
                QS_LOG("QS,A,slabs=%u,test=%u,arm=%u,tiles=%u,raw_bad=%u,bad=%u\n",
                       slabs,test,arm,audit_tiles,raw_errors,bad);
            }
            if (bad) return bad;
            if (!test) {
                bad+=qs_bad_calls(p,n);
#ifdef TB_PK_N64_CHECK
                static const unsigned order[]={0,1,2,2,1,0,1,2,0,0,2,1};
                qs_skip_audit=true;
                for (unsigned i=0;i<sizeof order/sizeof order[0] && !bad;++i)
                    bad+=qs_sample(order[i],i,p,n,false);
                for (unsigned i=0;i<3 && !bad;++i)
                    bad+=qs_sample(i,i,p,n,true);
                qs_skip_audit=false;
#endif
            }
        }
    }
    QS_LOG("QS,END,checks=%u,integer=%u,output=%u,bad=%u\n",qs_checked,qs_integers,qs_outputs,bad);
    return bad;
}
