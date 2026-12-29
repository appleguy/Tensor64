#include "q4_ready.h"

static const project_fn qr_arms[]={
    tb_pk_project_q4_strip,tb_pk_project_q4_dot,tb_pk_project_q4_ready
};

/* Exercise signed P outside the range where integer to binary32 is
 * exact. Odd lanes subtract one nibble so rounding is observable. */
static const uint8_t *qr_extreme(unsigned slabs)
{
    const uint8_t *p=qs_prepare(slabs,2);
    if (!p) return NULL;
    memset(expected,0,sizeof expected);
    for (unsigned s=0;s<slabs;++s) {
        const int sign=s==1?-1:1;
        for (unsigned j=0;j<256;++j) inputs[s][j]=(float)(j && s==1 ? -sign:sign);
        /* The first signed maximum always maps to -127. */
        int sum=s==1 ? 254*127 : -256*127;
        for (unsigned t=8*s;t<8*s+8;++t) {
            uint8_t *w=packed.q4[t].bytes;
            memset(w,255,1024);
            memset(w+1024,63,128);
            for (unsigned l=0;l<8;++l) {
                if (l&1) w[l]=254;
                int dot=63*(15*sum+127*(int)(l&1)), min=63*sum;
                oracle[t][0][l]=dot;
                oracle[t][1][l]=min;
                unsigned row=8*(t%8)+l;
                float pos=half_reference(outer(row,s))*(float)dot;
                float neg=half_reference(minimum(row,s))*(float)min;
                expected[row]+=(1.0f/(-127*sign))*(pos-neg);
            }
        }
    }
#ifdef TB_PK_N64_CHECK
    data_cache_hit_writeback(packed.q4,slabs*8*1184);
#endif
    return tb_pk_prepare(&prepared,TB_PK_Q4,inputs[0],256*slabs)?p:NULL;
}

static unsigned qr_bits(void)
{
    const uint8_t *p=qs_prepare(3,0);
    if (!p) return 1;
    unsigned next=0,bad=0;
    tb_pk_q4r_bits_only=1;
    /* Check every sign/exponent/mantissa including nonfinite bit patterns.
     * No arithmetic on nonfinite values. Interleave independent lanes. */
    for (unsigned it=0;it<171 && !bad;++it) {
        for (unsigned i=0;i<24;++i)
            for (unsigned j=0;j<16;++j)
                write_be(packed.q4[i].bytes+1152+2*j,(uint16_t)(next++*40503u));
#ifdef TB_PK_N64_CHECK
        data_cache_hit_writeback(packed.q4,28416);
#endif
        qs_reset();
        if (!tb_pk_project_q4_ready(&sp,&prepared,p,28416,64,result.output) ||
            !tb_pk_drain(&sp)) return 1;
        bad+=raw_errors+(audit_tiles!=24)+tb_pk_q4r_bad_bits;
        for (unsigned j=0;j<64;++j) bad+=bits(result.output[j])!=0;
    }
    tb_pk_q4r_bits_only=0;
    bad+=next<65536;
    QS_LOG("QR,BITS,words=%u,distinct=%u,bad=%u\n",next,next<65536?next:65536,bad);
    return bad;
}

#ifdef TB_PK_HOST_TEST
static unsigned qr_faults(const uint8_t *p,unsigned n)
{
    unsigned bad=0;
    for (unsigned arm=1;arm<=2;++arm) {
        project_fn go=qr_arms[arm];
        struct tb_pk_sp s={0};
        qs_reset();
        bad+=go(&s,&prepared,p+8,n,64,result.output);
        bad+=go(&s,&prepared,p,n-16,64,result.output);
        bad+=go(&s,&prepared,p,n,56,result.output);
        prepared.format=TB_PK_Q6_HALF;
        bad+=go(&s,&prepared,p,n,64,result.output);
        prepared.format=TB_PK_Q4;
        prepared.cols=256;
        bad+=go(&s,&prepared,p,n,64,result.output);
        prepared.cols=current.slabs*256;
        bad+=s.loaded || s.failed || bits(result.output[0])!=poison_word;
        for (unsigned g=1;g<=9;++g) {
            struct tb_pk_sp fault={0};
            qs_reset();
            tb_pk_q4s_drop=g;
            bad+=go(&fault,&prepared,p,n,64,result.output);
            tb_pk_q4s_drop=0;
            unsigned released=g==1?0:(g-1)*current.slabs-1;
            bad+=!fault.failed || audit_tiles!=released || raw_errors;
            bad+=!tb_pk_drain(&fault) || !fault.failed;
            bad+=go(&fault,&prepared,p,n,64,result.output);
            bad+=audit_tiles!=released;
        }
    }
    return bad;
}
#else
QS_DECLARE(lean_project_q4_dot);
QS_DECLARE(lean_project_q4_ready);
extern bool lean_q4r_guards(unsigned);
extern void lean_q4r_poison(void);
static const project_fn qr_lean[]={
    lean_project_q4_strip,lean_project_q4_dot,lean_project_q4_ready
};

static unsigned qr_sample(unsigned arm,unsigned rep,const uint8_t *p,unsigned n,bool diag)
{
    if (sp.failed || sp.loaded) return 1;
    if (diag) { tb_pk_q4s_poison(); tb_pk_q4r_poison(); }
    else { lean_q4s_poison(); lean_q4r_poison(); }
    for (unsigned warm=0;warm<=(diag?0u:1u);++warm) {
        const bool last=diag||warm;
        project_fn go=diag?qr_arms[arm]:qr_lean[arm];
        qs_reset();
        data_cache_hit_writeback_invalidate(packed.q4,n);
        if (diag) qs_begin();
        unsigned a=qs_stamp();
        bool ok=go(&sp,&prepared,p,n,64,result.output);
        unsigned b=qs_stamp(), tag=sp.loaded;
        if (last) ok=(diag?tb_pk_drain(&sp):lean_drain(&sp)) && ok;
        unsigned c=qs_stamp();
        if (!ok || sp.failed) return 1;
        unsigned bad=qs_verify(arm,false);
        if (diag) bad+=qs_report(arm,current.slabs,a,b);
        bad+=tag!=(arm?30u+arm:8u) || (last && sp.loaded);
        if (arm==2) bad+=!(diag?tb_pk_q4r_guards(prepared.cols):lean_q4r_guards(prepared.cols));
        else bad+=!(diag?tb_pk_q4s_guards(prepared.cols):lean_q4s_guards(prepared.cols));
        QS_LOG("QR,W,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u\n",
               prepared.cols,arm,rep,(unsigned)diag,warm,a,b,c,tag,bad);
        if (bad) return bad;
    }
    return 0;
}
#endif

static unsigned qs_checks(void)
{
    if (qr_arms[0]!=qs_arms[2]) return 1;
    if (!tb_pk_drain(&sp)) return 1;
    unsigned bad=0;
    for (unsigned slabs=2;slabs<=3 && !bad;++slabs) {
        const unsigned n=slabs*8*1184;
        for (unsigned test=0;test<5 && !bad;++test) {
            const uint8_t *p=test==4 ? qr_extreme(slabs) : qs_prepare(slabs,test);
            if (!p) return 1;
            /* Change code without a manual loaded-tag reset. Check the
             * control again after the ready path to test both directions. */
            for (unsigned k=0;k<4;++k) {
                unsigned a=k%3;
                qs_reset();
                tb_pk_q4s_poison();
                tb_pk_q4r_poison();
                if (!qr_arms[a](&sp,&prepared,p,n,64,result.output)) return 1;
                bad+=qs_verify(k,true)+tb_pk_q4r_bad_bits;
                bad+=!tb_pk_q4r_guards(256*slabs) || !tb_pk_q4s_guards(256*slabs);
                QS_LOG("QR,A,%u,%u,%u,%u,%u,%u,%u\n",slabs,test,a,audit_tiles,raw_errors,
                       tb_pk_q4r_bad_bits,bad);
                if (bad) break;
            }
            if (bad || !tb_pk_drain(&sp)) return 1;
            if (test) continue;
#ifdef TB_PK_HOST_TEST
            bad+=qr_faults(p,n);
#else
            static const unsigned order[]={0,1,2,2,1,0,1,2,0,0,2,1};
            qs_skip_audit=true;
            for (unsigned i=0;i<sizeof order/sizeof order[0] && !bad;++i)
                bad+=qr_sample(order[i],i,p,n,false);
            for (unsigned a=0;a<3 && !bad;++a)
                bad+=qr_sample(a,a,p,n,true);
            qs_skip_audit=false;
#endif
        }
    }
    if (!bad) bad+=qr_bits();
    QS_LOG("QR,END,checks=%u,integer=%u,output=%u,bad=%u\n",qs_checked,qs_integers,qs_outputs,bad);
    return bad;
}
