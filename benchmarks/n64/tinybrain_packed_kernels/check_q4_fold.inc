/* Q4 band summed on the RSP: exact against an integer oracle built from the
 * unpacked weights, and close to the binary32 path it replaces. */
#include "q4_fold.h"
#include "q4_strip.h"

#ifdef TB_PK_N64_CHECK
#define QF_LOG debugf
static unsigned qf_stamp(void)
{
    unsigned t;
    __asm__ volatile(".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                     : "=r"(t) :: "memory");
    return t;
}
#else
#define QF_LOG printf
static unsigned qf_stamp(void) { return 0; }
#endif

static _Alignas(16) float qf_out[2][80];
static float qf_float[64], qf_exact[64];

static uint16_t qf_be(const uint8_t *p) { return (uint16_t)(p[0]<<8|p[1]); }

/* The same rule as q4_fold.py. */
static int qf_trailers(uint8_t *band, unsigned tiles)
{
    float peak=0;
    for (unsigned i=0;i<tiles;++i)
        for (unsigned k=0;k<16;++k)
            peak=fmaxf(peak,fabsf(half_reference(qf_be(band+i*1184+1152+2*k))));
    int e=0;
    while (peak>0 && e<255 && ldexpf(peak,e+1)<=32766.f) ++e;
    for (unsigned i=0;i<tiles;++i)
        for (unsigned k=0;k<16;++k) {
            uint8_t *at=band+i*1184+1152+2*k;
            const float want=ldexpf(half_reference(qf_be(at)),e);
            int v=(int)lrintf(want);
            if (i==tiles-1 && k<8 && (v&1)!=(e>>k&1)) v+=want>=v ? 1 : -1;
            write_be(at,(uint16_t)(k<8 ? v : -v));
        }
    return e;
}

/* From the unpacked integer dots, never from the kernel's own model. */
static void qf_reference(const uint8_t *band, unsigned slabs, int e)
{
    float peak=0;
    for (unsigned s=0;s<slabs;++s) peak=fmaxf(peak,fabsf(prepared.alpha[s]));
    int a=0;
    if (peak>0) { (void)frexpf(peak,&a); a=15-a; }
    for (unsigned r=0;r<64;++r) {
        int32_t sum=0;
        for (unsigned s=0;s<slabs;++s) {
            const unsigned t=s*8+r/8,k=r%8;
            const int64_t p=(int16_t)qf_be(band+t*1184+1152+2*k);
            const int64_t n=(int16_t)qf_be(band+t*1184+1168+2*k);
            int64_t alpha=lroundf(ldexpf(prepared.alpha[s],a));
            alpha=alpha>32767 ? 32767 : alpha<-32767 ? -32767 : alpha;
            sum+=(int32_t)(((8*(p*oracle[t][0][k]+n*oracle[t][1][k])>>16)*alpha)>>16);
        }
        qf_exact[r]=ldexpf((float)sum,29-e-a);
    }
}

static unsigned qf_checks(void)
{
    unsigned bad=0;
    for (unsigned slabs=2;slabs<=3;++slabs) for (unsigned test=0;test<3;++test) {
        const unsigned n=8*slabs*1184;
        current=(shape){"q4fold",64,slabs,1,false};
        make_fixture(current);
        for (unsigned s=0;test && s<slabs;++s)
            for (unsigned k=0;k<256;++k) inputs[s][k]=test==2 ? 0.f : s==1 ? -1.f : 1.f;
        repack(current);
        reference(current);
        uint8_t *band=(uint8_t *)(uintptr_t)trailers(current,TB_PK_Q4);
#ifdef TB_PK_N64_CHECK
        data_cache_hit_writeback_invalidate(band,n);
#endif
        if (!tb_pk_prepare(&prepared,TB_PK_Q4,inputs[0],256*slabs)) return 1;
        unsigned lo=0,mid=0;
        for (unsigned rep=0;rep<2;++rep) {         /* second run has the code loaded */
            lo=qf_stamp();
            if (!tb_pk_project_q4_strip(&sp,&prepared,band,n,64,qf_float)) return 1;
            mid=qf_stamp();
        }
        const unsigned strip=mid-lo;
        const int e=qf_trailers(band,8*slabs);
#ifdef TB_PK_N64_CHECK
        data_cache_hit_writeback_invalidate(band,n);
#endif
        qf_reference(band,slabs,e);
        for (unsigned k=0;k<80;++k) qf_out[0][k]=qf_out[1][k]=from_bits(poison_word);
        unsigned start=0,join=0,convert=0;
        for (unsigned slot=0;slot<2;++slot) {
            lo=qf_stamp();
            if (!tb_pk_q4f_start(&sp,&prepared,band,n,slot)) return 1;
            mid=qf_stamp();
            if (!tb_pk_q4f_join(&sp,slot)) return 1;
            const unsigned hi=qf_stamp();
            tb_pk_q4f_convert(slot,qf_out[slot]);
            start=mid-lo; join=hi-mid; convert=qf_stamp()-hi;
        }
        unsigned wrong=0;
        float error=0,peak=0;
        for (unsigned r=0;r<64;++r) {
            wrong+=bits(qf_out[0][r])!=bits(qf_exact[r]);
            wrong+=bits(qf_out[1][r])!=bits(qf_exact[r]);
            error=fmaxf(error,fabsf(qf_out[0][r]-qf_float[r]));
            peak=fmaxf(peak,fabsf(qf_float[r]));
        }
        for (unsigned k=64;k<80;++k)
            wrong+=bits(qf_out[0][k])!=poison_word || bits(qf_out[1][k])!=poison_word;
        /* Sixteen-bit multipliers and a 2^-16 cut leave far less than this. */
        wrong+=error>peak*2e-4f;
        bad+=wrong;
        QF_LOG("QF,slabs=%u,test=%u,e=%d,wrong=%u,error_ppm=%u,strip=%u,start=%u,join=%u,convert=%u\n",
               slabs,test,e,wrong,(unsigned)(peak>0 ? error/peak*1e6f : 0),strip,start,join,convert);
    }
    return bad;
}

int main(void)
{
    (void)shapes;
#ifdef TB_PK_N64_CHECK
    t64_crash_recovery_install();
    t64_status_init("tinybrain_packed_kernels", "tbpkq4f");
    debug_init_isviewer();
#endif
    const unsigned bad=qf_checks()+!tb_pk_drain(&sp);
#ifdef TB_PK_N64_CHECK
    t64_status_update(&(t64_status_data){.phase="Done",.verification=bad ? "FAIL" : "PASS"});
    debugf("TBPK,END,cases=6,bad=%u\n",bad);
    for (;;) {
        sc64aux_poll();
    }
#else
    printf("TBPK,END,cases=6,bad=%u\n",bad);
    return bad!=0;
#endif
}
