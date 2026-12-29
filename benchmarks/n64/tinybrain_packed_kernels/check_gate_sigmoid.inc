#include "gate_sigmoid.h"

#ifdef TB_PK_N64_CHECK
#define GS_LOG debugf
static inline uint32_t gs_stamp(void)
{
    uint32_t v;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                      : "=r"(v) :: "memory");
    return v;
}
#else
#define GS_LOG printf
#define gs_stamp() 0u
#endif

static _Alignas(16) float gate_native[512], up_native[512], cpu_act[512], cpu_out[64];
static _Alignas(16) struct {
    uint32_t before[4];
    float gate[512];
    uint32_t shared[4];
    float up[512];
    uint32_t after[4];
} vec;
static _Alignas(16) struct {
    unsigned before[4];
    float out[64];
    unsigned after[4];
} first;
static unsigned gs_rejects, gs_words, gs_max_gap;
static struct tb_pk_input down_input;

static __attribute__((noinline)) void gs_native(const float *gate, float *up)
{
    enum { HIDDEN = 512 };
    /* CPU LOOP */
}

/* No exponent bit operations. Rebuild the segment polynomials from
 * double logistic samples, then evaluate them in 64-bit scalar math. */
static uint32_t knot[466], curvature[465];
static double gs_position(unsigned i)
{
    return i<256 ? i/64. : i<384 ? (i-128)/32. : (i-320)/8.;
}

static double gs_value(double x) { return 16777216. / (1.+exp(x)); }

static void gs_table(void)
{
    for (unsigned i=0; i<465; ++i) {
        double a=gs_position(i), b=gs_position(i+1);
        knot[i]=(unsigned)(0.5+gs_value(a));
        curvature[i]=(unsigned)(0.5+2*(gs_value(a)+gs_value(b)-2*gs_value((a+b)*.5)));
    }
}

static uint32_t gs_factor(float gate)
{
    double x=fabs((double)gate);
    double coord=x<4 ? 64*x : x<8 ? 128+32*x : x<18 ? 320+8*x : 464;
    unsigned i=(unsigned)coord, u=(unsigned)((coord-i)*65536.);
    uint64_t p=(uint64_t)u*(65536-u)/65536;
    uint64_t v=(uint64_t)(65536-u)*knot[i]+(uint64_t)u*knot[i+1]-p*curvature[i];
    uint32_t y=(uint32_t)((v+32767)/65536);
    return gate<0.f ? y : (1u<<24)-y;
}

static unsigned gs_validate(const float *before)
{
    unsigned bad=0;
    for (unsigned i=0; i<512; ++i) {
        unsigned f=gs_factor(vec.gate[i]), raw=tb_pk_gs_encoded()[i];
        float magnitude=(bits(vec.gate[i])>>31 ? (1u<<24)-f : f)*0x1p-24f;
        unsigned encoded=bits(copysignf(magnitude,vec.gate[i]));
        float want=before[i]*(vec.gate[i]*(f*0x1p-24f));
        if (encoded!=raw || bits(want)!=bits(vec.up[i])) {
            if (!bad) GS_LOG("GS,ERR,i=%u,gate=%08x,ref=%08x,raw=%08x,out=%08x,want=%08x\n",
                              i,(unsigned)bits(vec.gate[i]),encoded,raw,(unsigned)bits(vec.up[i]),(unsigned)bits(want));
            ++bad;
        }
        unsigned gap=bits((float)fabs(f*0x1p-24-gs_value(-(double)vec.gate[i])*0x1p-24));
        if (gap>gs_max_gap) gs_max_gap=gap;
        ++gs_words;
    }
    return bad;
}

static unsigned gs_guards(void)
{
    unsigned bad=0;
    for (unsigned i=0; i<4; ++i)
        bad+=(vec.before[i]&vec.shared[i]&vec.after[i]&first.before[i]&first.after[i])!=0xa5a5a5a5u ||
             (vec.before[i]|vec.shared[i]|vec.after[i]|first.before[i]|first.after[i])!=0xa5a5a5a5u;
    return bad;
}

static unsigned gs_cases(void)
{
    unsigned bad=0;
    gs_fixture_active=1;
    const shape p={"input",64,3,1,0};
    for (gs_band=0; gs_band<16; ++gs_band) {
        bad+=run_case(p,TB_PK_Q4,tb_pk_project);
        memcpy((gs_band<8 ? gate_native : up_native)+64*(gs_band%8),result.output,256);
    }
    bad+=!tb_pk_drain(&sp);
    return bad;
}

/* Preload equivalent payloads and reissue the last up band before every
 * window. TBRF v8x_execute drains before invoking down. Keep that prior
 * charge separate and also test the older TBSW retained-Q4 state (case 3).
 * Count through first down and drain. The raw audit is diagnostic
 * overhead in all three arms, so its wall isn't a physical speed estimate. */
static unsigned gs_arm(unsigned half, unsigned arm, unsigned scenario, unsigned rep)
{
    unsigned bad=0;
    bool reject=scenario==1;
    gs_band=15;
    if (run_case((shape){"input",64,3,1,0},TB_PK_Q4,tb_pk_project) ||
        (scenario!=2 && memcmp(result.output,up_native+448,256))) return 1;
    gs_band=16;
    current=(shape){"down",64,2,1,half};
    enum tb_pk_format fmt=half?TB_PK_Q6_HALF:TB_PK_Q4;
    make_fixture(current);
    repack(current);
    const uint8_t *payload=trailers(current,fmt);
    unsigned n=half?26880:18944;
#ifdef TB_PK_N64_CHECK
    data_cache_hit_writeback(payload,n);
    if (sp.loaded!=1) return 1;
#endif
    memset(&vec,0xa5,sizeof vec);
    memset(&first,0xa5,sizeof first);
    memcpy(vec.gate,gate_native,sizeof vec.gate);
    memcpy(vec.up,up_native,sizeof vec.up);
    if (reject) { vec.gate[511]=128.f; vec.up[511]=.25f; }
    audit_tiles=raw_errors=0;
    capture_down=true;
    unsigned before=gs_stamp();
    if (scenario!=3 && !tb_pk_drain(&sp)) return 1;
    unsigned start=gs_stamp();
    enum tb_pk_sw_result rc=arm==2?tb_pk_gate_sigmoid(&sp,vec.gate,vec.up):
                            arm==1?tb_pk_swiglu(&sp,vec.gate,vec.up):TB_PK_SW_CPU;
    unsigned probe=gs_stamp();
    if (rc!=((!arm || reject)?TB_PK_SW_CPU:TB_PK_SW_OK)) return 1;
    if (rc==TB_PK_SW_CPU) gs_native(vec.gate,vec.up);
    unsigned act=gs_stamp(), mid=sp.loaded;
    if (!tb_pk_prepare(&down_input,fmt,vec.up,512)) return 1;
    unsigned ready=gs_stamp();
    if (!tb_pk_project(&sp,&down_input,payload,n,64,first.out)) return 1;
    unsigned project=gs_stamp();
    if (!tb_pk_drain(&sp)) return 1;
    unsigned end=gs_stamp();
    capture_down=false;
#ifdef TB_PK_N64_CHECK
    bad+=mid!=((arm==1 && !reject)?6u:(scenario==3?1u:0u));
    if (arm==2 && !reject) {
        struct tb_pk_gs_stamps t=tb_pk_gs_times;
        GS_LOG("GS,SP,half=%u,load=%u,stage=%u,launch=%u,check=%u,residual=%u,ret=%u,fold=%u\n",
               half,(unsigned)(t.loaded-t.start),(unsigned)(t.staged-t.loaded),
               (unsigned)(t.launched-t.staged),(unsigned)(t.checked-t.launched),
               (unsigned)(t.halted-t.checked),(unsigned)(t.returned-t.halted),(unsigned)(t.end-t.returned));
    }
#endif
    if (arm==2 && !reject) bad+=gs_validate(up_native);
    if (!arm && !rep) {
        memcpy(cpu_act,vec.up,sizeof cpu_act);
        memcpy(cpu_out,first.out,sizeof cpu_out);
    }
    memcpy(inputs,vec.up,sizeof vec.up);
    reference(current);
    bad+=raw_errors+(audit_tiles!=16)+gs_guards();
    for (unsigned i=0; i<16; ++i)
        bad+=memcmp(captured[i],oracle[i],half?32:64)!=0;
    unsigned ad=0,dd=0,am=0,dm=0;
    for (unsigned i=0; i<512; ++i) {
        unsigned gap=bits(fabsf(cpu_act[i]-vec.up[i]));
        bad+=bits(vec.gate[i])!=bits(reject && i==511?128.f:gate_native[i]);
        bad+=!isfinite(vec.up[i]);
        ad+=bits(cpu_act[i])!=bits(vec.up[i]);
        if (gap>am) am=gap;
    }
    for (unsigned i=0; i<64; ++i) {
        unsigned gap=bits(fabsf(cpu_out[i]-first.out[i]));
        bad+=!isfinite(first.out[i]) || bits(first.out[i])!=bits(expected[i]);
        dd+=bits(cpu_out[i])!=bits(first.out[i]);
        if (gap>dm) dm=gap;
    }
    bad+=(reject || !arm) && (ad || dd);
    int q1=half?down_input.act.q6[0].code[1]:down_input.act.q4[0][0];
    if (scenario==2) {
        bad+=q1!=(arm?0:1); /* signed peak is positive, quantizer has negative slope */
        bad+=arm && (!ad || !dd);
    }
    GS_LOG("GS,CASE,half=%u,arm=%u,case=%u,rep=%u,mid=%u,prior=%u,probe=%u,act=%u,ready=%u,project=%u,end=%u,ad=%u,dd=%u,am=%08x,dm=%08x,q1=%d,bad=%u\n",
           half,arm,scenario,rep,mid,start-before,probe-start,act-start,ready-start,project-start,end-start,ad,dd,am,dm,q1,bad);
    return bad;
}

static unsigned gs_edges(void)
{
    static const float edge[]={0.f,-0.f,0x1p-40f,-0x1p-40f,0.25f,-0.25f,
        3.99999976f,-4.f,7.99999952f,-8.f,17.999998f,-18.f,80.f,-80.f,127.99999f,-127.99999f};
    unsigned bad=0,changed=0,peak=0;
#ifdef TB_PK_HOST_TEST
    const unsigned passes=68;
#else
    const unsigned passes=5;
#endif
    for (unsigned k=0; k<passes; ++k) {
        for (unsigned i=0; i<512; ++i) {
            unsigned j=i%464;
            float a=k==0?edge[i%16]:k<4?(float)gs_position(j):
                    ((int)(pattern(i,k,1,11)&65535)-32768)*(18.f/32768.f);
            if (k==2 && j) a=from_bits(bits(a)-1);
            if (k==3) a=(float)(.5*(gs_position(j)+gs_position(j+1)));
            vec.gate[i]=k && (i&1)?-a:a;
            cpu_act[i]=up_native[i]=vec.up[i]=((int)(pattern(i,k,2,13)&65535)-32768)/256.f;
            if (vec.up[i]==-128.f) cpu_act[i]=up_native[i]=vec.up[i]=127.f;
        }
        gs_native(vec.gate,cpu_act);
        if (tb_pk_gate_sigmoid(&sp,vec.gate,vec.up)!=TB_PK_SW_OK) return 1;
        bad+=gs_validate(up_native)+gs_guards();
        for (unsigned i=0; i<512; ++i) {
            unsigned gap=bits(fabsf(cpu_act[i]-vec.up[i]));
            if (gap>peak) peak=gap;
            changed+=bits(cpu_act[i])!=bits(vec.up[i]);
        }
    }
    GS_LOG("GS,EDGE,n=%u,changed=%u,max=%08x,factor_max=%08x,bad=%u\n",
           passes*512,changed,peak,gs_max_gap,bad);
    return bad+(gs_max_gap>bits(2.e-7f));
}

static unsigned gs_faults(void)
{
    unsigned bad=0;
    static const uint32_t last[]={0x43000000,0x2affffff,0x7f800000,0x7fc00000,0xff7fffff};
    memcpy(vec.up,up_native,sizeof vec.up);
    for (unsigned k=0;k<2;++k) for (unsigned i=0;i<5;++i) {
        vec.gate[511]=k?1.f:from_bits(last[i]);
        vec.up[511]=k?from_bits(last[i]):1.f;
        memcpy(cpu_act,vec.up,sizeof cpu_act);
        enum tb_pk_sw_result rc=tb_pk_gate_sigmoid(&sp,vec.gate,vec.up);
        bad+=rc!=((i==2||i==3)?TB_PK_SW_ERROR:TB_PK_SW_CPU);
        bad+=memcmp(cpu_act,vec.up,sizeof cpu_act)!=0 || sp.failed;
        gs_rejects++;
    }
    vec.gate[511]=vec.up[511]=1.f;
    bad+=tb_pk_gate_sigmoid(&sp,vec.gate,vec.gate+1)!=TB_PK_SW_ERROR;
    bad+=tb_pk_gate_sigmoid(&sp,vec.gate+1,vec.up)!=TB_PK_SW_CPU;
    bad+=!tb_pk_drain(&sp);
#ifdef TB_PK_HOST_TEST
    struct tb_pk_sp broken={0};
    memcpy(cpu_act,vec.up,sizeof cpu_act);
    tb_pk_gs_drop=true;
    bad+=tb_pk_gate_sigmoid(&broken,vec.gate,vec.up)!=TB_PK_SW_ERROR || !broken.failed;
    tb_pk_gs_drop=false;
    bad+=!tb_pk_drain(&broken) || !broken.failed;
    bad+=tb_pk_gate_sigmoid(&broken,vec.gate,vec.up)!=TB_PK_SW_ERROR;
    bad+=memcmp(cpu_act,vec.up,sizeof cpu_act)!=0;
#endif
    return bad+gs_guards();
}

static unsigned gs_check(void)
{
    gs_table();
    unsigned bad=gs_cases();
    for (unsigned c=0; c<4 && !bad; ++c)
        for (unsigned j=0; j<(c<2?6u:3u) && !bad; ++j)
            bad+=gs_arm(c&1,j<3?j:5-j,c/2,j/3);
    for (unsigned j=0; j<3 && !bad; ++j)
        bad+=gs_arm(0,j,3,0);
    /* Tiny first-slab peak 2^-12, negative-tail contribution ~2.19e-6.
     * The Q24 tail is zero. This deliberately crosses an A8 boundary. */
    memset(gate_native,0,sizeof gate_native);
    memset(up_native,0,sizeof up_native);
    gate_native[0]=32.f; up_native[0]=0x1p-17f;
    gate_native[1]=-18.f; up_native[1]=8.f;
    for (unsigned half=0;half<2 && !bad;++half) {
        bad+=gs_arm(half,0,2,0);
        if (!bad) bad+=gs_arm(half,2,2,0);
    }
    if (!bad) bad+=gs_edges();
    if (!bad) bad+=gs_faults();
    GS_LOG("GS,END,words=%u,rejects=%u,bad=%u\n",gs_words,gs_rejects,bad);
    return bad;
}
