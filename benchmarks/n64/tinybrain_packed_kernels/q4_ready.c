/* Compile as a single translation unit. No persistent change to Q4S. */
#include "q4_strip.c"
#include "q4_ready.h"

enum { CODE_Q4D=31, CODE_Q4R=32 };
struct qr_return { int32_t p[8], n[8]; float d[8], m[8]; };
_Static_assert(sizeof(struct qr_return)==128 && sizeof(float)==4, "return ABI");
_Static_assert(528<=0x300 && 0x300+1184==0x7a0 && 0x7a0+1184==0xc40 &&
               0xc40+3*128<=0xfa0 && 0xfa0+32==0xfc0, "Q4 ready DMEM");
static _Alignas(16) struct {
#ifdef TB_PK_Q4S_TEST
    uint32_t lo[4];
#endif
    struct qr_return rows[24];
#ifdef TB_PK_Q4S_TEST
    uint32_t hi[4];
#endif
} qr;

#ifdef TB_PK_Q4S_TEST
void tb_pk_q4r_poison(void)
{
    memset(&qr,0xa5,sizeof qr);
#ifndef TB_PK_HOST_TEST
    data_cache_hit_writeback_invalidate(&qr,sizeof qr);
#endif
}
bool tb_pk_q4r_guards(unsigned cols)
{
#ifndef TB_PK_HOST_TEST
    data_cache_hit_invalidate(&qr,sizeof qr);
#endif
    for (unsigned i=0;i<4;++i)
        if (qr.lo[i]!=0xa5a5a5a5u || qr.hi[i]!=0xa5a5a5a5u) return false;
    const uint8_t *buf=(const uint8_t *)&qr.rows;
    for (unsigned i=(cols/32)*128;i<sizeof qr.rows;++i)
        if (buf[i]!=0xa5) return false;
    return true;
}
#endif

#ifdef TB_PK_HOST_TEST
/* Mirror DMEM word construction and widening without host FP conversion. */
static uint32_t qr_scale(unsigned x)
{
    unsigned m=x&32767, b=m>=31744 ? 224 : 112;
    if (!m) return (x&32768u)<<16;
    while (m<1024) {m*=2; --b;}
    return ((x&32768u)<<16) | ((m<<13)+(b<<23));
}

static void qr_simulate(const uint16_t *words, const uint8_t *meta, struct qr_return *r)
{
    for (int j=0;j<8;++j) {
        r->p[j]=raw_word(words,j);
        r->n[j]=raw_word(words+16,j);
        const uint32_t d=qr_scale(read_be(meta+2*j)), m=qr_scale(read_be(meta+16+2*j));
        memcpy(&r->d[j],&d,4);
        memcpy(&r->m[j],&m,4);
    }
}
#else
extern const uint8_t tb_pk_q4d_start[],tb_pk_q4d_end[],tb_pk_q4r_start[],tb_pk_q4r_end[];
static const _Alignas(16) uint16_t qr_config[16]={
    0x0780,8192,256,0x7fff,0x8000,0x7c00,0x3800,0x7000,
    1024,0xff80,128,0,0,0,0,0
};

static bool qr_load(struct tb_pk_sp *sp,bool ready)
{
    unsigned id=ready?CODE_Q4R:CODE_Q4D;
    const uint8_t *start=ready?tb_pk_q4r_start:tb_pk_q4d_start;
    size_t n=(uintptr_t)(ready?tb_pk_q4r_end:tb_pk_q4d_end)-(uintptr_t)start;
    if (!wait_sp(SP_STATUS_HALTED|DMA_MASK,SP_STATUS_HALTED)) return false;
    if (sp->loaded==id) return true;
    sp->loaded=0;
    if (!n || n>2048 || (n&7) || ((uintptr_t)start&7) ||
        !transfer(0x1000,start,n,false) ||
        !transfer(0xfa0,qr_config,ready?32:16,false)) return false;
    sp->loaded=id;
    return true;
}
#endif

#ifdef TB_PK_AUDIT
unsigned tb_pk_q4r_bad_bits, tb_pk_q4r_bits_only;
static void qr_check(const struct qr_return *r,const uint8_t *meta)
{
    uint16_t words[32];
    for (unsigned j=0;j<16;++j) {
        uint32_t v=j<8 ? (uint32_t)r->p[j] : (uint32_t)r->n[j-8];
        unsigned k=j<8?j:j+8;
        words[k]=v>>16;
        words[k+8]=(uint16_t)v;
        uint32_t got,want;
        unsigned h=read_be(meta+2*j);
        if ((h&0x7c00)==0x7c00) {
            /* Compare bits without sending signaling NaNs through COP1. */
            want=((h&0x8000)<<16) | 0x7f800000u | ((h&1023u)<<13);
        } else {
            const float f=half_float(h);
            memcpy(&want,&f,4);
        }
        memcpy(&got,j<8?&r->d[j]:&r->m[j-8],4);
        tb_pk_q4r_bad_bits+=got!=want;
    }
    tb_pk_audit_tile(words,true);
}
#endif

static inline void qr_ordered(const struct qr_return *restrict r,float a,float *restrict y)
{
    /* Interleave independent lanes only. Even the first += is from +0. */
    for (unsigned j=0;j<8;j+=4) {
        float p0=r->d[j]*(float)r->p[j], p1=r->d[j+1]*(float)r->p[j+1];
        float p2=r->d[j+2]*(float)r->p[j+2], p3=r->d[j+3]*(float)r->p[j+3];
        float n0=r->m[j]*(float)r->n[j], n1=r->m[j+1]*(float)r->n[j+1];
        float n2=r->m[j+2]*(float)r->n[j+2], n3=r->m[j+3]*(float)r->n[j+3];
        y[j]+=a*(p0-n0);
        y[j+1]+=a*(p1-n1);
        y[j+2]+=a*(p2-n2);
        y[j+3]+=a*(p3-n3);
    }
}

static inline bool qr_run(struct tb_pk_sp *sp,const struct tb_pk_input *in,const void *packet,
                          size_t bytes,unsigned rows,float *out,bool ready)
{
    if (!sp || sp->failed || !in || !packet || !out || rows!=64 ||
        (((uintptr_t)in|(uintptr_t)packet)&15) || ((uintptr_t)out&3) ||
        in->format!=TB_PK_Q4 || (in->cols!=512 && in->cols!=768) ||
        bytes!=tb_pk_band_bytes(TB_PK_Q4,in->cols,64)) return false;
    const unsigned slabs=in->cols/256, count=8*slabs;
#ifndef TB_PK_HOST_TEST
    void *dest=ready?(void *)qr.rows:(void *)q4s_raw.tile;
    unsigned length=count*(ready?128:64);
    if (!qr_load(sp,ready)) goto error;
    data_cache_hit_writeback_invalidate(dest,length);
    data_cache_hit_writeback(in->act.q4,slabs*TB_PK_Q4_ACT);
    volatile uint32_t *cmd=&SP_DMEM[CONFIG/4];
    cmd[0]=PhysicalAddr(packet);
    cmd[1]=PhysicalAddr(in->act.q4);
    cmd[2]=PhysicalAddr(dest);
    cmd[3]=slabs;
    cmd[4]=0;
    *SP_STATUS=Q4S_CLEAR;
    MEMORY_BARRIER();
    start_tile(0);
#endif
    memset(out,0,64*sizeof *out);
    unsigned begin=0;
    for (unsigned g=0;g<9;++g) {
        const unsigned end=g==8?count:slabs*(g+1)-1;
#ifdef TB_PK_HOST_TEST
#ifdef TB_PK_Q4S_TEST
        if (tb_pk_q4s_drop==g+1) goto error;
#endif
        for (unsigned t=begin;t<end;++t) {
            const uint8_t *tile=(const uint8_t *)packet+t*1184;
            tb_pk_test_tile(in,t/8,tile,q4s_raw.tile[t]);
            if (ready) qr_simulate(q4s_raw.tile[t],tile+1152,&qr.rows[t]);
        }
#else
        if (g<8) {
            unsigned flag=SP_STATUS_SIG0<<g;
            if (!wait_sp(flag,flag)) goto error;
        } else {
            unsigned stopped=SP_STATUS_HALTED|SP_STATUS_BROKE;
            if (!wait_sp(stopped|DMA_MASK,stopped) || (*SP_STATUS&Q4S_FLAGS)!=Q4S_FLAGS ||
                cmd[4]!=PhysicalAddr(dest)+length) goto error;
            *SP_STATUS=Q4S_CLEAR;
        }
        MEMORY_BARRIER();
#endif
        if (ready) {
#ifndef TB_PK_HOST_TEST
            data_cache_hit_invalidate(&qr.rows[begin],128*(end-begin));
#endif
            for (unsigned i=begin;i<end;++i) {
#ifdef TB_PK_AUDIT
                qr_check(&qr.rows[i],(const uint8_t *)packet+i*1184+1152);
                if (tb_pk_q4r_bits_only) continue;
#endif
                qr_ordered(&qr.rows[i],in->alpha[i/8],out+8*(i%8));
            }
        } else {
            q4s_fold(in,packet,out,begin,end);
        }
        begin=end;
    }
    return true;
#if !defined(TB_PK_HOST_TEST) || defined(TB_PK_Q4S_TEST)
error:
    sp->failed=true;
    return false;
#endif
}

#define QR_PROJECT(name,ready) \
bool name(struct tb_pk_sp *sp,const struct tb_pk_input *in,const void *packet, \
          size_t bytes,unsigned rows,float *out) \
{ return qr_run(sp,in,packet,bytes,rows,out,ready); }
QR_PROJECT(tb_pk_project_q4_ready,true)
QR_PROJECT(tb_pk_project_q4_dot,false)
#undef QR_PROJECT
