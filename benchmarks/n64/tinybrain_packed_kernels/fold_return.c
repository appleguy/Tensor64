/* Standalone packed-kernel variant. No reader hooks or shared tags.
 * Use the same ownership, preparation and drain protocol as tb_pk_project.
 * Only the SP assembles words and widens scales. CPU keeps ordered FP32. */
#include "packed_kernels.c"

struct fr_line {
    int32_t dot[8];
    float scale[8];
};
struct fr_slot {
    struct fr_line line;
    uint8_t gap[32];
};
_Static_assert(sizeof(struct fr_slot)==96 && sizeof(struct fr_line)==64, "return DMA");
static _Alignas(16) struct {
    uint32_t pre[4];
    union {
        struct fr_line value[8];
        struct fr_slot head[2][13];
    };
    uint32_t post[4];
} fr;

#ifdef TB_PK_AUDIT
extern void fr_verify(unsigned tile,unsigned group,const int32_t *,const float *);
void fr_poison(void) {
    memset(&fr,0xa5,sizeof fr);
#ifndef TB_PK_HOST_TEST
    data_cache_hit_writeback_invalidate(&fr,sizeof fr);
#endif
}
bool fr_guard(unsigned rows) {
#ifndef TB_PK_HOST_TEST
    data_cache_hit_invalidate(&fr,sizeof fr);
#endif
    const unsigned char *p=(const unsigned char *)&fr;
    for (unsigned i=0;i<sizeof fr;++i) {
        unsigned offset=i-sizeof fr.pre;
        bool live=rows==64 ? offset<sizeof fr.value :
            offset<sizeof fr.head && (offset/96)%13<rows/8 && offset%96<64;
        if (!live && p[i]!=0xa5) return false;
    }
    return true;
}
#endif

static void fr_value_fold(const float *a, float *out) {
    for (unsigned i=0;i<8;i+=4) {
        float x=out[i],y=out[i+1],z=out[i+2],w=out[i+3];
        for (unsigned g=0;g<8;++g) {
            const struct fr_line *p=&fr.value[g];
            x+=(float)p->dot[i]*(a[g]*p->scale[i]);
            y+=(float)p->dot[i+1]*(a[g]*p->scale[i+1]);
            z+=(float)p->dot[i+2]*(a[g]*p->scale[i+2]);
            w+=(float)p->dot[i+3]*(a[g]*p->scale[i+3]);
        }
        out[i]=x; out[i+1]=y; out[i+2]=z; out[i+3]=w;
    }
}

static void fr_head_fold(unsigned slab,unsigned tiles,float alpha,float *out) {
    for (unsigned i=0;i<tiles;++i) {
        struct fr_line *p=&fr.head[slab&1][i].line;
#ifndef TB_PK_HOST_TEST
        data_cache_hit_invalidate(p,64);
#endif
#ifdef TB_PK_AUDIT
        fr_verify(slab*tiles+i,0,p->dot,p->scale);
#endif
        for (unsigned j=0;j<8;++j)
            out[i*8+j]+=(float)p->dot[j]*(alpha*p->scale[j]);
    }
}

#ifdef TB_PK_HOST_TEST
/* Word-level oracle for the vector widening loop, including signed zero. */
static float fr_half(unsigned h) {
    unsigned m=h&32767, sign=(h&32768)<<16;
    int bias=m>=31744 ? 28672 : 14336;
    if (!m) m=1024,bias=-128;
    while (m<1024) m*=2,bias-=128;
    uint32_t word=sign|((uint32_t)((int)(m>>3)+bias)<<16)|((m<<13)&65535);
    float result;
    memcpy(&result,&word,4);
    return result;
}
#else
extern const uint8_t retv_start[],retv_end[],reth_start[],reth_end[];
static _Alignas(16) const uint16_t fr_const[8]={256,0x7fff,0x8000,1024,14336,128,8192,31744};
static bool fr_upload(struct tb_pk_sp *sp,bool v) {
    unsigned tag=v?41:42;
    if (sp->loaded==tag) return true;
    const uint8_t *code=v?retv_start:reth_start;
    size_t len=(uintptr_t)(v?retv_end:reth_end)-(uintptr_t)code;
    if (!len || len>0x800 || (len&7) || ((uintptr_t)code&7) ||
        !transfer(0x1000,code,len,false) ||
        (!v && !transfer(0xfa0,q6_constants,sizeof q6_constants,false)) ||
        !transfer(0xfe0,fr_const,sizeof fr_const,false))
        return false;
    sp->loaded=tag;
    return true;
}
#endif

bool tb_pk_project_return(struct tb_pk_sp *sp,const struct tb_pk_input *in,
                          const void *src,size_t bytes,unsigned rows,float *out) {
    if (!sp || sp->failed || !in || !src || ((uintptr_t)src&15) || !out || in->cols!=768)
        return false;
    bool v=in->format==TB_PK_Q8_A12;
    if ((v ? rows!=64 : in->format!=TB_PK_Q6_HALF || (rows!=104 && rows!=72)) ||
        bytes!=tb_pk_band_bytes(in->format,768,rows)) return false;
    const uint8_t *p=src;
#ifndef TB_PK_HOST_TEST
    const unsigned done=SP_STATUS_HALTED|SP_STATUS_BROKE;
    if (!fr_upload(sp,v)) goto fault;
    data_cache_hit_writeback_invalidate(fr.value,v?sizeof fr.value:sizeof fr.head);
#endif
    memset(out,0,rows*sizeof *out);
    if (v) {
        for (unsigned i=0;i<24;++i,p+=TB_PK_Q8_TILE) {
            const int16_t *a=in->act.q8.code[i/8];
#ifndef TB_PK_HOST_TEST
            if ((i%8==0 && !transfer(0x880,a,512,false)) ||
                !transfer(0,p,TB_PK_Q8_TILE,false)) goto fault;
            start_tile(0);
#endif
            if (i) fr_value_fold(in->act.q8.scale+((i-1)/8)*8,out+((i-1)%8)*8);
#ifdef TB_PK_HOST_TEST
            uint16_t words[128];
            model_q8(a,p,words);
            for (unsigned g=0;g<8;++g)
                for (unsigned j=0;j<8;++j) {
                    const uint8_t *m=p+2048+16*g+2*j;
                    fr.value[g].dot[j]=raw_word(words+16*g,j)/256;
                    fr.value[g].scale[j]=fr_half(m[0]+256u*m[1]);
                }
#else
            if (!wait_sp(done,done) || !transfer(0xa80,fr.value,sizeof fr.value,true)) goto fault;
            data_cache_hit_invalidate(fr.value,sizeof fr.value);
#endif
#ifdef TB_PK_AUDIT
            for (unsigned g=0;g<8;++g) fr_verify(i,g,fr.value[g].dot,fr.value[g].scale);
#endif
        }
        fr_value_fold(in->act.q8.scale+16,out+56);
        return true;
    }
    const unsigned tiles=rows/8;
    for (unsigned slab=0;slab<3;++slab,p+=tiles*TB_PK_Q6_TILE) {
#ifdef TB_PK_HOST_TEST
        for (unsigned i=0;i<tiles;++i) {
            uint16_t words[16];
            const uint8_t *tile=p+i*TB_PK_Q6_TILE;
            tb_pk_test_tile(in,slab,tile,words);
            struct fr_line *r=&fr.head[slab&1][i].line;
            for (unsigned j=0;j<8;++j) {
                r->dot[j]=raw_word(words,j);
                r->scale[j]=fr_half(read_be(tile+1664+2*j));
            }
        }
#else
        const void *a=&in->act.q6[slab];
        data_cache_hit_writeback(a,TB_PK_Q6_ACT);
        if (!transfer(0,a,TB_PK_Q6_ACT,false) || !transfer(0x240,p,TB_PK_Q6_TILE,false)) goto fault;
        SP_DMEM[CONFIG/4]=PhysicalAddr(p);
        SP_DMEM[CONFIG/4+1]=PhysicalAddr(&fr.head[slab&1][0]);
        SP_DMEM[CONFIG/4+2]=tiles;
        SP_DMEM[CONFIG/4+3]=0;
        *SP_PC=0;
        MEMORY_BARRIER();
        *SP_STATUS=SP_WSTATUS_CLEAR_HALT|SP_WSTATUS_CLEAR_BROKE|
            SP_WSTATUS_CLEAR_INTR_BREAK|SP_WSTATUS_CLEAR_INTR|
            SP_WSTATUS_CLEAR_SIG0|SP_WSTATUS_CLEAR_SIG1;
#endif
        if (slab) fr_head_fold(slab-1,tiles,in->alpha[slab-1],out);
#ifndef TB_PK_HOST_TEST
        if (!wait_sp(done|DMA_MASK,done)) goto fault;
#endif
    }
    fr_head_fold(2,tiles,in->alpha[2],out);
    return true;
#ifndef TB_PK_HOST_TEST
fault:
    sp->failed=true;
    return false;
#endif
}
