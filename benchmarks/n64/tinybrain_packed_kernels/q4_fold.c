/* Q4 band summed on the RSP. See q4_fold.h. */
#include "q4_strip.c"
#include "q4_fold.h"

static _Alignas(16) struct {
    int32_t sum[64];
    uint16_t last[8];                            /* last tile's P multipliers */
} q4f_return[TB_PK_Q4F_SLOTS];
_Static_assert(sizeof q4f_return[0]==TB_PK_Q4F_RETURN,"fold return");
static int q4f_exp[TB_PK_Q4F_SLOTS];             /* alpha exponent of the band */

/* Shared-exponent alphas: value = round(alpha * 2^a), largest in 2^14..2^15. */
static int q4f_alpha(const struct tb_pk_input *input, unsigned slabs, int16_t *code)
{
    uint32_t peak=0;
    for (unsigned s=0;s<slabs;++s) {
        uint32_t bits;
        memcpy(&bits,input->alpha+s,sizeof bits);
        bits&=UINT32_C(0x7fffffff);
        if (bits>peak) peak=bits;
    }
    const int a=peak ? 141-(int)(peak>>23) : 0;
    /* 2^a may exceed binary32, so scale in two steps. */
    const uint32_t half_bits=(uint32_t)(127+a/2)<<23, rest_bits=(uint32_t)(127+a-a/2)<<23;
    float half, rest;
    memcpy(&half,&half_bits,sizeof half);
    memcpy(&rest,&rest_bits,sizeof rest);
    for (unsigned s=0;s<slabs;++s) {
        const float x=input->alpha[s]*half*rest;
        const int v=(int)(x+(x<0.0f ? -0.5f : 0.5f));
        code[s]=(int16_t)(v>32767 ? 32767 : v<-32767 ? -32767 : v);
    }
    return a;
}

#ifdef TB_PK_HOST_TEST
/* The microcode's integer arithmetic, one lane at a time. */
static void q4f_model(const struct tb_pk_input *input, const uint8_t *packet,
                      unsigned slabs, const int16_t *alpha, int32_t *sum, uint16_t *last)
{
    memset(sum,0,64*sizeof *sum);
    for (unsigned i=0;i<slabs*Q4S_TILES;++i) {
        const uint8_t *tile=packet+i*TB_PK_Q4_TILE;
        uint16_t raw[Q4S_WORDS];
        tb_pk_test_tile(input,i/Q4S_TILES,tile,raw);
        for (unsigned k=0;k<TB_PK_LANES;++k) {
            const int16_t p=(int16_t)read_be(tile+1152+2*k), n=(int16_t)read_be(tile+1168+2*k);
            const int64_t t=8*((int64_t)raw_word(raw,k)*p+(int64_t)raw_word(raw+16,k)*n)>>16;
            sum[(i%Q4S_TILES)*TB_PK_LANES+k]+=(int32_t)((t*alpha[i/Q4S_TILES])>>16);
            last[k]=(uint16_t)p;
        }
    }
}
#else
extern const uint8_t tb_pk_q4f_start_code[], tb_pk_q4f_end_code[];
enum { CODE_Q4F=CODE_Q4S+1, Q4F_ALPHA=0xfb0 };
#endif

bool tb_pk_q4f_start(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                     const void *packet, size_t bytes, unsigned slot)
{
    if (!sp || sp->failed || !input || !packet || slot>=TB_PK_Q4F_SLOTS ||
        (((uintptr_t)input|(uintptr_t)packet)&15) || input->format!=TB_PK_Q4 ||
        (input->cols!=512 && input->cols!=768) ||
        bytes!=tb_pk_band_bytes(TB_PK_Q4,input->cols,64)) return false;
    const unsigned slabs=input->cols/256;
    int16_t alpha[4]={0};
    q4f_exp[slot]=q4f_alpha(input,slabs,alpha);
#ifdef TB_PK_HOST_TEST
    q4f_model(input,packet,slabs,alpha,q4f_return[slot].sum,q4f_return[slot].last);
#else
    if (!wait_sp(SP_STATUS_HALTED|DMA_MASK,SP_STATUS_HALTED)) goto fault;
    if (sp->loaded!=CODE_Q4F) {
        const size_t size=(uintptr_t)tb_pk_q4f_end_code-(uintptr_t)tb_pk_q4f_start_code;
        if (!size || (size&7) || size>4096 || ((uintptr_t)tb_pk_q4f_start_code&7) ||
            !transfer(0x1000,tb_pk_q4f_start_code,size,false) ||
            !transfer(0xfa0,q4_constants,sizeof q4_constants,false)) goto fault;
        sp->loaded=CODE_Q4F;
    }
    /* No line of the return may be written back over the RSP's data. */
    data_cache_hit_invalidate(&q4f_return[slot],sizeof q4f_return[slot]);
    data_cache_hit_writeback(input->act.q4,slabs*TB_PK_Q4_ACT);
    SP_DMEM[Q4F_ALPHA/4]=(uint32_t)(uint16_t)alpha[0]<<16|(uint16_t)alpha[1];
    SP_DMEM[Q4F_ALPHA/4+1]=(uint32_t)(uint16_t)alpha[2]<<16;
    SP_DMEM[CONFIG/4]=PhysicalAddr(packet);
    SP_DMEM[CONFIG/4+1]=PhysicalAddr(input->act.q4);
    SP_DMEM[CONFIG/4+2]=PhysicalAddr(&q4f_return[slot]);
    SP_DMEM[CONFIG/4+3]=slabs;
    SP_DMEM[CONFIG/4+4]=0;
    MEMORY_BARRIER();
    start_tile(0);
#endif
    return true;
#ifndef TB_PK_HOST_TEST
fault:
    sp->failed=true;
    return false;
#endif
}

bool tb_pk_q4f_done(void)
{
#ifdef TB_PK_HOST_TEST
    return true;
#else
    const unsigned halt=SP_STATUS_HALTED|SP_STATUS_BROKE;
    return (*SP_STATUS & (halt|DMA_MASK))==halt;
#endif
}

bool tb_pk_q4f_join(struct tb_pk_sp *sp, unsigned slot)
{
    if (!sp || sp->failed || slot>=TB_PK_Q4F_SLOTS) return false;
#ifndef TB_PK_HOST_TEST
    const unsigned halt=SP_STATUS_HALTED|SP_STATUS_BROKE;
    if (!wait_sp(halt|DMA_MASK,halt) ||
        SP_DMEM[CONFIG/4+4]!=PhysicalAddr(&q4f_return[slot])) {
        sp->failed=true;
        return false;
    }
#endif
    return true;
}

void tb_pk_q4f_convert(unsigned slot, float *out)
{
    const int32_t *sum=q4f_return[slot].sum;
    int e=0;
    for (unsigned k=0;k<8;++k) e|=(q4f_return[slot].last[k]&1)<<k;
    /* sum = value * 2^(e + a - 29) */
    const int unit=127+29-e-q4f_exp[slot];
    const uint32_t bits=unit>0 ? (uint32_t)unit<<23 : 0;
    float scale;
    memcpy(&scale,&bits,sizeof scale);
    /* Four at a time keeps the FPU's convert and multiply busy. */
    for (unsigned r=0;r<64;r+=4) {
        const float a=(float)sum[r], b=(float)sum[r+1], c=(float)sum[r+2], d=(float)sum[r+3];
        out[r]=a*scale; out[r+1]=b*scale; out[r+2]=c*scale; out[r+3]=d*scale;
    }
}

bool tb_pk_project_q4_fold(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                           const void *packet, size_t bytes, unsigned rows, float *out)
{
    if (rows!=64 || !out || ((uintptr_t)out&3) ||
        !tb_pk_q4f_start(sp,input,packet,bytes,0) || !tb_pk_q4f_join(sp,0)) return false;
    tb_pk_q4f_convert(0,out);
    return true;
}
