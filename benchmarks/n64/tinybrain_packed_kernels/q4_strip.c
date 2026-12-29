/* Standalone extension. Inherit exactly the reader's prepare, half
 * conversion, reducer, bounded wait, DMA helpers and final drain. */
#include "packed_kernels.c"
#include "q4_strip.h"

enum { Q4S_TILES=8, Q4S_WORDS=32, Q4S_RAW=64, Q4S_SIGNALS=8 };
_Static_assert(TB_PK_Q4_TILE==1152+32 && TB_PK_Q4_ACT==528 &&
               sizeof(((struct tb_pk_input *)0)->act.q4[0])==528 &&
               TB_PK_LANES*Q4S_TILES==64 && TB_PK_MAX_SLABS==3, "strip ABI");
_Static_assert(528<=0x300 && 0x300+1152==0x780 && 0x780+1152==0xc00 &&
               0xc00+3*Q4S_RAW<=0xfa0 && 0xfa0+16<=0xfc0 && 0xfd0+4<=4096,
               "Q4 strip DMEM");

/* No two return groups ever own the same D-cache line. */
static _Alignas(16) struct {
#ifdef TB_PK_Q4S_TEST
    uint32_t low[4];
#endif
    uint16_t tile[Q4S_TILES*TB_PK_MAX_SLABS][Q4S_WORDS];
#ifdef TB_PK_Q4S_TEST
    uint32_t high[4];
#endif
} q4s_raw;

#ifdef TB_PK_Q4S_TEST
void tb_pk_q4s_poison(void)
{
    memset(&q4s_raw,0xa5,sizeof q4s_raw);
#ifndef TB_PK_HOST_TEST
    data_cache_hit_writeback_invalidate(&q4s_raw,sizeof q4s_raw);
#endif
}

bool tb_pk_q4s_guards(unsigned cols)
{
#ifndef TB_PK_HOST_TEST
    data_cache_hit_invalidate(&q4s_raw,sizeof q4s_raw);
#endif
    for (unsigned i=0;i<4;++i)
        if (q4s_raw.low[i]!=0xa5a5a5a5u || q4s_raw.high[i]!=0xa5a5a5a5u)
            return false;
    for (unsigned t=cols/32;t<Q4S_TILES*TB_PK_MAX_SLABS;++t)
        for (unsigned i=0;i<Q4S_WORDS;++i)
            if (q4s_raw.tile[t][i]!=0xa5a5u) return false;
    return true;
}
#ifdef TB_PK_HOST_TEST
unsigned tb_pk_q4s_drop;
#endif
#endif

#ifndef TB_PK_HOST_TEST
extern const uint8_t tb_pk_q4s_start[], tb_pk_q4s_end[];
enum {
    CODE_Q4S=CODE_Q8+4, /* +1 attention, +2 SwiGLU, +3 router */
    Q4S_CLEAR=SP_WSTATUS_CLEAR_SIG0|SP_WSTATUS_CLEAR_SIG1|SP_WSTATUS_CLEAR_SIG2|
              SP_WSTATUS_CLEAR_SIG3|SP_WSTATUS_CLEAR_SIG4|SP_WSTATUS_CLEAR_SIG5|
              SP_WSTATUS_CLEAR_SIG6|SP_WSTATUS_CLEAR_SIG7,
    Q4S_FLAGS=255u*SP_STATUS_SIG0
};
_Static_assert(SP_STATUS_SIG7==(SP_STATUS_SIG0<<7) &&
               SP_WSTATUS_SET_SIG7==(SP_WSTATUS_SET_SIG0<<14), "SP status");

static bool q4s_load(struct tb_pk_sp *sp)
{
    if (!wait_sp(SP_STATUS_HALTED|DMA_MASK,SP_STATUS_HALTED)) return false;
    if (sp->loaded==CODE_Q4S) return true;
    size_t size=(uintptr_t)tb_pk_q4s_end-(uintptr_t)tb_pk_q4s_start;
    if (!size || (size&7) || size>2048 || ((uintptr_t)tb_pk_q4s_start&7) ||
        !transfer(0x1000,tb_pk_q4s_start,size,false) ||
        !transfer(0xfa0,q4_constants,sizeof q4_constants,false)) return false;
    sp->loaded=CODE_Q4S;
    return true;
}
#endif

static void q4s_fold(const struct tb_pk_input *input, const uint8_t *packet,
                     float *out, unsigned begin, unsigned end)
{
#ifndef TB_PK_HOST_TEST
    data_cache_hit_invalidate(q4s_raw.tile[begin],(end-begin)*Q4S_RAW);
#endif
    for (unsigned i=begin;i<end;++i) {
        const unsigned slab=i/Q4S_TILES;
        const uint8_t *source=packet+i*TB_PK_Q4_TILE;
        uint16_t *words=q4s_raw.tile[i];
#ifdef TB_PK_AUDIT
        tb_pk_audit_tile(words,true);
#endif
        reduce(input,slab,source+1152,words,out+(i%Q4S_TILES)*TB_PK_LANES);
    }
}

static bool q4s_run(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                    const void *packet, size_t bytes, unsigned rows, float *out,
                    bool delayed)
{
    if (!sp || sp->failed || !input || !packet || !out ||
        (((uintptr_t)input|(uintptr_t)packet)&15) || ((uintptr_t)out&3) ||
        rows!=64 || input->format!=TB_PK_Q4 ||
        (input->cols!=512 && input->cols!=768) ||
        bytes!=tb_pk_band_bytes(TB_PK_Q4,input->cols,rows)) return false;
    const unsigned slabs=input->cols/256, tiles=slabs*Q4S_TILES;
#ifndef TB_PK_HOST_TEST
    if (!q4s_load(sp)) goto fault;
    data_cache_hit_writeback_invalidate(q4s_raw.tile,tiles*Q4S_RAW);
    data_cache_hit_writeback(input->act.q4,slabs*TB_PK_Q4_ACT);
    SP_DMEM[CONFIG/4]=PhysicalAddr(packet);
    SP_DMEM[CONFIG/4+1]=PhysicalAddr(input->act.q4);
    SP_DMEM[CONFIG/4+2]=PhysicalAddr(q4s_raw.tile);
    SP_DMEM[CONFIG/4+3]=slabs;
    SP_DMEM[CONFIG/4+4]=0;
    *SP_STATUS=Q4S_CLEAR;
    MEMORY_BARRIER();
    start_tile(0);
#endif
    memset(out,0,rows*sizeof *out);
    unsigned done=0;
    for (unsigned group=0;group<=Q4S_SIGNALS;++group) {
        const bool last=group==Q4S_SIGNALS;
        const unsigned end=last?tiles:(group+1)*slabs-1;
#ifdef TB_PK_HOST_TEST
        for (unsigned i=group?group*slabs-1:0;i<end;++i)
            tb_pk_test_tile(input,i/Q4S_TILES,(const uint8_t *)packet+i*TB_PK_Q4_TILE,
                            q4s_raw.tile[i]);
#ifdef TB_PK_Q4S_TEST
        if (tb_pk_q4s_drop==group+1) goto fault;
#endif
#else
        if (!last) {
            if (delayed) continue;
            unsigned signal=SP_STATUS_SIG0<<group;
            if (!wait_sp(signal,signal)) goto fault;
        } else {
            const unsigned halt=SP_STATUS_HALTED|SP_STATUS_BROKE;
            if (!wait_sp(halt|DMA_MASK,halt) ||
                (*SP_STATUS & Q4S_FLAGS)!=Q4S_FLAGS ||
                SP_DMEM[CONFIG/4+4]!=PhysicalAddr(q4s_raw.tile)+tiles*Q4S_RAW)
                goto fault;
            *SP_STATUS=Q4S_CLEAR;
        }
        MEMORY_BARRIER();
#endif
        if (!delayed || last) {
            q4s_fold(input,packet,out,done,end);
            done=end;
        }
    }
    return true;
#if !defined(TB_PK_HOST_TEST) || defined(TB_PK_Q4S_TEST)
fault:
    sp->failed=true;
    return false;
#endif
}

bool tb_pk_project_q4_strip(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                            const void *packet, size_t bytes, unsigned rows, float *out)
{
    return q4s_run(sp,input,packet,bytes,rows,out,false);
}

#ifdef TB_PK_Q4S_TEST
bool tb_pk_project_q4_delayed(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                              const void *packet, size_t bytes, unsigned rows, float *out)
{
    return q4s_run(sp,input,packet,bytes,rows,out,true);
}
#endif
