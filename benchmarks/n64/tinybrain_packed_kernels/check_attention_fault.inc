/* Host-only fault model for the unmodified N64 C launch/drain branches.
 * A failed wait models an ambiguous completion, never a successful join.
 * Successful mocked DMA returns zeros. Arithmetic is covered separately. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "attention_step.h"

enum { CONFIG = 0xfc0, DMA_MASK = 12, SP_STATUS_HALTED = 1, SP_STATUS_BROKE = 2 };
static uint32_t SP_DMEM[1024];
static _Alignas(16) const uint8_t image[376];
#define PhysicalAddr(x) ((uint32_t)(uintptr_t)(x))
#define data_cache_hit_writeback(p,n) ((void)(p), (void)(n))
#define data_cache_hit_writeback_invalidate(p,n) data_cache_hit_writeback(p,n)
#define data_cache_hit_invalidate(p,n) data_cache_hit_writeback(p,n)

static unsigned calls, fail_at, fail_drain, drains, launches, softmaxes;
static struct tb_pk_sp owner;

static bool wait_sp(unsigned mask, unsigned target)
{
    if (owner.failed) {
        assert(mask == (DMA_MASK | SP_STATUS_HALTED) && target == SP_STATUS_HALTED);
        ++drains;
        return !fail_drain;
    }
    assert((target == 1 || target == 3) && mask == (DMA_MASK | target));
    return ++calls != fail_at;
}

static bool transfer(unsigned addr, const void *src, unsigned bytes, bool receive)
{
    assert(addr == 0x1000 && src == image && bytes == sizeof image && !receive);
    return ++calls != fail_at;
}

static void start_tile(unsigned pc)
{
    assert(!pc);
    ++launches;
}

/* ATTENTION_AND_DRAIN */

static void normalize(float *s, int n)
{
    ++softmaxes;
    for (int i=0; i<n; ++i) s[i]=1.f/n;
}

int main(void)
{
    static struct tb_pk_kv kv;
    float q[768]={0}, key[256]={0}, val[256]={0}, out[768];
    /* #1 upload, then an idle-before-launch and return fence for all
     * eight QK/AV stages. Every failure is terminal to the caller. */
    for (fail_drain=0; fail_drain<2; ++fail_drain) {
        for (fail_at=1; fail_at<=17; ++fail_at) {
            owner=(struct tb_pk_sp){.loaded=1};
            calls=drains=launches=softmaxes=0;
            for (unsigned j=0; j<768; ++j) out[j]=42.f;
            assert(tb_pk_attention_step(&owner,&kv,0,0,NULL,key,val,NULL,NULL)
                   == TB_PK_STEP_APPENDED);
            assert(kv.live==1 && !calls && !launches && owner.loaded==1);
            enum tb_pk_step_result rc=tb_pk_attention_step(&owner,&kv,1,1,q,key,val,out,normalize);
            assert(rc==(fail_drain ? TB_PK_STEP_RETAIN : TB_PK_STEP_ERROR));
            assert(owner.failed && drains==1 && calls==fail_at);
            assert(owner.loaded==(fail_drain ? (fail_at==1 ? 1u : 5u) : 0u));
            assert(kv.live==(fail_drain ? 2u : 0u));
            unsigned complete=fail_at==1 ? 0 : (fail_at-2)/2;
            assert(launches==(fail_at-1)/2 && softmaxes==3*((complete+1)/2));
            /* Even a failed last AV has an unpublished partial output. */
            assert(out[767]==42.f);
            if (fail_at==17) assert(out[575]==0.f);
            unsigned live=kv.live;
            assert(tb_pk_attention_step(&owner,&kv,0,0,NULL,key,val,NULL,NULL)
                   == TB_PK_STEP_RETAIN);
            assert(kv.live==live && drains==1 && calls==fail_at);
            if (fail_drain) {
                fail_drain=0;
                assert(tb_pk_drain(&owner) && owner.failed && !owner.loaded);
                fail_drain=1;
            }
            /* The owner discards the failed sequence after confirmed
             * drain, then starts from a new zero-initialized SP state. */
            kv.live=0;
            owner=(struct tb_pk_sp){0};
            assert(tb_pk_attention_step(&owner,&kv,0,0,NULL,key,val,NULL,NULL)
                   == TB_PK_STEP_APPENDED);
            assert(kv.live==1 && calls==fail_at && !owner.failed);
        }
    }

    /* Numeric rejection after three completed groups must abort even
     * though SP is idle. No stale retry is possible at the next position. */
    owner=(struct tb_pk_sp){.loaded=5};
    fail_at=calls=drains=launches=softmaxes=0;
    q[767]=65536.f;
    assert(tb_pk_attention_step(&owner,&kv,0,1,q,key,val,out,normalize)==TB_PK_STEP_ERROR);
    assert(!kv.live && !owner.failed && !drains && launches==6 && softmaxes==9);
    assert(tb_pk_attention_step(&owner,&kv,1,0,NULL,key,val,NULL,NULL)==TB_PK_STEP_ERROR);
    assert(tb_pk_attention_step(&owner,&kv,0,1,NULL,key,val,out,normalize)==TB_PK_STEP_ERROR);
    assert(tb_pk_attention_step(&owner,&kv,0,2,NULL,key,val,NULL,NULL)==TB_PK_STEP_ERROR);
    assert(!kv.live && launches==6);
    puts("ATFAULT,sites=17,drained=17,retained=17,late_q=1,bad=0");
    return 0;
}
