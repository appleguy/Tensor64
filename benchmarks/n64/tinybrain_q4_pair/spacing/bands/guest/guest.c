#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef Q4BG_N64
#include <libdragon.h>
#include "common/t64_status.h"
#include "crash_recovery.h"
#include "sc64aux.h"
#define ROW_LOG debugf
#else
#define ROW_LOG printf
#endif

static inline float scale_of(const uint8_t *p)
{
    unsigned h = p[0] | (unsigned)p[1] << 8;
    unsigned mag = h & 0x7fff;
    if (mag < 1024)
        return (int)mag * ((h & 32768) ? -0x1p-24f : 0x1p-24f);
    uint32_t bits = (h & 32768) << 16 | ((mag << 13) + 0x38000000u);
    float result;
    memcpy(&result, &bits, sizeof result);
    return result;
}

#include "../../../q4_pair.h"
#include "../traversal.h"

enum { ROWS=241, INPUTS=23, COLS=768, SKEW=224, ROW_BYTES=432,
       BAND_BYTES=ROWS*ROW_BYTES, RAM=8*1024*1024 };
static const uint32_t poison = 0x7fc01234u;
static const char arms[] = "srwrwsswrwrs";
struct slot {
    float residual[COLS], x[COLS], q[COLS];
    uint8_t unused[22560-3*COLS*sizeof(float)];
};
static _Alignas(8192) struct {
    uint8_t prefix[0x300];
    struct slot jobs[INPUTS];
    uint8_t suffix[16];
} arena;
static _Alignas(8192) struct {
    uint8_t prefix[0x700];
    uint8_t bytes[SKEW+BAND_BYTES];
    uint8_t suffix[16];
} carrier;
static uint32_t reference[INPUTS][ROWS];

_Static_assert(sizeof(struct slot)==22560 && offsetof(struct slot,x)==0xc00 &&
               offsetof(struct slot,q)==0x1800, "native token layout");

static uint32_t count(void)
{
#ifdef Q4BG_N64
    uint32_t u;
    __asm__ volatile (".set push\n.set noreorder\n"
                      "mfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"
                      : "=r"(u) :: "memory");
    return u;
#else
    return 0;
#endif
}

static uint32_t bits(float value)
{
    uint32_t u;
    memcpy(&u, &value, sizeof u);
    return u;
}

static uint32_t digest_bytes(uint32_t h, const void *data, size_t n)
{
    const uint8_t *p = data;
    for (size_t i=0; i<n; ++i) h = (h ^ p[i])*16777619u;
    return h;
}

static uint32_t guard_digest(void)
{
    uint32_t h = digest_bytes(2166136261u, &carrier, sizeof carrier);
    h = digest_bytes(h, arena.prefix, sizeof arena.prefix);
    for (int t=0; t<INPUTS; ++t) {
        const struct slot *s = &arena.jobs[t];
        h = digest_bytes(h, s, offsetof(struct slot,q));
        h = digest_bytes(h, &s->q[ROWS], (COLS-ROWS)*sizeof(float));
        h = digest_bytes(h, s->unused, sizeof s->unused);
    }
    return digest_bytes(h, arena.suffix, sizeof arena.suffix);
}

static uint32_t random_code(uint32_t *seed)
{
    *seed = *seed*1664525u + 1013904223u;
    return *seed;
}

static void initialize(void)
{
    static const uint16_t d[]={0x3555,0x3a00,0x25a3,0x3e00,0x8400,0x03ff,0,0x8001};
    uint32_t seed=347;
    memset(&arena,0xa5,sizeof arena);
    memset(&carrier,0x5a,sizeof carrier);
    for (int b=0; b<ROWS*3; ++b) {
        uint8_t *p=carrier.bytes+SKEW+144*b;
        for (int j=4; j<144; ++j) p[j]=random_code(&seed)>>24;
        for (int j=0; j<2; ++j) {
            uint16_t h=d[(b+3*j)%8];
            p[2*j]=h&255;
            p[2*j+1]=h>>8;
        }
    }
    for (int t=0; t<INPUTS; ++t)
        for (int j=0; j<COLS; ++j)
            arena.jobs[t].x[j]=((int)(random_code(&seed)>>16)-32768)*0x1p-15f;
}

__attribute__((noinline)) static float scalar768(const uint8_t *w,const float *x)
{
    return tb_v8_dot_q4(w,x,COLS);
}

__attribute__((noinline)) static void pair768(const uint8_t *w,const float *x,const float *y,
                                              float *a,float *b)
{
    tb_v8_dot_q4_pair(w,x,y,COLS,a,b);
}

static void visit(void *data, int begin, int end, int a, int b)
{
    const uint8_t *w=data;
    const float *x=arena.jobs[a].x;
    float *out=arena.jobs[a].q;
    if (b<0) {
        for (int r=begin; r<end; ++r)
            out[r]=scalar768(w+r*ROW_BYTES,x);
    } else {
        const float *y=arena.jobs[b].x;
        float *other=arena.jobs[b].q;
        for (int r=begin; r<end; ++r)
            pair768(w+r*ROW_BYTES,x,y,&out[r],&other[r]);
    }
}

static void scalar(void)
{
    tb_q4_band_visit_rows(ROWS,INPUTS,1,TB_Q4_SCALAR,visit,carrier.bytes+SKEW);
}
static void row_major(void)
{
    tb_q4_band_visit_rows(ROWS,INPUTS,1,TB_Q4_SPACED,visit,carrier.bytes+SKEW);
}
static void whole(void)
{
    tb_q4_band_visit_rows(ROWS,INPUTS,ROWS,TB_Q4_SPACED,visit,carrier.bytes+SKEW);
}

static void prepare(void)
{
    for (int t=0; t<INPUTS; ++t)
        for (int r=0; r<ROWS; ++r)
            memcpy(&arena.jobs[t].q[r], &poison, sizeof poison);
#ifdef Q4BG_N64
    data_cache_hit_writeback_invalidate(&arena, sizeof arena);
    data_cache_hit_writeback_invalidate(&carrier, sizeof carrier);
#endif
}

static int execute(unsigned memory)
{
    unsigned taddr=(unsigned)(uintptr_t)arena.jobs;
    unsigned baddr=(unsigned)(uintptr_t)carrier.bytes;
    unsigned map=(taddr&8191)==0x300 && (baddr&8191)==0x700;
    ROW_LOG("Q4BG,BOOT,build=q4band28,memory=%u,tile=0x%08x,band=0x%08x,map=%u\n",
            memory,taddr,baddr,map);
    ROW_LOG("Q4BG,PLAN,arms=srw/rws/swr/wrs,rows=241,inputs=23,cols=768,skew=224,pi=0\n");
    if (memory!=RAM || !map) {
        ROW_LOG("Q4BG,END,cases=0,errors=1,restored=1,ok=0\n");
        return 1;
    }
    initialize();
    uint32_t guards=guard_digest();
    /* Independent traversal for the oracle, outside all timed and setup rows. */
    for (int t=0; t<INPUTS; ++t)
        for (int r=0; r<ROWS; ++r)
            reference[t][r]=bits(scalar768(carrier.bytes+SKEW+r*ROW_BYTES,arena.jobs[t].x));
    unsigned total=0;
    for (unsigned id=0; id<sizeof arms-1; ++id) {
        char arm=arms[id];
        void (*work)(void)=arm=='s' ? scalar : arm=='r' ? row_major : whole;
        const uint32_t prep0=count();
        prepare();
        const uint32_t start=count();
        work();
        const uint32_t end=count();
        unsigned errors=0, guard=guard_digest()==guards;
        uint32_t h=2166136261u;
        for (int t=0; t<INPUTS; ++t) {
            for (int r=0; r<ROWS; ++r) {
                uint32_t u=bits(arena.jobs[t].q[r]);
                errors+=u!=reference[t][r];
                h=(h^u)*16777619u;
            }
        }
        total+=errors+!guard;
        ROW_LOG("Q4BG,CASE,id=%u,arm=%c,prep0=%"PRIu32",start=%"PRIu32",end=%"PRIu32
                ",setup=%"PRIu32",work=%"PRIu32",words=%u,errors=%u,guards=%u,digest=%08"PRIx32"\n",
                id,arm,prep0,start,end,start-prep0,end-start,ROWS*INPUTS,errors,guard,h);
    }
    ROW_LOG("Q4BG,END,cases=12,errors=%u,restored=1,ok=%u\n",total,!total);
    return total!=0;
}

int main(void)
{
#ifdef Q4BG_N64
    t64_crash_recovery_install();
    debug_init(DEBUG_FEATURE_LOG_EMU | DEBUG_FEATURE_LOG_USB);
    t64_status_init("tinybrain_q4_bands","q4band28");
    t64_status_data status={.phase="RUN",.prompts=INPUTS,.tokens=12};
    t64_status_update(&status);
    int error=execute(get_memory_size());
    status.phase=error ? "FAILED" : "DONE";
    status.reason=error ? "CHECK" : "BAND";
    status.token=12;
    status.verification=error ? NULL : "EXACT Q4";
    t64_status_update(&status);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
#else
    return execute(RAM);
#endif
}
