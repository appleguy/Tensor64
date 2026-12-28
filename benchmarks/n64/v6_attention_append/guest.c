#include <libdragon.h>
#include "fixture.h"
#include "sdk/common/t64_status.h"
#include "sdk/crash_recovery.h"
#include "sdk/sc64aux.h"

typedef struct {
    uint32_t append_start, append_end, start, end, qk, soft, av;
    unsigned groups, kv_bad, out_bad;
} reading;

static inline uint32_t count(void)
{
    uint32_t stamp;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\n"
                      "nop\nnop\nnop\nnop\n.set pop" : "=r"(stamp) :: "memory");
    return stamp;
}

static __attribute__((noinline)) void diag(int live, char arm, reading *row)
{
    for (int kv = 0; kv < KV; ++kv) {
        const float *q = query+kv*GROUP*WIDTH;
        float *dst = result+kv*GROUP*WIDTH;
        const uint32_t a = count();
        if (arm == 'h')
            tb_v6_grouped_qk(q,arena.data.half[0][kv][0],live,CAP,scores);
        else if (arm == 'f')
            expanded_keys(q,kv,live,0);
        else
            expanded_keys(q,kv,live,1);
        const uint32_t b = count();
        tb_v6_grouped_softmax(scores,CAP,live);
        const uint32_t c = count();
        if (arm == 'h')
            tb_v6_grouped_av(arena.data.half[1][kv][0],live,CAP,dst,scores);
        else if (arm == 'f')
            expanded_values(dst,kv,live,0);
        else
            expanded_values(dst,kv,live,1);
        const uint32_t d = count();
        row->qk += b-a;
        row->soft += c-b;
        row->av += d-c;
    }
    row->groups = KV;
}

static __attribute__((noinline)) void calibrate(uint32_t *lo, uint32_t *hi)
{
    *lo = UINT32_MAX;
    *hi = 0;
    for (int i = 0; i < 64; ++i) {
        const uint32_t a = count();
        const uint32_t span = count()-a;
        if (span < *lo)
            *lo = span;
        if (span > *hi)
            *hi = span;
    }
}

static __attribute__((noinline)) reading measure(int live, char arm, bool stamped)
{
    reading row = {0};
    void (*const push)(int) = arm == 'h' ? append_h : append_f;
    void (*const read)(int) = arm == 'h' ? lean_h : arm == 'f' ? lean_f : lean_u;
    install_history(arm,live-1);
    // Reset previous fixture and oracle cache effects. The actual appended
    // row stays hot for the reader on both arms.
    data_cache_hit_writeback_invalidate(&arena,sizeof arena);
    input_row(live-1);

    row.append_start = count();
    push(live-1);
    row.append_end = count();
    if (stamped) {
        row.start = count();
        diag(live,arm,&row);
        row.end = count();
    } else {
        row.start = count();
        read(live);
        row.end = count();
    }
    row.kv_bad = check_kv(arm,live);
    row.out_bad = check_result();
    return row;
}

static void emit_time(int live, const char *mode, unsigned rep, char arm, const reading *r)
{
    debugf("V6KA,TIME,live=%d,mode=%s,rep=%u,arm=%c,append_start=%u,append_end=%u,start=%u,end=%u,append=%u,wall=%u,qk=%u,soft=%u,av=%u,groups=%u,kv_bad=%u,out_bad=%u\n",
           live,mode,rep,arm,(unsigned)r->append_start,(unsigned)r->append_end,
           (unsigned)r->start,(unsigned)r->end,(unsigned)(r->append_end-r->append_start),
           (unsigned)(r->end-r->start),(unsigned)r->qk,(unsigned)r->soft,(unsigned)r->av,
           r->groups,r->kv_bad,r->out_bad);
}

static const char *const modes[] = {"main","unroll","diag"};
static const char *const arms[] = {"hffhfhhf","huuh","hfu"};

static unsigned run_live(int live, unsigned *cases)
{
    reading samples[3][8];
    uint32_t pre_min, pre_max, post_min, post_max;
    const unsigned groups = live == 64 || live == 65 || live == 128 ? 3 : 2;
    unsigned errors = 0;
    make_oracle(live);
    calibrate(&pre_min,&pre_max);
    for (unsigned group = 0; group < groups; ++group)
        for (unsigned rep = 0; arms[group][rep]; ++rep) {
            reading *row = &samples[group][rep];
            *row = measure(live,arms[group][rep],group == 2);
            errors += (row->kv_bad|row->out_bad) != 0;
            ++*cases;
        }
    calibrate(&post_min,&post_max);
    debugf("V6KA,CAL,live=%d,pre_min=%u,pre_max=%u,post_min=%u,post_max=%u\n",
           live,(unsigned)pre_min,(unsigned)pre_max,(unsigned)post_min,(unsigned)post_max);
    for (unsigned group = 0; group < groups; ++group)
        for (unsigned rep = 0; arms[group][rep]; ++rep)
            emit_time(live,modes[group],rep,arms[group][rep],&samples[group][rep]);
    return errors;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_attention_append","v6ka28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 KV append"});
    debugf("V6KA,BOOT,build=v6ka28,schema=1,ctx=128,heads=12,kv=4,dim=64,count_hz=46875000,cases=117\n");
    debugf("V6KA,PLAN,lives=4/8/16/32/64/65/96/127/128,main=hffhfhhf,unroll=huuh,diag=64/65/128\n");
    unsigned cases = 0, errors = 0;
    set_query();
    for (unsigned i = 0; i < sizeof live_cases/sizeof *live_cases; ++i)
        errors += run_live(live_cases[i],&cases);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6KA,END,cases=%u,errors=%u\n",cases,errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
