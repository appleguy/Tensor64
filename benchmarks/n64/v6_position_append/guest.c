#include <libdragon.h>
#include "fixture.h"
#include "sdk/common/t64_status.h"
#include "sdk/crash_recovery.h"
#include "sdk/sc64aux.h"

typedef struct { uint32_t start, phase, end; } stamps;

static inline uint32_t count(void)
{
    uint32_t stamp;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\n"
                      "nop\nnop\nnop\nnop\n.set pop" : "=r"(stamp) :: "memory");
    return stamp;
}

static void evict(void *p, size_t size) { data_cache_hit_writeback_invalidate(p, size); }

static __attribute__((noinline)) stamps measure(int layer, int pos, bool query, bool build,
                                                 append_fn push)
{
    const uint32_t start = count();
    if (build)
        build_phase(pos);
    const uint32_t phase = count();
    transform(layer, pos, query, push);
    const uint32_t end = count();
    return (stamps){start, phase, end};
}

static unsigned run_case(unsigned id, int pos, int lastq, char arm)
{
    const bool fp32 = arm == 's' || arm == 'f';
    const append_fn push = select_append(arm);
    stamps series[LAYERS];
    prepare(pos, fp32);
    for (int l = 0; l < LAYERS; ++l)
        touch_rows(l, pos, fp32, evict);
    evict(phase_cos, sizeof phase_cos);
    evict(phase_sin, sizeof phase_sin);
    evict(frequency, sizeof frequency);
    for (int l = 0; l < LAYERS; ++l) {
        prepare_input(l, pos);
        series[l] = measure(l, pos, has_query(l, lastq), l == 0 || arm == 'r', push);
    }
    const checks c = verify(pos, fp32, lastq);
    for (int l = 0; l < LAYERS; ++l)
        debugf("V6PA,TIME,id=%u,layer=%d,q=%u,build=%u,start=%u,phase=%u,end=%u\n",
               id, l, (unsigned)has_query(l, lastq), (unsigned)(l == 0 || arm == 'r'),
               (unsigned)series[l].start, (unsigned)series[l].phase, (unsigned)series[l].end);
    debugf("V6PA,CHECK,id=%u,pos=%d,lastq=%d,arm=%c,q_bad=%u,kv_bad=%u,guard_bad=%u,phase_bad=%u,ok=%u\n",
           id, pos, lastq, arm, c.q, c.kv, c.guard, c.phase, (unsigned)ok(c));
    return !ok(c);
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("v6_position_append", "v6pa28");
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="V6 position append"});
    debugf("V6PA,BOOT,build=v6pa28,schema=1,ctx=128,heads=12,kv=4,dim=64,count_hz=46875000,cases=80\n");
    debugf("V6PA,PLAN,pos=0/31/63/64/127,lastq=1/0,arms=rhfssfhr,layers=12\n");
    unsigned id = 0, errors = 0;
    init_frequency();
    for (unsigned i = 0; i < sizeof positions / sizeof *positions; ++i)
        for (int q = 1; q >= 0; --q)
            for (unsigned a = 0; arms[a]; ++a)
                errors += run_case(id++, positions[i], q, arms[a]);
    t64_status_update(&(t64_status_data){.phase="Done",.verification=errors ? "FAIL" : "PASS"});
    debugf("V6PA,END,cases=%u,errors=%u\n", id, errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
