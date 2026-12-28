#include <libdragon.h>
#include "fixture.h"
#include "sdk/common/t64_status.h"
#include "sdk/crash_recovery.h"
#include "sdk/sc64aux.h"

DEFINE_RSP_UCODE(rsp_sol5_submit);
static uint32_t overlay;

typedef struct {
    uint32_t start, setup, submit, flush, cpu_lo, cpu_hi, join_lo, join_hi, unpack, scale, end;
} stamps;

static inline uint32_t count_read(void)
{
    uint32_t v;
    __asm__ volatile("mfc0 %0,$9" : "=r"(v) :: "memory");
    return v;
}

static bool expired(uint32_t since)
{
    return count_read() - since >= TICKS_FROM_MS(4000);
}

static bool drain(uint32_t since)
{
    const unsigned busy = SP_STATUS_DMA_FULL | SP_STATUS_DMA_BUSY;
    while ((*SP_STATUS & (SP_STATUS_HALTED | busy)) != SP_STATUS_HALTED)
        if (expired(since))
            return false;
    return true;
}

static unsigned phys(const void *p) { return PhysicalAddr(p) & 0xffffffu; }

static NOINLINE bool run(plan p, stamps *s)
{
    s->start = count_read();
    data_cache_hit_writeback_invalidate(&output, sizeof(output));
    data_cache_hit_writeback(weights.act, sizeof(weights.act));
    data_cache_hit_writeback(weights.sums, sizeof(weights.sums));
    s->setup = count_read();
    rspq_write(overlay, 1, phys(weights.codes), phys(weights.act), phys(output.raw),
               p.rows, phys(weights.scales), phys(weights.sums), GROUPS, 0);
    s->submit = count_read();
    const rspq_syncpoint_t fence = rspq_syncpoint_new();
    rspq_flush();
    s->flush = count_read();

    if (p.overlap) {
        s->cpu_lo = count_read();
        attention(p.live);
        s->cpu_hi = count_read();
    }
    s->join_lo = count_read();
    while (!rspq_syncpoint_check(fence))
        if (expired(s->flush))
            return false;
    s->join_hi = count_read();
    if (!p.overlap) {
        s->cpu_lo = count_read();
        attention(p.live);
        s->cpu_hi = count_read();
    }

    data_cache_hit_invalidate(output.raw, p.rows * 4);
    unpack_dots(output.raw, p.rows, cpu.dots);
    s->unpack = count_read();
    scale_output(p.rows);
    s->scale = count_read();
    const bool ok = drain(s->flush);
    s->end = count_read();
    return ok;
}

static bool run_case(unsigned id, plan p)
{
    debugf("SUBMIT,CASE,id=%u,rows=%u,live=%u,arm=%s\n", id, p.rows, p.live,
           p.overlap ? "overlap" : "serial");
    check total = {0};
    unsigned done = 0;
    for (; done < REPS; ++done) {
        stamps s;
        prepare_outputs();
        if (!run(p, &s)) {
            *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;
            MEMORY_BARRIER();
            break;
        }
        const check r = verify_outputs(p, UncachedAddr(&output));
        total.dot_bad += r.dot_bad;
        total.scale_bad += r.scale_bad;
        total.score_bad += r.score_bad;
        total.guards += r.guards;
        debugf("SUBMIT,TIME,id=%u,rep=%u,start=%u,setup=%u,submit=%u,flush=%u,"
               "cpu_lo=%u,cpu_hi=%u,join_lo=%u,join_hi=%u,unpack=%u,scale=%u,end=%u\n",
               id, done, (unsigned)s.start, (unsigned)s.setup, (unsigned)s.submit,
               (unsigned)s.flush, (unsigned)s.cpu_lo, (unsigned)s.cpu_hi,
               (unsigned)s.join_lo, (unsigned)s.join_hi, (unsigned)s.unpack,
               (unsigned)s.scale, (unsigned)s.end);
        if (total.guards) {
            ++done;
            break;
        }
    }
    const bool ok = done == REPS &&
                    !(total.dot_bad || total.scale_bad || total.score_bad || total.guards);
    debugf("SUBMIT,CHECK,id=%u,dots=%u,scores=%u,dot_bad=%u,scale_bad=%u,score_bad=%u,guards=%u,ok=%d\n",
           id, done*p.rows, done*p.live, total.dot_bad, total.scale_bad, total.score_bad,
           total.guards, ok);
    return ok;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("sol5_submit_v1", T64_BUILD_SHA);
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase = "SOL5 submit"});
    rspq_init();
    overlay = rspq_overlay_register(&rsp_sol5_submit);
    debugf("SUBMIT,BOOT,build=sol5sub27,memory=%u,overlay=0x%08x\n",
           (unsigned)get_memory_size(), (unsigned)overlay);
    debugf("SUBMIT,PLAN,cases=16,reps=8,cols=512,channels=64,ctx=128\n");
    unsigned cases = 0, errors = 0;
    for (unsigned id = 0; id < CASES; ++id) {
        const plan p = make_plan(id);
        if (id == 0 || id == 8) {
            prepare_inputs(p.rows);
            data_cache_hit_writeback(&weights, sizeof(weights));
        }
        if (!run_case(id, p)) {
            ++errors;
            break;
        }
        ++cases;
    }
    t64_status_update(&(t64_status_data){.phase="Done", .verification=errors ? "FAIL" : "PASS"});
    debugf("SUBMIT,END,cases=%u,errors=%u\n", cases, errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
