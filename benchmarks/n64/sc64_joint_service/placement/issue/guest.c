/* Standalone synthetic ROM PI issue and selection benchmark. */
#include "plan.h"
#include "work.h"
#include <libdragon.h>
#include "sdk/common/t64_status.h"
#include "sdk/crash_recovery.h"
#include "sdk/sc64aux.h"

#define REPORT debugf
#define READ_VI(i) (((volatile uint32_t *)0xa4400000u)[i])

static inline uint32_t count_read(void)
{
    uint32_t value;
    __asm__ volatile ("mfc0 %0,$9" : "=r"(value) :: "memory");
    return value;
}
#include "sdk/rsp_weight_format_bench/q8_pi_pipe_mode6.inc"

static inline void begin_pi(uint32_t dram, uint32_t cart, unsigned bytes)
{
    *PI_DRAM_ADDR = dram;
    *PI_CART_ADDR = cart;
    MEMORY_BARRIER();
    *PI_WR_LEN = bytes - 1;
    MEMORY_BARRIER();
}

static inline bool join_pi(uint32_t start)
{
    uint32_t raw = *PI_STATUS;
    while (raw & 3u) {
        if (count_read() - start >= TICKS_FROM_MS(250))
            break;
        raw = *PI_STATUS;
    }
    const bool ok = !(raw & 7u);
    *PI_STATUS = ok ? 2 : 3;
    MEMORY_BARRIER();
    return ok;
}

#define work_block alu_block
#include "window.h"

static uint8_t *arena;
static uint32_t arena_base;
static const char *const arms[] = {"alu", "direct", "table", "inline", "sync"};

static void report_case(unsigned id, plan p)
{
    REPORT("ISSUE,CASE,id=%u,pass=%u,shape=%u,arm=%s,cart0=0x%08x,cart1=0x%08x,"
           "dram=0x%08x,bytes0=%u,bytes1=%u,slot=%u,first=%u\n",
           id, p.pass, p.shape, arms[p.arm], (unsigned)p.cart0, (unsigned)p.cart1,
           (unsigned)p.dram, p.bytes0, p.bytes1, p.slot, p.first);
}

enum outcome { GOOD, BAD_RESULT, STOP };

static enum outcome run_case(unsigned id, plan p)
{
    pipe_profile profile = {0};
    sample samples[REPS];
    check total = {0};
    unsigned retained = 0;
    bool correct = true;
    volatile uint32_t *target = (volatile uint32_t *)(arena + (p.dram - arena_base));
    const bool irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    bool transport = pipe_profile_enter(&profile);
    while (transport && !total.before && !total.after && retained < REPS) {
        buffer(target, p, true);
        MEMORY_BARRIER();
        /* Prime the same line immediately before both single-LEN arms. */
        if (p.slot < SLOTS && load_slot(p.slot) != p.cart0) {
            transport = false;
            break;
        }
        const bool indexed = p.arm == TABLE;
        const uint32_t selector = indexed ? p.slot : p.cart0;
        sample s = run_window(indexed, selector, p.first, p.dram,
                              p.bytes0, p.cart1, p.bytes1);
        transport = s.ok;
        if (!transport) {
            profile_reset_pi();
            if (!profile_pi_idle()) {
                samples[retained++] = s;
                break;
            }
        }
        const check r = buffer(target, p, false);
        total.words += r.words;
        total.bad += r.bad;
        total.before += r.before;
        total.after += r.after;
        s.ok = transport && s.digest == DIGEST && !r.bad && !r.before && !r.after;
        correct &= s.ok;
        samples[retained++] = s;
    }
    const bool restored = pipe_profile_leave(&profile);
    if (!restored)
        pipe_profile_recover();
    if (!profile_pi_idle() || t64_pi_read() != profile_boot || profile_arming) {
        profile_reset_pi();
        pipe_profile_recover();
        if (!profile_pi_idle() || t64_pi_read() != profile_boot || profile_arming)
            for (;;) { }
    }
    set_PI_interrupt(irq);
    const bool clean = restored && (!profile_supported || (profile.fast_end >> 16) == 0x5b06);
    const bool ok = correct && clean && retained == REPS;

    report_case(id, p);
    for (unsigned rep = 0; rep < retained; ++rep) {
        const sample s = samples[rep];
        REPORT("ISSUE,TIME,id=%u,rep=%u,lo=%u,hi=%u,count=%u,digest=0x%08x,ok=%d\n",
               id, rep, (unsigned)s.lo, (unsigned)s.hi, (unsigned)(s.hi-s.lo),
               (unsigned)s.digest, s.ok);
    }
    REPORT("ISSUE,CHECK,id=%u,words=%u,bad=%u,before=%u,after=%u,ok=%d\n",
           id, total.words, total.bad, total.before, total.after, ok);
    REPORT("ISSUE,PROFILE,id=%u,boot=0x%08x,data=0x%08x,restored=0x%08x,"
           "fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,ok=%d\n",
           id, (unsigned)profile_boot, (unsigned)profile.data, (unsigned)profile.restored,
           (unsigned)profile.fast_on, (unsigned)profile.fast_end, (unsigned)profile.fast_off, clean);
    if (!transport || !clean || total.before || total.after)
        return STOP;
    return ok ? GOOD : BAD_RESULT;
}

static const char *setup(void)
{
    const uint32_t memory = get_memory_size();
    if (memory < 8u * 1024 * 1024)
        return "expansion_pak";
    const uint32_t control = READ_VI(0), origin = READ_VI(1), width = READ_VI(2);
    const uint32_t v_start = READ_VI(10), v_sync = READ_VI(6);
    REPORT("ISSUE,VI,control=0x%08x,origin=0x%08x,width=%u,v_start=0x%08x,v_sync=%u\n",
           (unsigned)control, (unsigned)origin, (unsigned)width, (unsigned)v_start, (unsigned)v_sync);
    if ((control & 3u) != 2 || width != 320 || !origin ||
        origin > DRAM0 - GUARD - 320u*512*4)
        return "display_bounds";
    arena = malloc_uncached_aligned(GUARD, ARENA_BYTES);
    if (!arena)
        return "allocation";
    arena_base = (uintptr_t)arena & 0x1fffffffu;
    if ((arena_base & (GUARD - 1)) || arena_base > DRAM0 - GUARD ||
        arena_base + ARENA_BYTES > memory - 0x40000)
        return "arena_bounds";
    init_lut();
    for (unsigned id = 0; id < CASES; ++id)
        if (!safe(make_plan(id)))
            return "geometry";
    return NULL;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("sc64_pi_issue", T64_BUILD_SHA);
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase = "PI issue"});
    REPORT("ISSUE,PLAN,passes=4,cases=60,reps=16,blocks=8,iterations=1024,bytes=27648,"
           "slots=288,valid=282,guard=2048\n");
    const char *reason = pipe_profile_init() ? setup() : "profile";
    unsigned cases = 0, skips = 0, errors = 0;
    if (reason) {
        REPORT("ISSUE,UNSUPPORTED,reason=%s\n", reason);
        ++errors;
    } else {
        for (unsigned id = 0; id < CASES; ++id) {
            const plan p = make_plan(id);
            if (!profile_supported && crosses(p.cart0, p.bytes0)) {
                report_case(id, p);
                REPORT("ISSUE,SKIP,id=%u,reason=boot_timing\n", id);
                ++skips;
                continue;
            }
            const enum outcome result = run_case(id, p);
            ++cases;
            errors += result != GOOD;
            if (result == STOP)
                break;
        }
    }
    t64_status_update(&(t64_status_data){.phase="Done", .verification=errors ? "FAIL" : "PASS"});
    REPORT("ISSUE,END,mode=%s,cases=%u,skips=%u,errors=%u\n",
           pipe_profile_mode(), cases, skips, errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
