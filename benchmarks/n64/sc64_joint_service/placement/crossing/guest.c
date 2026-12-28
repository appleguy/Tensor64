/* Standalone ROM-to-RDRAM PI seam probe. */
#include "plan.h"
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
#include "measure.h"

static volatile uint32_t *target;
static const char *const arms[] = {"plain", "cross", "split"};

static void report_case(unsigned id, plan p)
{
    REPORT("CROSS,CASE,id=%u,pass=%u,shape=%u,arm=%s,cart=0x%08x,dram=0x%08x,"
           "bytes=%u,left=%u,seam=0x%08x,fragments=%u\n",
           id, p.pass, p.shape, arms[p.arm], (unsigned)p.cart, DRAM, p.bytes,
           p.left, (unsigned)p.seam, p.fragments);
}

static void report_pi(unsigned id, unsigned part, fragment f, stamp s)
{
    REPORT("CROSS,PI,id=%u,part=%u,cart=0x%08x,dram=0x%08x,bytes=%u,"
           "launch_lo=%u,len_lo=%u,launch_hi=%u,poll_lo=%u,status=0x%08x,"
           "seen_busy=%u,first_busy_lo=%u,last_busy_lo=%u,status_hi=%u,"
           "final=0x%08x,idle=%u,join_hi=%u\n", id, part, (unsigned)f.cart,
           (unsigned)f.dram, f.bytes, (unsigned)s.launch_lo, (unsigned)s.len_lo,
           (unsigned)s.launch_hi, (unsigned)s.poll_lo, (unsigned)s.status,
           (unsigned)s.seen_busy, (unsigned)s.first_busy_lo, (unsigned)s.last_busy_lo,
           (unsigned)s.status_hi, (unsigned)s.final, (unsigned)s.idle, (unsigned)s.join_hi);
}

enum outcome { GOOD, BAD_BYTES, STOP };

static enum outcome run_case(unsigned id, plan p)
{
    pipe_profile profile = {0};
    stamp stamps[2];
    const fragment parts[2] = {
        make_fragment(p, 0), p.fragments == 2 ? make_fragment(p, 1) : (fragment){0},
    };
    buffer(target, p, true);
    MEMORY_BARRIER();

    const bool irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    bool transport = pipe_profile_enter(&profile);
    unsigned issued = 0;
    while (transport && issued < p.fragments) {
        transport = measure(parts[issued], &stamps[issued], TICKS_FROM_MS(250));
        ++issued;
    }
    if (!profile_pi_idle())
        profile_reset_pi();
    const bool restored = pipe_profile_leave(&profile);
    if (!restored)
        pipe_profile_recover();

    /* Never use cart logging if a broken PI cannot return to boot timing. */
    if (!profile_pi_idle() || t64_pi_read() != profile_boot || profile_arming) {
        profile_reset_pi();
        pipe_profile_recover();
        if (!profile_pi_idle() || t64_pi_read() != profile_boot || profile_arming)
            for (;;) { }
    }
    set_PI_interrupt(irq);

    const bool clean = restored && (!profile_supported || (profile.fast_end >> 16) == 0x5b06);
    const check r = buffer(target, p, false);
    const bool ok = transport && clean && !r.bad && !r.before && !r.after;
    report_case(id, p);
    for (unsigned i = 0; i < issued; ++i)
        report_pi(id, i, parts[i], stamps[i]);
    REPORT("CROSS,CHECK,id=%u,words=%u,bad=%u,before=%u,after=%u,ok=%d\n",
           id, p.bytes / 4, r.bad, r.before, r.after, ok);
    REPORT("CROSS,PROFILE,id=%u,boot=0x%08x,data=0x%08x,restored=0x%08x,"
           "fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,ok=%d\n",
           id, (unsigned)profile_boot, (unsigned)profile.data, (unsigned)profile.restored,
           (unsigned)profile.fast_on, (unsigned)profile.fast_end, (unsigned)profile.fast_off, clean);
    if (!transport || !clean || r.before || r.after)
        return STOP;
    return ok ? GOOD : BAD_BYTES;
}

static const char *setup(void)
{
    const uint32_t memory = get_memory_size();
    if (memory < 8u * 1024 * 1024)
        return "expansion_pak";
    const uint32_t control = READ_VI(0), origin = READ_VI(1), width = READ_VI(2);
    const uint32_t v_start = READ_VI(10), v_sync = READ_VI(6);
    REPORT("CROSS,VI,control=0x%08x,origin=0x%08x,width=%u,v_start=0x%08x,v_sync=%u\n",
           (unsigned)control, (unsigned)origin, (unsigned)width,
           (unsigned)v_start, (unsigned)v_sync);
    /* Standard status HUD uses a single 320x128x16bpp framebuffer. Bound it
       conservatively by a full 320x512x32bpp allocation below the target. */
    if ((control & 3u) != 2 || width != 320 || !origin ||
        origin > DRAM - GUARD - 320u*512*4)
        return "display_bounds";
    uint8_t *arena = malloc_uncached_aligned(GUARD, ARENA_BYTES);
    if (!arena)
        return "allocation";
    const uint32_t base = (uintptr_t)arena & 0x1fffffffu;
    if ((base & (GUARD - 1)) || base > DRAM - GUARD ||
        base + ARENA_BYTES > memory - 0x40000)
        return "arena_bounds";
    target = (volatile uint32_t *)(arena + (DRAM - base));
    for (unsigned id = 0; id < CASES; ++id)
        if (!safe(make_plan(id)))
            return "geometry";
    return NULL;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("sc64_pi_crossing", T64_BUILD_SHA);
    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase = "PI crossing"});
    REPORT("CROSS,PLAN,passes=4,geometries=9,cases=108,dram=0x00600000,guard=2048,page=131072\n");
    const char *reason = pipe_profile_init() ? setup() : "profile";
    unsigned cases = 0, skips = 0, errors = 0;
    if (reason) {
        REPORT("CROSS,UNSUPPORTED,reason=%s\n", reason);
        ++errors;
    } else {
        for (unsigned id = 0; id < CASES; ++id) {
            const plan p = make_plan(id);
            if (!profile_supported && p.arm == CROSS) {
                report_case(id, p);
                REPORT("CROSS,SKIP,id=%u,reason=boot_timing\n", id);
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
    REPORT("CROSS,END,mode=%s,cases=%u,skips=%u,errors=%u\n",
           pipe_profile_mode(), cases, skips, errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
