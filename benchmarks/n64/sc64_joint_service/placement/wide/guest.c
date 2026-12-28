/* Synthetic wide scanout: a fixed source ID visits every PI destination and
 * each observed screen origin. No FAT, SD, RSP or controller activity. */
#include "wide.h"
#include <libdragon.h>
#include "sdk/common/t64_status.h"
#include "sdk/crash_recovery.h"
#include "sdk/sc64aux.h"
#define REPORT debugf
#define READ_VI(i) (((volatile uint32_t *)0xa4400000u)[i])
static inline uint32_t count_read(void)
{
    uint32_t v;
    __asm__ volatile ("mfc0 %0,$9" : "=r"(v) :: "memory");
    return v;
}
static inline uint32_t current_line(void) { return READ_VI(4) & 1023; }
#include "sdk/rsp_weight_format_bench/q8_pi_pipe_mode6.inc"
#include "train.h"
#include "display.h"

typedef struct {
    uint32_t control, origin, width, v_sync, v_start, x_scale, y_scale;
    uint32_t pre_lo, pre_line, pre_hi, post_lo, post_line, post_hi;
    uint32_t origin_end, v_start_end;
} view;

static bool align_phase(view *v)
{
    const uint32_t since = count_read();
    while (current_line() == TARGET_LINE)
        if (count_read() - since > TICKS_FROM_MS(100))
            return false;
    do {
        v->pre_lo = count_read();
        v->pre_line = current_line();
        v->pre_hi = count_read();
        if (v->pre_hi - since > TICKS_FROM_MS(100))
            return false;
    } while (v->pre_line != TARGET_LINE);
    return true;
}

static void report(unsigned pass, const view *v, const pipe_profile *profile,
                   const result *r, unsigned bytes, bool clean, bool ok)
{
    REPORT("WIDE,VI,case=w%u,control=0x%08lx,origin=0x%08lx,width=%u,v_sync=%u,"
           "v_start=0x%08lx,x_scale=0x%08lx,y_scale=0x%08lx,target=%u\n",
           pass, (unsigned long)v->control, (unsigned long)v->origin, (unsigned)v->width,
           (unsigned)v->v_sync, (unsigned long)v->v_start, (unsigned long)v->x_scale,
           (unsigned long)v->y_scale, TARGET_LINE);
    REPORT("WIDE,TIME,case=w%u,pre_lo=%lu,pre_line=%u,pre_hi=%lu,post_lo=%lu,post_line=%u,"
           "post_hi=%lu,origin_end=0x%08lx,v_start_end=0x%08lx\n",
           pass, (unsigned long)v->pre_lo, (unsigned)v->pre_line, (unsigned long)v->pre_hi,
           (unsigned long)v->post_lo, (unsigned)v->post_line, (unsigned long)v->post_hi,
           (unsigned long)v->origin_end, (unsigned long)v->v_start_end);
    for (unsigned i=0; i<completed; ++i) {
        const pi_stamp *s = stamps+i;
        REPORT("WIDE,PI,case=w%u,id=%u,launch_lo=%lu,len_lo=%lu,launch_hi=%lu,"
               "poll_lo=%lu,status=0x%08lx,busy_lo=%lu,idle_hi=%lu,final=0x%08lx,"
               "join_hi=%lu,vi=%u,vi_hi=%lu\n",
               pass, i, (unsigned long)s->launch_lo, (unsigned long)s->len_lo,
               (unsigned long)s->launch_hi, (unsigned long)s->poll_lo, (unsigned long)s->status,
               (unsigned long)s->busy_lo, (unsigned long)s->idle_hi, (unsigned long)s->final,
               (unsigned long)s->join_hi, (unsigned)s->vi, (unsigned long)s->vi_hi);
    }
    REPORT("WIDE,CHECK,case=w%u,pi_bytes=%u,pi_bad=%u,pi_guard=%u,frame_bad=%u,frame_guard=%u,ok=%d\n",
           pass, completed*bytes, r->pi_bad,r->pi_guard,r->frame_bad,r->frame_guard,ok);
    REPORT("WIDE,PROFILE,pass=%u,boot=0x%08lx,data=0x%08lx,restored=0x%08lx,"
           "fast_on=0x%08lx,fast_end=0x%08lx,fast_off=0x%08lx,ok=%d\n",
           pass, (unsigned long)profile_boot, (unsigned long)profile->data,
           (unsigned long)profile->restored, (unsigned long)profile->fast_on,
           (unsigned long)profile->fast_end, (unsigned long)profile->fast_off, clean);
}

static void screen_cache(bool publish)
{
    const unsigned first = B + SCREEN + PAD - (A - PAD), last = SCREEN + 2*PAD;
    if (publish) {
        data_cache_hit_writeback_invalidate(at(A-PAD),first);
        data_cache_hit_writeback_invalidate(at(C-PAD),last);
    } else {
        data_cache_hit_invalidate(at(A-PAD),first);
        data_cache_hit_invalidate(at(C-PAD),last);
    }
}

static bool run_arm(unsigned pass)
{
    const plan p = build_plan(pass);
    const uint32_t origin = frames[p.frame];
    REPORT("WIDE,ARM,case=w%u,pass=%u,frame=%u,rot=%u,chunk=%u,fragments=%u,"
           "per_page=%u,stride=%u,cart=0x10080000\n",pass,pass,p.frame,p.rotation,
           p.bytes,p.count,p.per_page,p.stride);
    completed = 0;
    result r = {0};
    windows_check(&p,true,&r);
    for (unsigned i=0; i<4; ++i)
        data_cache_hit_writeback_invalidate(at(windows[i]-PAD),REGION+2*PAD);
    if (!switch_to(origin)) {
        REPORT("WIDE,UNSUPPORTED,reason=frame_switch\n");
        return false;
    }
    view v = {0};
    v.control = READ_VI(0);
    v.origin = READ_VI(1);
    v.width = READ_VI(2);
    v.v_sync = READ_VI(6);
    v.v_start = READ_VI(10);
    v.x_scale = READ_VI(12);
    v.y_scale = READ_VI(13);
    pipe_profile profile = {0};
    const uint32_t timeout = TICKS_FROM_MS(250);
    const bool pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    bool armed = pipe_profile_enter(&profile);
    bool ok = armed && align_phase(&v) && pi_train(p.count,p.bytes,timeout);
    v.post_lo = count_read();
    v.post_line = current_line();
    v.post_hi = count_read();
    v.origin_end = READ_VI(1);
    v.v_start_end = READ_VI(10);
    bool restored = pipe_profile_leave(&profile);
    if (!restored)
        pipe_profile_recover();
    if (t64_pi_read() != profile_boot)
        wide_recover();
    set_PI_interrupt(pi_irq);
    const bool clean = armed && restored && (profile.fast_end >> 16) == 0x5b06;

    for (unsigned i=0; i<4; ++i)
        data_cache_hit_invalidate(at(windows[i]-PAD),REGION+2*PAD);
    windows_check(&p,false,&r);
    screen_cache(false);
    frames_check(false,&r);
    ok = ok && clean && completed == p.count && passed(&r) && mode_ok(origin,true) &&
         v.origin == origin && v.origin_end == origin && v.v_start == v.v_start_end;
    report(pass,&v,&profile,&r,p.bytes,clean,ok);
    return ok;
}

static const char *setup(void)
{
    if (!profile_supported) return "image_c";
    if (!stock) return "missing_vi_handler";
    const unsigned memory_size = get_memory_size();
    if (memory_size < 8*1024*1024) return "expansion_pak";
    const uint32_t low = READ_VI(1);
    if (!mode_ok(low,false)) return "startup_mode";
    void *allocation = malloc_uncached_aligned(PAD,ALLOCATION);
    if (!allocation) return "allocation";
    base = (uintptr_t)allocation & 0x1fffffffu;
    if (!fits(base,memory_size,low)) return "arena_bounds";
    arena = CachedAddr(allocation);
    hud = (const uint16_t *)(uintptr_t)(0x80000000u | low);
    data_cache_hit_invalidate((void *)hud,320*128*2);
    result r = {0};
    frames_check(true,&r);
    screen_cache(true);
    frames_check(false,&r);
    if (!passed(&r)) return "pixels";
    scan.saved = low;
    t64_crash_recovery_set_pre_crash_hook(wide_recover);
    sc64aux_set_reboot_hook(wide_recover);
    return NULL;
}

int main(void)
{
    t64_crash_recovery_install();
    capturing = true;
    t64_status_init("sc64_pi_wide", T64_BUILD_SHA);
    capturing = false;
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Wide PI"});
    unsigned cases = 0, errors = 0;
    bool ready = pipe_profile_init();
    REPORT("WIDE,PLAN,cases=72,frames=3,rotations=4,page=131072,pages=16,window=458752,guard=2048,target=194\n");
    const char *reason = ready ? setup() : "profile";
    if (reason) {
        REPORT("WIDE,UNSUPPORTED,reason=%s\n",reason);
        ++errors;
    } else {
        for (unsigned i=0; i<CASES; ++i) {
            if (!run_arm(i)) {
                ++errors;
                break;
            }
            ++cases;
        }
    }
    if (!restore_status())
        ++errors;
    if (!scan.saved || mode_ok(scan.saved,false))
        t64_status_update(&(t64_status_data){.phase="Done", .verification=errors?"FAIL":"PASS"});
    REPORT("WIDE,END,cases=%u,errors=%u\n",cases,errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
