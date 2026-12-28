/* Independent PI location probe, no SD mount, descriptor ring or recorder. */
#include "placement.h"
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
#include "issue.h"

static uint32_t destination, *target;
typedef struct {
    uint32_t control, origin, width, v_sync, v_start, x_scale, y_scale, line;
    uint32_t pre_lo, pre_line, pre_hi, post_lo, post_line, post_hi;
    uint32_t origin_end, v_start_end;
} view;

static bool read_view(view *v, char phase)
{
    v->control = READ_VI(0);
    v->origin = READ_VI(1);
    v->width = READ_VI(2);
    v->v_sync = READ_VI(6);
    v->v_start = READ_VI(10);
    v->x_scale = READ_VI(12);
    v->y_scale = READ_VI(13);
    v->line = phase_line(phase, v->v_start, v->v_sync);
    const unsigned rows2 = (v->v_start & 1023) - ((v->v_start >> 16) & 1023);
    return v->line && (v->control & 0x43) == 2 && v->width == 320 &&
           (v->y_scale & 0xfff) == 1024 && rows2 == 256 && v->origin &&
           v->origin < destination - PAD && v->origin + v->width * rows2 <= destination - PAD;
}

/* One phase boundary per train. Never pad, pause or realign individual DMAs. */
static bool align_phase(view *v)
{
    const uint32_t since = count_read();
    while (current_line() == v->line)
        if (count_read() - since > TICKS_FROM_MS(100))
            return false;
    do {
        v->pre_lo = count_read();
        v->pre_line = current_line();
        v->pre_hi = count_read();
        if (v->pre_hi - since > TICKS_FROM_MS(100))
            return false;
    } while (v->pre_line != v->line);
    return true;
}

static void output(const arm *a, unsigned pass, const view *v, const pipe_profile *p,
                   unsigned bad, unsigned guard, bool clean, bool ok)
{
    const char *name = a->name;
    REPORT("PLACE,VI,case=%s,control=0x%08lx,origin=0x%08lx,width=%u,v_sync=%u,v_start=0x%08lx,"
           "x_scale=0x%08lx,y_scale=0x%08lx,target=%u\n",
           name, (unsigned long)v->control, (unsigned long)v->origin, (unsigned)v->width,
           (unsigned)v->v_sync, (unsigned long)v->v_start, (unsigned long)v->x_scale,
           (unsigned long)v->y_scale, (unsigned)v->line);
    REPORT("PLACE,TIME,case=%s,pre_lo=%lu,pre_line=%u,pre_hi=%lu,post_lo=%lu,post_line=%u,"
           "post_hi=%lu,origin_end=0x%08lx,v_start_end=0x%08lx\n",
           name, (unsigned long)v->pre_lo, (unsigned)v->pre_line, (unsigned long)v->pre_hi,
           (unsigned long)v->post_lo, (unsigned)v->post_line, (unsigned long)v->post_hi,
           (unsigned long)v->origin_end, (unsigned long)v->v_start_end);
    for (unsigned i = 0; i < completed; ++i) {
        const pi_stamp *s = stamps + i;
        REPORT("PLACE,PI,case=%s,id=%u,launch_lo=%lu,len_lo=%lu,launch_hi=%lu,"
               "poll_lo=%lu,status=0x%08lx,busy_lo=%lu,idle_hi=%lu,final=0x%08lx,"
               "join_hi=%lu,vi=%u,vi_hi=%lu\n",
               name, i, (unsigned long)s->launch_lo, (unsigned long)s->len_lo,
               (unsigned long)s->launch_hi, (unsigned long)s->poll_lo, (unsigned long)s->status,
               (unsigned long)s->busy_lo, (unsigned long)s->idle_hi, (unsigned long)s->final,
               (unsigned long)s->join_hi, (unsigned)s->vi, (unsigned long)s->vi_hi);
    }
    REPORT("PLACE,CHECK,case=%s,pi_bytes=%u,pi_bad=%u,pi_guard=%u,ok=%d\n",
           name, completed * a->chunk, bad, guard, ok);
    REPORT("PLACE,PROFILE,pass=%u,boot=0x%08lx,data=0x%08lx,restored=0x%08lx,"
           "fast_on=0x%08lx,fast_end=0x%08lx,fast_off=0x%08lx,ok=%d\n",
           pass, (unsigned long)profile_boot, (unsigned long)p->data, (unsigned long)p->restored,
           (unsigned long)p->fast_on, (unsigned long)p->fast_end, (unsigned long)p->fast_off, clean);
}

static bool run_arm(unsigned pass)
{
    const arm *a = arms + pass;
    REPORT("PLACE,ARM,case=%s,pass=%u,phase=%c,mask=0x%08lx,chunk=%u,fragments=%u,"
           "cart=0x10080000,dram=0x%08lx\n", a->name, pass, a->phase, (unsigned long)a->mask,
           a->chunk, PI_SIZE/a->chunk, (unsigned long)destination);
    completed = 0;
    poison(target, a->mask);
    data_cache_hit_writeback_invalidate(target - PAD/4, PI_SIZE + 2*PAD);

    view v = {0};
    pipe_profile profile = {0};
    bool pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    bool armed = pipe_profile_enter(&profile);
    bool ok = armed && read_view(&v, a->phase) && align_phase(&v) &&
              pi_train(destination, a->chunk, a->mask);
    v.post_lo = count_read();
    v.post_line = current_line();
    v.post_hi = count_read();
    v.origin_end = READ_VI(1);
    v.v_start_end = READ_VI(10);
    bool restored = pipe_profile_leave(&profile);
    if (!restored)
        pipe_profile_recover();
    while (t64_pi_read() != profile_boot)
        pipe_profile_recover();
    set_PI_interrupt(pi_irq);

    bool clean = armed && restored && (profile.fast_end >> 16) == 0x5b06;
    unsigned bad = 0, guard = 0;
    data_cache_hit_invalidate(target - PAD/4, PI_SIZE + 2*PAD);
    check(target, a->mask, &bad, &guard);
    ok = ok && clean && !bad && !guard && completed * a->chunk == PI_SIZE &&
         v.origin == v.origin_end && v.v_start == v.v_start_end;
    output(a, pass, &v, &profile, bad, guard, clean, ok);
    return ok;
}

static const char *setup(void)
{
    if (!profile_supported)
        return "image_c";
    if (get_memory_size() < 8*1024*1024)
        return "expansion_pak";
    void *arena = malloc_uncached_aligned(PAD, PI_SIZE + 2*PAD + EXTRA);
    if (!arena)
        return "allocation";
    const uint32_t base = (uintptr_t)arena & 0x1fffffffu;
    destination = choose_base(base);
    if ((destination & (PAD-1)) || destination < base + PAD ||
        destination > base + PAD + EXTRA || destination + PI_SIZE + PAD > get_memory_size())
        return "arena_bounds";
    target = (uint32_t *)((uint8_t *)CachedAddr(arena) + (destination - base));
    return NULL;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("sc64_pi_placement", T64_BUILD_SHA);
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase = "PI placement"});
    unsigned cases = 0, errors = 0;
    bool ready = pipe_profile_init();
    REPORT("PLACE,PLAN,cases=16,pi_bytes=4194304,swap=0x00200000,guard=2048\n");
    const char *reason = ready ? setup() : "profile";
    if (reason) {
        REPORT("PLACE,UNSUPPORTED,reason=%s\n", reason);
        ++errors;
    } else {
        for (unsigned i = 0; i < CASES; ++i) {
            if (!run_arm(i)) {
                ++errors;
                break;
            }
            ++cases;
        }
    }
    t64_status_update(&(t64_status_data){.phase="Done", .verification=errors?"FAIL":"PASS"});
    REPORT("PLACE,END,cases=%u,errors=%u\n", cases, errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
