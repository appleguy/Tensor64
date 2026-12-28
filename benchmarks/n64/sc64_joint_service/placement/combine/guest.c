/* Independent synthetic combine and PI timing. No model or SD dependencies. */
#include "fixture.h"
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
#include "display.h"
#include "measure.h"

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

#define U(x) ((unsigned)(x))
static void report(unsigned i, const view *v, const pipe_profile *p, const stamp *s,
                   const result *r, unsigned bytes, bool clean, bool ok)
{
    debugf("COMB,VI,case=c%u,control=0x%08x,origin=0x%08x,width=%u,v_sync=%u,"
           "v_start=0x%08x,x_scale=0x%08x,y_scale=0x%08x,target=%u\n",
           i,U(v->control),U(v->origin),U(v->width),U(v->v_sync),
           U(v->v_start),U(v->x_scale),U(v->y_scale),TARGET_LINE);
    debugf("COMB,TIME,case=c%u,pre_lo=%u,pre_line=%u,pre_hi=%u,post_lo=%u,"
           "post_line=%u,post_hi=%u,origin_end=0x%08x,v_start_end=0x%08x\n",
           i,U(v->pre_lo),U(v->pre_line),U(v->pre_hi),U(v->post_lo),U(v->post_line),
           U(v->post_hi),U(v->origin_end),U(v->v_start_end));
    debugf("COMB,SPAN,case=c%u,start=%u,combine_lo=%u,combine_hi=%u,end=%u\n",
           i,U(s->start),U(s->combine_lo),U(s->combine_hi),U(s->end));
    debugf("COMB,PI,case=c%u,launch_lo=%u,len_lo=%u,launch_hi=%u,poll_lo=%u,"
           "status=0x%08x,busy_lo=%u,idle_hi=%u,final=0x%08x,join_hi=%u\n",
           i,U(s->launch_lo),U(s->len_lo),U(s->launch_hi),U(s->poll_lo),U(s->status),
           U(s->busy_lo),U(s->idle_hi),U(s->final),U(s->join_hi));
    debugf("COMB,CHECK,case=c%u,pi_bytes=%u,pi_bad=%u,pi_guard=%u,row_bad=%u,row_guard=%u,"
           "output_bad=%u,frame_bad=%u,frame_guard=%u,ok=%d\n",
           i,bytes,r->pi_bad,r->pi_guard,r->row_bad,r->row_guard,r->output_bad,
           r->frame_bad,r->frame_guard,ok);
    debugf("COMB,PROFILE,pass=%u,boot=0x%08x,data=0x%08x,restored=0x%08x,"
           "fast_on=0x%08x,fast_end=0x%08x,fast_off=0x%08x,ok=%d\n",
           i,U(profile_boot),U(p->data),U(p->restored),U(p->fast_on),U(p->fast_end),
           U(p->fast_off),clean);
}

static bool run(unsigned i)
{
    static const char *names[] = {"pi","cpu","serial","overlap"};
    const plan p = build_plan(i);
    debugf("COMB,ARM,case=c%u,pass=%u,layout=%s,mode=%s,bytes=%u,cart=0x%08x,dram=0x%08x\n",
           i,i,p.shift?"shift":"orig",names[p.mode],p.bytes,U(p.cart),U(p.dram));
    result r = {0};
    kernel fn = p.shift ? combine_shift : combine_orig;
    uint8_t *arg = at(ROW+10400);
    /* Exercise each selected kernel before clearing its data working set. */
    work(&p,true,&r);
    fn(arg);
    work(&p,true,&r);
    data_cache_hit_writeback_invalidate(at(LOW),WORK);
    view v = {
        .control=READ_VI(0), .origin=READ_VI(1), .width=READ_VI(2), .v_sync=READ_VI(6),
        .v_start=READ_VI(10), .x_scale=READ_VI(12), .y_scale=READ_VI(13)
    };
    pipe_profile profile = {0};
    stamp s = {0};
    const uint32_t timeout = TICKS_FROM_MS(250);
    const bool pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    bool armed = mode_ok(FRAME,true) && pipe_profile_enter(&profile);
    bool ok = armed && align_phase(&v) &&
              measure(&s,p.mode,p.bytes,p.cart,p.dram,fn,arg,timeout);
    v.post_lo = count_read();
    v.post_line = current_line();
    v.post_hi = count_read();
    v.origin_end = READ_VI(1);
    v.v_start_end = READ_VI(10);
    bool restored = pipe_profile_leave(&profile);
    if (!restored) pipe_profile_recover();
    if (t64_pi_read() != profile_boot) wide_recover();
    set_PI_interrupt(pi_irq);
    bool clean = armed && restored && (profile.fast_end >> 16) == 0x5b06;

    /* Preserve all dirty residuals before inspecting the actual memory. */
    data_cache_hit_writeback_invalidate(at(LOW),Q0-LOW);
    data_cache_hit_invalidate(at(Q0),Q_BYTES+PAD);
    data_cache_hit_invalidate(at(FRAME-PAD),SCREEN+2*PAD);
    work(&p,false,&r);
    frame(false,&r);
    ok = ok && clean && passed(&r) && mode_ok(FRAME,true);
    report(i,&v,&profile,&s,&r,p.bytes,clean,ok);
    return ok;
}

static const char *setup(void)
{
    if (!profile_supported) return "image_c";
    if (!stock) return "missing_vi_handler";
    const unsigned memory = get_memory_size();
    if (memory < 8*1024*1024) return "expansion_pak";
    const uint32_t low = READ_VI(1);
    if (!mode_ok(low,false)) return "startup_mode";
    void *allocation = malloc_uncached_aligned(PAD,ALLOCATION);
    if (!allocation) return "allocation";
    base = (uintptr_t)allocation & 0x1fffffffu;
    if (!fits(base,memory,low)) return "arena_bounds";
    arena = CachedAddr(allocation);
    hud = (const uint16_t *)(uintptr_t)(0x80000000u | low);
    data_cache_hit_invalidate((void *)hud,320*128*2);
    result r = {0};
    frame(true,&r);
    data_cache_hit_writeback_invalidate(at(FRAME-PAD),SCREEN+2*PAD);
    frame(false,&r);
    if (!passed(&r)) return "pixels";
    scan.saved = low;
    t64_crash_recovery_set_pre_crash_hook(wide_recover);
    sc64aux_set_reboot_hook(wide_recover);
    return switch_to(FRAME) ? NULL : "frame_switch";
}

int main(void)
{
    t64_crash_recovery_install();
    capturing = true;
    t64_status_init("sc64_pi_combine",T64_BUILD_SHA);
    capturing = false;
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="PI combine"});
    unsigned cases = 0, errors = 0;
    bool ready = pipe_profile_init();
    debugf("COMB,PLAN,cases=%u,row=0x%08x,q0=0x%08x,row_bytes=%u,q_bytes=%u,"
           "gap=%u,guard=%u,target=%u\n",CASES,ROW,Q0,ROW_BYTES,Q_BYTES,GAP,PAD,TARGET_LINE);
    const char *reason = ready ? setup() : "profile";
    if (reason) {
        debugf("COMB,UNSUPPORTED,reason=%s\n",reason);
        ++errors;
    } else {
        while (cases < CASES) {
            if (!run(cases)) {
                ++errors;
                break;
            }
            ++cases;
        }
    }
    if (!restore_status()) ++errors;
    if (!scan.saved || mode_ok(scan.saved,false))
        t64_status_update(&(t64_status_data){.phase="Done",.verification=errors?"FAIL":"PASS"});
    debugf("COMB,END,cases=%u,errors=%u\n", cases,errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
