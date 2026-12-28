/* Image C service comparison. No model, arithmetic kernel or RSP dispatch. */
#include "plan.h"
#include <libdragon.h>
#include <cop0.h>
#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"

#define REPORT debugf
#define Q8_PI_PIPE_SD_MIXED  /* select the shared profile's pre-disarm FAST sample */
static inline uint32_t count_read(void)
{
    uint32_t v;
    __asm__ volatile ("mfc0 %0,$9" : "=r"(v) :: "memory");
    return v;
}
#include "../rsp_weight_format_bench/q8_pi_pipe_mode6.inc"
#include "sd_transport.h"
#include "train.h"

static uint32_t *target;
static uint32_t destination;
static unsigned jobs;
static mix_span stage;
static _Alignas(16) uint8_t boundary[MIX_WINDOWS][2][MIX_SECTOR];

/* A stock, read-only firmware transaction initializes each 64 KiB stripe.
 * The stock oracle and surrounding cart bytes are checked at boot timings.
 * SD-free controls compare the same poison without refilling after the run. */
static bool fill_stripe(uint32_t cart)
{
    return mixed_fw_wait() && mixed_write(MIX_FW_ARG0, mixed_lba[0] + mixed_poison) &&
           mixed_write(MIX_FW_ARG1, 0) && mixed_write(MIX_FW_STATUS, 'I') &&
           mixed_fw_wait() && mixed_write(MIX_FW_ARG0, cart) &&
           mixed_write(MIX_FW_ARG1, MIX_SLAB) && mixed_write(MIX_FW_STATUS, 's') &&
           mixed_fw_wait();
}

static bool cart_check(bool before, unsigned *bad, unsigned *guard)
{
    uint8_t *ram = CachedAddr(mixed_slab);
    for (unsigned w = 0; w < MIX_WINDOWS; ++w) {
        uint32_t base = 0x10000000u + mixed_cart[w];
        for (unsigned side = 0; side < 2; ++side) {
            uint32_t cart = side ? base + MIX_BYTES : base - MIX_SECTOR;
            uint8_t *saved = boundary[w][side];
            if (!mixed_dma(mixed_slab, cart, MIX_SECTOR, true))
                return false;
            data_cache_hit_invalidate(ram, MIX_SECTOR);
            if (before)
                memcpy(saved, ram, MIX_SECTOR);
            else
                *guard += memcmp(saved, ram, MIX_SECTOR) != 0;
        }
        for (unsigned off = 0; off < MIX_BYTES; off += STRIPE) {
            if (before && !fill_stripe(base + off))
                return false;
            const uint8_t *want = before || !jobs ?
                mixed_oracle[0] + mixed_poison * MIX_SECTOR : mixed_oracle[w] + off;
            for (unsigned i = 0; i < STRIPE; ++i)
                ram[i] = want[i] ^ 0xff;
            memset(ram - MIX_GUARD, 0x5a, MIX_GUARD);
            memset(ram + STRIPE, 0xa5, MIX_GUARD);
            data_cache_hit_writeback_invalidate(ram - MIX_GUARD, STRIPE + 2*MIX_GUARD);
            if (!mixed_dma(mixed_slab, base + off, STRIPE, true))
                return false;
            data_cache_hit_invalidate(ram - MIX_GUARD, STRIPE + 2*MIX_GUARD);
            for (unsigned i = 0; i < STRIPE; ++i)
                *bad += ram[i] != want[i];
            for (int i = 0; i < MIX_GUARD; ++i) {
                *guard += ram[i-MIX_GUARD] != 0x5a;
                *guard += ram[STRIPE+i] != 0xa5;
            }
        }
    }
    return !*bad && !*guard;
}

static bool begin(mix_case *m)
{
    if (!profile_pi_idle() || t64_pi_set(profile_boot) != profile_boot)
        return false;
    mixed_list = true;
    uint32_t state;
    descriptors(mixed_ring, mixed_lba);
    data_cache_hit_writeback(mixed_ring, sizeof(mixed_ring));
    stage.lo = count_read();
    if (!mixed_write(MIX_SL_CTL, 0x5353) || !profile_cart_read(MIX_SL_CTL, &state) ||
        state != MIX_LIST_ON || !mixed_dma(mixed_ring, MIX_SL_RING, sizeof(mixed_ring), false))
        return false;
    stage.hi = count_read();
    mixed_record = true;
    if (!mixed_write(PIPE_C_TRACE, 0x540b0000) || !mixed_mark(&m->mark[0], MIX_OPEN))
        return false;
    m->vi_in = *(volatile uint32_t *)0xa4400010u & 1023u;
    m->start = m->post.lo = count_read();
    bool posted = mixed_write(MIX_SL_TAIL, jobs);
    m->post.hi = count_read();
    return posted && t64_pi_set(PIPE_C_TUNED) == PIPE_C_TUNED;
}

/* No bus traffic from an SD-only post to the end of its quiet time.
 * In PI arms, only observe HEAD after the entire fixed train is idle. */
static bool mixed_wait(mix_case *m)
{
    do {
        mix_poll p = {.time.lo = count_read(), .index = m->polls++};
        bool ok = profile_cart_read(MIX_SL_CTL, &p.raw);
        p.time.hi = count_read();
        unsigned head = (p.raw >> 16) & 63;
        if (!ok || !(p.raw & MIX_LIST_ON) || p.raw & MIX_LIST_ERROR ||
            (p.raw & 63) != jobs || head < m->observed || head > jobs)
            return false;
        if (head != m->observed || !p.index)
            m->visits[m->kept++] = p;
        m->observed = head;
        if (head == jobs) {
            m->head = p.time;
            return !(p.raw & MIX_LIST_BUSY);
        }
        if (p.time.hi - m->post.hi >= TICKS_FROM_MS(1000))
            return false;
        wait_ticks(TICKS_FROM_US(50));
    } while (true);
}

static void emit_pi(const char *name)
{
    for (unsigned i = 0; i < completed; ++i) {
        const pi_stamp *s = stamps + i;
        REPORT("JOINT,PI,case=%s,id=%u,launch_lo=%lu,len_lo=%lu,launch_hi=%lu,"
               "poll_lo=%lu,status=0x%08lx,busy_lo=%lu,idle_hi=%lu,final=0x%08lx,join_hi=%lu\n",
               name, i, (unsigned long)s->launch_lo, (unsigned long)s->len_lo,
               (unsigned long)s->launch_hi, (unsigned long)s->poll_lo,
               (unsigned long)s->status, (unsigned long)s->busy_lo, (unsigned long)s->idle_hi,
               (unsigned long)s->final, (unsigned long)s->join_hi);
    }
}

static bool run_arm(unsigned pass)
{
    const arm *a = arms + pass;
    const char *name = a->name;
    jobs = a->jobs;
    completed = 0;
    stage = (mix_span){0};
    const unsigned expect = a->chunk ? PI_SIZE / a->chunk : 0;
    REPORT("JOINT,ARM,case=%s,pass=%u,jobs=%u,chunk=%u,fragments=%u,cart=0x10080000,dram=0x%08lx\n",
           name, pass, jobs, a->chunk, expect, (unsigned long)destination);
    unsigned bad = 0, guard = 0;
    bool filled = cart_check(true, &bad, &guard);
    REPORT("JOINT,PREFILL,case=%s,lba=%lu,bad=%u,guard=%u,ok=%d\n",
           name, (unsigned long)(mixed_lba[0]+mixed_poison), bad, guard, filled);
    if (!filled)
        return false;
    pi_prefill(target);
    data_cache_hit_writeback_invalidate(target - PAD/4, PI_SIZE + 2*PAD);

    mix_case m = {0};
    pipe_profile profile = {0};
    bool pi_irq = (*(volatile uint32_t *)0xa430000cu & 0x10u) != 0;
    set_PI_interrupt(0);
    bool armed = pipe_profile_enter(&profile) && begin(&m);
    bool issued = armed;
    if (armed) {
        if (a->chunk)
            issued = pi_train(destination, a->chunk);
        else
            while ((uint32_t)(count_read() - m.post.hi) < SD_DELAY) {}
    }
    bool ok = mixed_end(&m, issued);
    profile.fast_end = m.fast;
    profile.fast_sampled = m.fast_sampled;
    bool restored = pipe_profile_leave(&profile);
    if (!restored)
        pipe_profile_recover();
    while (t64_pi_read() != profile_boot)
        pipe_profile_recover();
    set_PI_interrupt(pi_irq);

    bool profile_ok = armed && restored && (profile.fast_end >> 16) == 0x5b06;
    unsigned pi_bad = 0, pi_guard = 0;
    data_cache_hit_invalidate(target - PAD/4, PI_SIZE + 2*PAD);
    pi_check(target, a->chunk != 0, &pi_bad, &pi_guard);
    ok = ok && profile_ok && cart_check(false, &bad, &guard) &&
         !pi_bad && !pi_guard && completed == expect;
    REPORT("JOINT,STAGE,case=%s,lo=%lu,hi=%lu\n", name, (unsigned long)stage.lo, (unsigned long)stage.hi);
    emit_pi(name);
    REPORT("JOINT,CHECK,case=%s,pi_bytes=%u,pi_bad=%u,pi_guard=%u,sd_bytes=2097152,sd_bad=%u,sd_guard=%u,ok=%d\n",
           name, completed * a->chunk, pi_bad, pi_guard, bad, guard, ok);
    mixed_report(&m, pass, name, ok);
    REPORT("JOINT,PROFILE,pass=%u,boot=0x%08lx,data=0x%08lx,restored=0x%08lx,"
           "fast_on=0x%08lx,fast_end=0x%08lx,fast_off=0x%08lx,ok=%d\n",
           pass, (unsigned long)profile_boot, (unsigned long)profile.data,
           (unsigned long)profile.restored, (unsigned long)profile.fast_on,
           (unsigned long)profile.fast_end, (unsigned long)profile.fast_off, profile_ok);
    return ok;
}

static const char *setup(void)
{
    if (get_memory_size() < 8*1024*1024)
        return "expansion_pak";
    void *arena = malloc_uncached_aligned(PAD, PI_SIZE + 2*PAD);
    if (!arena)
        return "pi_allocation";
    target = (uint32_t *)CachedAddr(arena) + PAD/4;
    destination = (uintptr_t)target & 0x1fffffffu;
    if ((destination & (PAD-1)) || destination + PI_SIZE + PAD > get_memory_size())
        return "pi_bounds";
    return mixed_init();
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("sc64_joint_service", T64_BUILD_SHA);
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase = "SD and PI"});
    unsigned cases = 0, errors = 0;
    bool ready = pipe_profile_init();
    REPORT("JOINT,PLAN,cases=10,jobs=16,page=131072,pi_bytes=4194304,delay=4000000,poll_us=50,control=0x0b\n");
    const char *reason = ready ? setup() : "profile_init";
    if (reason) {
        REPORT("JOINT,UNSUPPORTED,reason=%s\n", reason);
        ++errors;
    } else {
        for (unsigned w = 0; w < MIX_WINDOWS; ++w)
            REPORT("JOINT,EXTENT,id=%u,file_sector=%u,lba=%lu,cart=0x%08lx,sectors=2048\n",
                   w, mixed_offsets[w], (unsigned long)mixed_lba[w], (unsigned long)mixed_cart[w]);
        for (unsigned i = 0; i < CASES; ++i) {
            if (!run_arm(i)) {
                ++errors;
                break;
            }
            ++cases;
        }
    }
    if (mixed_mounted)
        debug_close_sdfs();
    if (mixed_release && !mixed_fw_sd(0, NULL))
        ++errors;
    t64_status_update(&(t64_status_data){.phase = "Done", .verification = errors ? "FAIL" : "PASS"});
    REPORT("JOINT,END,cases=%u,errors=%u\n", cases, errors);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
