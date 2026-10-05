#include <libdragon.h>

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "../rdram_tuning.h"
#include "probe_journal.h"

#ifndef T64_PROBE_ENABLE_RI_LATENCY_SWEEP
#define T64_PROBE_ENABLE_RI_LATENCY_SWEEP 0
#endif
#ifndef T64_PROBE_RI_LATENCY_DIRECTION
#define T64_PROBE_RI_LATENCY_DIRECTION 1
#endif
#ifndef T64_PROBE_RI_LATENCY_MAX_STEPS
#define T64_PROBE_RI_LATENCY_MAX_STEPS 3
#endif
#ifndef T64_PROBE_BUFFER_BYTES
#define T64_PROBE_BUFFER_BYTES (512u * 1024u)
#endif
#ifndef T64_PROBE_STRESS_PASSES
#define T64_PROBE_STRESS_PASSES 8
#endif
#ifndef T64_PROBE_REQUIRE_CONTROLLER_ARM
#define T64_PROBE_REQUIRE_CONTROLLER_ARM 1
#endif

#define ARRAY_COUNT(x) (sizeof(x) / sizeof((x)[0]))

static volatile uint32_t g_sink;

static void journal_stage(t64_rdram_journal_stage_t stage,
    uint32_t baseline_latency_reg, uint32_t candidate_latency_reg,
    uint32_t candidate_index, uint32_t candidate_count,
    uint32_t detail0, uint32_t detail1)
{
    t64_rdram_journal_entry_t entry = {
        .sequence = 0,
        .stage = stage,
        .baseline_latency_reg = baseline_latency_reg,
        .candidate_latency_reg = candidate_latency_reg,
        .candidate_index = candidate_index,
        .candidate_count = candidate_count,
        .detail0 = detail0,
        .detail1 = detail1,
    };
    (void)t64_rdram_journal_write(&entry);
}

static void log_snapshot(const t64_rdram_tuning_snapshot_t *s)
{
    debugf("T64RDRAM,SNAPSHOT,RI,mode=%08" PRIx32 ",config=%08" PRIx32
        ",select=%08" PRIx32 ",refresh=%08" PRIx32
        ",latency=%08" PRIx32 ",rerror=%08" PRIx32 "\n",
        s->ri.mode, s->ri.config, s->ri.select, s->ri.refresh,
        s->ri.latency, s->ri.rerror);

    debugf("T64RDRAM,SNAPSHOT,RDRAM_SELECTOR0,config=%08" PRIx32
        ",device_id=%08" PRIx32 ",delay=%08" PRIx32
        ",mode=%08" PRIx32 ",ref_interval=%08" PRIx32
        ",ref_row=%08" PRIx32 ",ras_interval=%08" PRIx32
        ",min_interval=%08" PRIx32 ",addr_select=%08" PRIx32
        ",device_manuf=%08" PRIx32 "\n",
        s->rdram_direct.config, s->rdram_direct.device_id,
        s->rdram_direct.delay, s->rdram_direct.mode,
        s->rdram_direct.ref_interval, s->rdram_direct.ref_row,
        s->rdram_direct.ras_interval, s->rdram_direct.min_interval,
        s->rdram_direct.addr_select, s->rdram_direct.device_manuf);
}

static void log_devices(const t64_rdram_device_snapshot_t *devices,
    size_t count)
{
    debugf("T64RDRAM,DISCOVERY,count=%lu\n", (unsigned long)count);
    for (size_t i = 0; i < count; ++i) {
        const t64_rdram_device_snapshot_t *d = &devices[i];
        debugf("T64RDRAM,DEVICE,index=%lu,selector=%u,base=%08" PRIx32
            ",config=%08" PRIx32 ",device_id=%08" PRIx32
            ",delay=%08" PRIx32 ",mode=%08" PRIx32
            ",ref_interval=%08" PRIx32 ",ref_row=%08" PRIx32
            ",ras_interval=%08" PRIx32 ",min_interval=%08" PRIx32
            ",addr_select=%08" PRIx32 ",device_manuf=%08" PRIx32 "\n",
            (unsigned long)i, (unsigned)d->selector, d->register_base,
            d->regs.config, d->regs.device_id, d->regs.delay,
            d->regs.mode, d->regs.ref_interval, d->regs.ref_row,
            d->regs.ras_interval, d->regs.min_interval,
            d->regs.addr_select, d->regs.device_manuf);
    }
}

static void show_snapshot(const t64_rdram_tuning_snapshot_t *s,
    const t64_rdram_device_snapshot_t *devices, size_t device_count,
    const char *phase)
{
    console_clear();
    printf("Tensor64 RI/RDRAM Probe\n");
    printf("%s\n\n", phase);
    printf("RDRAM: %d bytes%s\n", get_memory_size(),
        is_memory_expanded() ? " (Expansion Pak)" : "");
    printf("RI MODE    %08" PRIx32 "\n", s->ri.mode);
    printf("RI CONFIG  %08" PRIx32 "\n", s->ri.config);
    printf("RI SELECT  %08" PRIx32 "\n", s->ri.select);
    printf("RI REFRESH %08" PRIx32 "\n", s->ri.refresh);
    printf("RI LATENCY %08" PRIx32 " (field=%" PRIu32 ")\n",
        s->ri.latency, s->ri.latency & 0xFu);
    printf("RI RERROR  %08" PRIx32 "\n\n", s->ri.rerror);
    printf("RDRAM devices discovered: %lu\n", (unsigned long)device_count);
    size_t shown = device_count < 2 ? device_count : 2;
    for (size_t i = 0; i < shown; ++i) {
        printf("D%lu sel=%u delay=%08" PRIx32 "\n",
            (unsigned long)i, (unsigned)devices[i].selector,
            devices[i].regs.delay);
        printf("   ras=%08" PRIx32 " min=%08" PRIx32 "\n",
            devices[i].regs.ras_interval, devices[i].regs.min_interval);
    }
    console_render();
}

static uint32_t timed_read_ticks(const volatile uint32_t *buffer,
    size_t words, unsigned passes)
{
    uint32_t checksum = 0;
    uint32_t start = TICKS_READ();
    for (unsigned pass = 0; pass < passes; ++pass) {
        for (size_t i = 0; i < words; ++i)
            checksum = (checksum << 5) ^ (checksum >> 27) ^ buffer[i];
    }
    uint32_t ticks = TICKS_READ() - start;
    g_sink ^= checksum;
    return ticks;
}

static bool run_pattern(volatile uint32_t *buffer, size_t words,
    t64_rdram_pattern_t pattern, uint32_t seed, const char *tag)
{
    uint32_t write_start = TICKS_READ();
    t64_rdram_fill_pattern(buffer, words, pattern, seed);
    uint32_t write_ticks = TICKS_READ() - write_start;

    uint32_t check_start = TICKS_READ();
    t64_rdram_check_result_t r =
        t64_rdram_check_pattern(buffer, words, pattern, seed);
    uint32_t check_ticks = TICKS_READ() - check_start;

    debugf("T64RDRAM,PATTERN,%s,pattern=%u,passed=%u,words=%lu"
        ",write_ticks=%" PRIu32 ",check_ticks=%" PRIu32
        ",crc=%08" PRIx32 ",first_bad=%lu,expected=%08" PRIx32
        ",actual=%08" PRIx32 "\n",
        tag, (unsigned)pattern, r.passed ? 1u : 0u,
        (unsigned long)r.words_checked, write_ticks, check_ticks,
        r.crc32, (unsigned long)r.first_bad_word, r.expected, r.actual);

    return r.passed;
}

static bool baseline_integrity(volatile uint32_t *buffer, size_t words)
{
    static const t64_rdram_pattern_t patterns[] = {
        T64_RDRAM_PATTERN_ZERO,
        T64_RDRAM_PATTERN_ONES,
        T64_RDRAM_PATTERN_AA55,
        T64_RDRAM_PATTERN_55AA,
        T64_RDRAM_PATTERN_ADDRESS,
        T64_RDRAM_PATTERN_ADDRESS_INVERTED,
        T64_RDRAM_PATTERN_WALKING_ONE,
        T64_RDRAM_PATTERN_PRNG,
    };

    bool ok = true;
    for (size_t i = 0; i < ARRAY_COUNT(patterns); ++i) {
        uint32_t seed = UINT32_C(0x74364000) + (uint32_t)i;
        if (!run_pattern(buffer, words, patterns[i], seed, "baseline"))
            ok = false;
    }

    t64_rdram_fill_pattern(buffer, words, T64_RDRAM_PATTERN_PRNG,
        UINT32_C(0x64A11CE5));
    uint32_t read_ticks = timed_read_ticks(buffer, words, 4);
    debugf("T64RDRAM,BASELINE_READ,bytes=%lu,passes=4,ticks=%" PRIu32
        ",sink=%08" PRIx32 "\n",
        (unsigned long)(words * sizeof(uint32_t)), read_ticks, g_sink);

    return ok;
}

#if T64_PROBE_ENABLE_RI_LATENCY_SWEEP
static bool wait_for_write_arm(void)
{
#if !T64_PROBE_REQUIRE_CONTROLLER_ARM
    return true;
#else
    console_clear();
    printf("RI_LATENCY WRITE SWEEP ENABLED\n\n");
    printf("Baseline tests passed.\n");
    printf("This build can change RI timing.\n\n");
    printf("Hold Z + START for 2 seconds\n");
    printf("to arm the sweep.\n\n");
    printf("Reset/power-cycle to abort.\n");
    console_render();

    debugf("T64RDRAM,ARM,waiting_for_z_start\n");
    joypad_init();

    unsigned held_ms = 0;
    for (;;) {
        joypad_poll();
        joypad_buttons_t buttons = joypad_get_buttons(JOYPAD_PORT_1);
        if (buttons.z && buttons.start) {
            held_ms += 20;
            if (held_ms >= 2000) {
                debugf("T64RDRAM,ARM,confirmed\n");
                return true;
            }
        } else {
            held_ms = 0;
        }
        wait_ms(20);
    }
#endif
}

static bool stress_candidate(volatile uint32_t *buffer, size_t words,
    uint32_t field, uint32_t baseline_field)
{
    bool ok = true;
    for (unsigned pass = 0; pass < T64_PROBE_STRESS_PASSES; ++pass) {
        t64_rdram_pattern_t pattern;
        switch (pass % 4u) {
        case 0: pattern = T64_RDRAM_PATTERN_AA55; break;
        case 1: pattern = T64_RDRAM_PATTERN_ADDRESS; break;
        case 2: pattern = T64_RDRAM_PATTERN_WALKING_ONE; break;
        default: pattern = T64_RDRAM_PATTERN_PRNG; break;
        }

        uint32_t seed = UINT32_C(0x4C415400) ^ (field << 8) ^ pass;
        if (!run_pattern(buffer, words, pattern, seed, "ri_latency")) {
            ok = false;
            break;
        }
    }

    uint32_t read_ticks = timed_read_ticks(buffer, words, 8);
    debugf("T64RDRAM,LATENCY_STRESS,field=%" PRIu32
        ",baseline_field=%" PRIu32 ",passed=%u,read_ticks=%" PRIu32
        ",passes=%u\n",
        field, baseline_field, ok ? 1u : 0u, read_ticks,
        (unsigned)T64_PROBE_STRESS_PASSES);
    return ok;
}

static bool run_latency_sweep(volatile uint32_t *buffer, size_t words,
    const t64_rdram_tuning_snapshot_t *baseline)
{
    const t64_tune_param_t *param =
        t64_rdram_tune_param(T64_TUNE_PARAM_RI_LATENCY);
    if (!param)
        return false;

    t64_tune_candidate_t candidates[16];
    uint32_t max_steps = T64_PROBE_RI_LATENCY_MAX_STEPS;
    if (max_steps > ARRAY_COUNT(candidates))
        max_steps = ARRAY_COUNT(candidates);

    size_t count = t64_rdram_build_field_sweep(param, baseline->ri.latency,
        T64_PROBE_RI_LATENCY_DIRECTION, max_steps, candidates,
        ARRAY_COUNT(candidates));

    uint32_t baseline_field =
        t64_rdram_field_value(param, baseline->ri.latency);

    journal_stage(T64_RDRAM_JOURNAL_ARMED, baseline->ri.latency,
        baseline->ri.latency, 0, (uint32_t)count, baseline_field, 0);

    debugf("T64RDRAM,LATENCY_SWEEP_BEGIN,baseline=%" PRIu32
        ",direction=%d,candidates=%lu,max_steps=%" PRIu32 "\n",
        baseline_field, T64_PROBE_RI_LATENCY_DIRECTION,
        (unsigned long)count, max_steps);

    for (size_t i = 0; i < count; ++i) {
        uint32_t field = candidates[i].field_value;

        console_clear();
        printf("RI_LATENCY candidate %lu/%lu\n\n",
            (unsigned long)(i + 1), (unsigned long)count);
        printf("Baseline: %" PRIu32 "\n", baseline_field);
        printf("Candidate: %" PRIu32 "\n\n", field);
        printf("Testing in 1 second...\n");
        printf("If this freezes, reset the N64.\n");
        console_render();

        journal_stage(T64_RDRAM_JOURNAL_CANDIDATE_BEGIN,
            baseline->ri.latency, candidates[i].register_value,
            (uint32_t)i, (uint32_t)count, field, baseline_field);
        debugf("T64RDRAM,LATENCY_CANDIDATE,begin,index=%lu,field=%" PRIu32
            ",register=%08" PRIx32 "\n",
            (unsigned long)i, field, candidates[i].register_value);
        fflush(stderr);
        wait_ms(1000);

        if (!t64_rdram_ri_clear_errors()) {
            debugf("T64RDRAM,LATENCY_CANDIDATE,error_clear_failed,index=%lu"
                ",pre_errors=%" PRIu32 "\n",
                (unsigned long)i, t64_rdram_ri_error_status());
            return false;
        }

        if (!t64_rdram_apply_candidate(param, &candidates[i])) {
            debugf("T64RDRAM,LATENCY_CANDIDATE,apply_failed,index=%lu"
                ",field=%" PRIu32 "\n", (unsigned long)i, field);
            journal_stage(T64_RDRAM_JOURNAL_CANDIDATE_FAIL,
                baseline->ri.latency, candidates[i].register_value,
                (uint32_t)i, (uint32_t)count, field, UINT32_C(0xA001));
            (void)t64_rdram_restore_register(param, baseline->ri.latency);
            return false;
        }

        bool passed = stress_candidate(buffer, words, field, baseline_field);
        uint32_t ri_errors = t64_rdram_ri_error_status();
        if (ri_errors != 0u)
            passed = false;

        bool restored =
            t64_rdram_restore_register(param, baseline->ri.latency);

        if (!restored) {
            journal_stage(T64_RDRAM_JOURNAL_RESTORE_FAIL,
                baseline->ri.latency, candidates[i].register_value,
                (uint32_t)i, (uint32_t)count, field, 0);
        } else {
            journal_stage(passed ? T64_RDRAM_JOURNAL_CANDIDATE_PASS :
                T64_RDRAM_JOURNAL_CANDIDATE_FAIL,
                baseline->ri.latency, candidates[i].register_value,
                (uint32_t)i, (uint32_t)count, field, passed ? 1u : 0u);
        }

        debugf("T64RDRAM,LATENCY_CANDIDATE,end,index=%lu,field=%" PRIu32
            ",passed=%u,ri_errors=%" PRIu32 ",restored=%u,current=%" PRIu32
            "\n",
            (unsigned long)i, field, passed ? 1u : 0u, ri_errors,
            restored ? 1u : 0u,
            t64_rdram_field_value(param, *(volatile uint32_t *)(uintptr_t)
                T64_RI_LATENCY_ADDR));
        (void)t64_rdram_ri_clear_errors();
        fflush(stderr);

        if (!restored || !passed)
            return false;

        wait_ms(250);
    }

    journal_stage(T64_RDRAM_JOURNAL_DONE, baseline->ri.latency,
        baseline->ri.latency, (uint32_t)count, (uint32_t)count, 1, 0);
    debugf("T64RDRAM,LATENCY_SWEEP_END,status=passed,candidates=%lu\n",
        (unsigned long)count);
    return true;
}
#endif

int main(void)
{
    console_init();
    console_set_render_mode(RENDER_MANUAL);
    console_set_debug(false);

    bool usb_log = debug_init_usblog();
    bool emu_log = debug_init_emulog();

    t64_rdram_journal_init();

    t64_rdram_tuning_snapshot_t baseline;
    t64_rdram_capture_snapshot(&baseline);
    journal_stage(T64_RDRAM_JOURNAL_BOOT, baseline.ri.latency,
        baseline.ri.latency, 0, 0, (uint32_t)get_memory_size(),
        is_memory_expanded() ? 1u : 0u);
    t64_rdram_device_snapshot_t devices[T64_RDRAM_MAX_DEVICES];
    size_t device_count =
        t64_rdram_discover_devices(devices, ARRAY_COUNT(devices));

    debugf("T64RDRAM,START,schema=2,gcc=%s,rdram_bytes=%d"
        ",expansion_pak=%u,usb_log=%u,emu_log=%u,writes_compiled=%u"
        ",buffer_bytes=%u\n",
        __VERSION__, get_memory_size(), is_memory_expanded() ? 1u : 0u,
        usb_log ? 1u : 0u, emu_log ? 1u : 0u,
        (unsigned)T64_PROBE_ENABLE_RI_LATENCY_SWEEP,
        (unsigned)T64_PROBE_BUFFER_BYTES);
    log_snapshot(&baseline);
    log_devices(devices, device_count);
    show_snapshot(&baseline, devices, device_count,
        "Captured post-IPL3 state");

    size_t bytes = T64_PROBE_BUFFER_BYTES;
    bytes &= ~(sizeof(uint32_t) - 1u);
    volatile uint32_t *buffer = malloc_uncached(bytes);
    if (!buffer) {
        console_clear();
        printf("Scratch allocation failed: %lu bytes\n",
            (unsigned long)bytes);
        console_render();
        debugf("T64RDRAM,ERROR,scratch_allocation_failed,bytes=%lu\n",
            (unsigned long)bytes);
        for (;;) wait_ms(1000);
    }

    console_clear();
    printf("Testing scratch RDRAM...\n\n");
    printf("%lu bytes, 8 patterns\n", (unsigned long)bytes);
    printf("No timing writes yet.\n");
    console_render();

    journal_stage(T64_RDRAM_JOURNAL_BASELINE_BEGIN, baseline.ri.latency,
        baseline.ri.latency, 0, 0, (uint32_t)bytes, 0);
    bool baseline_ok = baseline_integrity(buffer, bytes / sizeof(uint32_t));
    journal_stage(baseline_ok ? T64_RDRAM_JOURNAL_BASELINE_PASS :
        T64_RDRAM_JOURNAL_BASELINE_FAIL, baseline.ri.latency,
        baseline.ri.latency, 0, 0, (uint32_t)bytes, baseline_ok ? 1u : 0u);
    debugf("T64RDRAM,BASELINE,status=%s\n",
        baseline_ok ? "passed" : "failed");

    if (!baseline_ok) {
        console_clear();
        printf("BASELINE MEMORY TEST FAILED\n");
        printf("No timing writes attempted.\n");
        console_render();
        free_uncached((void *)buffer);
        for (;;) wait_ms(1000);
    }

#if T64_PROBE_ENABLE_RI_LATENCY_SWEEP
    bool sweep_ok = false;
    if (wait_for_write_arm())
        sweep_ok = run_latency_sweep(buffer, bytes / sizeof(uint32_t), &baseline);

    t64_rdram_tuning_snapshot_t after;
    t64_rdram_capture_snapshot(&after);
    debugf("T64RDRAM,FINAL,latency_before=%08" PRIx32
        ",latency_after=%08" PRIx32 ",ri_errors=%" PRIu32 ",status=%s\n",
        baseline.ri.latency, after.ri.latency,
        t64_rdram_ri_error_status(),
        sweep_ok ? "passed" : "stopped");
    debugf("T64RDRAM,DONE,status=%s,mode=ri_latency_sweep\n",
        sweep_ok ? "passed" : "stopped");

    console_clear();
    printf("RI_LATENCY sweep %s\n\n", sweep_ok ? "PASSED" : "STOPPED");
    printf("Baseline reg: %08" PRIx32 "\n", baseline.ri.latency);
    printf("Final reg:    %08" PRIx32 "\n", after.ri.latency);
    printf("\nReset when ready.\n");
    console_render();
#else
    console_clear();
    printf("READ-ONLY PROBE PASSED\n\n");
    printf("Register inventory captured.\n");
    printf("Scratch RDRAM integrity passed.\n\n");
    printf("No RI/RDRAM timing writes occurred.\n");
    printf("Safe to reset.\n");
    console_render();
    journal_stage(T64_RDRAM_JOURNAL_DONE, baseline.ri.latency,
        baseline.ri.latency, 0, 0, 1u, 0u);
    debugf("T64RDRAM,DONE,status=passed,mode=read_only\n");
#endif

    debugf("T64BENCH,DONE\n");
    free_uncached((void *)buffer);
    fflush(stderr);
    for (;;) wait_ms(1000);
}
