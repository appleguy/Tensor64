#include "../common/t64_status.h"
#include <libdragon.h>

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "../rdram_tuning.h"
#include "../sc64aux.h"
#include "../crash_recovery.h"
#include "probe_journal.h"

#ifndef T64_PROBE_ENABLE_RI_LATENCY_SWEEP
#define T64_PROBE_ENABLE_RI_LATENCY_SWEEP 0
#endif
#ifndef T64_PROBE_ENABLE_RI_ERROR_DIAGNOSTIC
#define T64_PROBE_ENABLE_RI_ERROR_DIAGNOSTIC 0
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
#ifndef T64_PROBE_REQUIRE_HOST_ARM
#define T64_PROBE_REQUIRE_HOST_ARM 1
#endif
#ifndef T64_PROBE_ARM_GRACE_MS
#define T64_PROBE_ARM_GRACE_MS 3000
#endif

#define ARRAY_COUNT(x) (sizeof(x) / sizeof((x)[0]))

/* App-specific AUX words. 0xFFxxxxxx is reserved by SC64 itself. */
#define T64_RDRAM_AUX_ARM    UINT32_C(0x54364152) /* "T6AR" */
#define T64_RDRAM_AUX_REBOOT UINT32_C(0x54365242) /* "T6RB" */

#define PI_PROBE_ASSET "pi_blob.bin"
#define T64_PI_DRAM_REG (*(volatile uint32_t *)UINT32_C(0xA4600000))
#define T64_PI_CART_REG (*(volatile uint32_t *)UINT32_C(0xA4600004))
#define T64_PI_WR_LEN_REG (*(volatile uint32_t *)UINT32_C(0xA460000C))
#define T64_PI_STATUS_REG (*(volatile uint32_t *)UINT32_C(0xA4600010))

typedef struct {
    uint32_t bytes;
    uint32_t offset;
    uint32_t reference_crc;
} pi_probe_case_t;

static pi_probe_case_t g_pi_cases[] = {
    { 4096u,   0x00001000u, 0u },
    { 65536u,  0x00020000u, 0u },
    { 524288u, 0x00040000u, 0u },
};
static uint32_t g_pi_asset_base;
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

static uint32_t log_ri_error_phase(const char *phase)
{
    t64_rdram_tuning_snapshot_t s;
    t64_rdram_capture_snapshot(&s);
    debugf("T64RDRAM,RI_ERROR,phase=%s,raw=%08" PRIx32
        ",defined=%" PRIu32 ",nack=%u,ack=%u\n",
        phase, s.ri.rerror, t64_rdram_ri_error_status(),
        (unsigned)(s.ri.rerror & 1u),
        (unsigned)((s.ri.rerror >> 1) & 1u));
    return s.ri.rerror;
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

static uint32_t poll_host_control(void)
{
    uint32_t message = sc64aux_poll();
    if (message == T64_RDRAM_AUX_REBOOT) {
        debugf("T64RDRAM,AUX_REBOOT,confirmed,message=%08" PRIx32
            ",grace_ms=%u\n", message, (unsigned)T64_PROBE_ARM_GRACE_MS);
        fflush(stderr);
        wait_ms(T64_PROBE_ARM_GRACE_MS);
        sc64aux_reboot();
    }
    return message;
}

static void wait_for_host_reboot(void)
{
    debugf("T64RDRAM,AUX_IDLE,ready=%u,waiting_for_host_reboot=1,message=%08" PRIx32 "\n",
        sc64aux_ready() ? 1u : 0u, T64_RDRAM_AUX_REBOOT);
    fflush(stderr);
    for (;;) {
        (void)poll_host_control();
        wait_ms(5);
    }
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

static bool pi_wait_idle(uint32_t timeout_ticks)
{
    uint32_t start = TICKS_READ();
    while (T64_PI_STATUS_REG & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > timeout_ticks) {
            T64_PI_STATUS_REG = 3u;
            return false;
        }
    }
    return true;
}

static uint32_t pi_crc32(const uint8_t *data, uint32_t size)
{
    uint32_t crc = UINT32_MAX;
    for (uint32_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (UINT32_C(0xEDB88320) &
                (uint32_t)-(int32_t)(crc & 1u));
    }
    return ~crc;
}

static bool pi_raw_read(uint8_t *dst, uint32_t cart_addr, uint32_t bytes,
    uint32_t *issue_pre, uint32_t *issue_post, uint32_t *done)
{
    if (!dst || !bytes || (cart_addr & 1u))
        return false;
    if (!pi_wait_idle((uint32_t)TICKS_PER_SECOND))
        return false;

    T64_PI_DRAM_REG = (uint32_t)(uintptr_t)dst & UINT32_C(0x1FFFFFFF);
    T64_PI_CART_REG = cart_addr & UINT32_C(0x1FFFFFFF);
    uint32_t pre = TICKS_READ();
    T64_PI_WR_LEN_REG = bytes - 1u;
    uint32_t post = TICKS_READ();
    while (T64_PI_STATUS_REG & 3u) {
        if ((uint32_t)(TICKS_READ() - post) > (uint32_t)TICKS_PER_SECOND) {
            T64_PI_STATUS_REG = 3u;
            return false;
        }
    }
    uint32_t end = TICKS_READ();

    if (issue_pre) *issue_pre = pre;
    if (issue_post) *issue_post = post;
    if (done) *done = end;
    return true;
}

static bool pi_probe_run(uint8_t *buffer, size_t buffer_bytes,
    uint32_t latency_field, const char *phase, unsigned samples)
{
    if (!g_pi_asset_base || !buffer || samples == 0)
        return false;

    bool all_ok = true;
    for (size_t ci = 0; ci < ARRAY_COUNT(g_pi_cases); ++ci) {
        pi_probe_case_t *c = &g_pi_cases[ci];
        if (c->bytes > buffer_bytes) {
            all_ok = false;
            continue;
        }

        uint64_t sum_lower = 0;
        uint64_t sum_upper = 0;
        uint32_t min_lower = UINT32_MAX;
        uint32_t max_upper = 0;
        bool case_ok = true;

        for (unsigned sample = 0; sample < samples; ++sample) {
            uint32_t pre = 0, post = 0, done = 0;
            if (!pi_raw_read(buffer, g_pi_asset_base + c->offset, c->bytes,
                    &pre, &post, &done)) {
                case_ok = false;
                break;
            }

            uint32_t crc = pi_crc32(buffer, c->bytes);
            if (c->reference_crc == 0u)
                c->reference_crc = crc;
            if (crc != c->reference_crc) {
                debugf("T64RDRAM,PI_CRC_FAIL,phase=%s,latency=%" PRIu32
                    ",bytes=%" PRIu32 ",sample=%u,expected=%08" PRIx32
                    ",actual=%08" PRIx32 "\n",
                    phase, latency_field, c->bytes, sample,
                    c->reference_crc, crc);
                case_ok = false;
                break;
            }

            uint32_t lower = done - post;
            uint32_t upper = done - pre;
            sum_lower += lower;
            sum_upper += upper;
            if (lower < min_lower) min_lower = lower;
            if (upper > max_upper) max_upper = upper;
        }

        debugf("T64RDRAM,PI,phase=%s,latency=%" PRIu32
            ",bytes=%" PRIu32 ",samples=%u,passed=%u"
            ",sum_lower_ticks=%" PRIu64 ",sum_upper_ticks=%" PRIu64
            ",min_lower_ticks=%" PRIu32 ",max_upper_ticks=%" PRIu32
            ",reference_crc=%08" PRIx32 "\n",
            phase, latency_field, c->bytes, samples, case_ok ? 1u : 0u,
            sum_lower, sum_upper, min_lower == UINT32_MAX ? 0u : min_lower,
            max_upper, c->reference_crc);

        if (!case_ok)
            all_ok = false;
    }

    return all_ok;
}

static bool pi_probe_init(uint8_t *buffer, size_t buffer_bytes)
{
    int ret = dfs_init(DFS_DEFAULT_LOCATION);
    if (ret != DFS_ESUCCESS) {
        debugf("T64RDRAM,PI_INIT,passed=0,dfs=%d\n", ret);
        return false;
    }

    int handle = dfs_open(PI_PROBE_ASSET);
    g_pi_asset_base = dfs_rom_addr(PI_PROBE_ASSET);
    int asset_size = handle >= 0 ? dfs_size((uint32_t)handle) : handle;
    if (!g_pi_asset_base || asset_size < 0) {
        debugf("T64RDRAM,PI_INIT,passed=0,base=%08" PRIx32
            ",size=%d\n", g_pi_asset_base, asset_size);
        return false;
    }

    for (size_t i = 0; i < ARRAY_COUNT(g_pi_cases); ++i) {
        if ((uint64_t)g_pi_cases[i].offset + g_pi_cases[i].bytes >
            (uint32_t)asset_size) {
            debugf("T64RDRAM,PI_INIT,passed=0,reason=asset_short,index=%lu\n",
                (unsigned long)i);
            return false;
        }
    }

    debugf("T64RDRAM,PI_INIT,passed=1,base=%08" PRIx32 ",size=%d\n",
        g_pi_asset_base, asset_size);
    return pi_probe_run(buffer, buffer_bytes, UINT32_MAX, "baseline", 8);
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
#if !T64_PROBE_REQUIRE_HOST_ARM
    return true;
#else
    console_clear();
    printf("RI_LATENCY WRITE SWEEP ENABLED\n\n");
    printf("Baseline tests passed.\n");
    printf("This build can change RI timing.\n\n");
    printf("Waiting for host AUX ARM...\n");
    printf("Reset/power-cycle to abort.\n");
    console_render();

    debugf("T64RDRAM,ARM,waiting_for_aux,message=%08" PRIx32
        ",aux_ready=%u\n",
        T64_RDRAM_AUX_ARM, sc64aux_ready() ? 1u : 0u);
    fflush(stderr);

    if (!sc64aux_ready()) {
        debugf("T64RDRAM,ARM,failed,reason=aux_not_ready\n");
        return false;
    }

    for (;;) {
        uint32_t message = poll_host_control();
        if (message == T64_RDRAM_AUX_ARM) {
            debugf("T64RDRAM,ARM,confirmed,source=aux,message=%08" PRIx32
                ",grace_ms=%u\n", message, (unsigned)T64_PROBE_ARM_GRACE_MS);
            fflush(stderr);
            wait_ms(T64_PROBE_ARM_GRACE_MS);
            return true;
        }
        wait_ms(5);
    }
#endif
}

static bool stress_run(volatile uint32_t *buffer, size_t words,
    uint32_t field, uint32_t baseline_field,
    uint32_t *read_ticks_out, bool *pi_ok_out)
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
    bool pi_ok = pi_probe_run((uint8_t *)buffer, words * sizeof(uint32_t),
        field, "ri_latency", 8);
    ok = ok && pi_ok;
    *read_ticks_out = read_ticks;
    *pi_ok_out = pi_ok;
    return ok;
}

static bool stress_candidate(volatile uint32_t *buffer, size_t words,
    uint32_t field, uint32_t baseline_field)
{
    uint32_t read_ticks = 0;
    bool pi_ok = false;
    bool ok = stress_run(buffer, words, field, baseline_field,
        &read_ticks, &pi_ok);
    debugf("T64RDRAM,LATENCY_STRESS,field=%" PRIu32
        ",baseline_field=%" PRIu32 ",passed=%u,pi_passed=%u"
        ",read_ticks=%" PRIu32 ",passes=%u\n",
        field, baseline_field, ok ? 1u : 0u, pi_ok ? 1u : 0u,
        read_ticks, (unsigned)T64_PROBE_STRESS_PASSES);
    return ok;
}

/* Same conditions as a candidate, but at the boot field. Emitted before and
 * after the sweep so every candidate is bracketed by an in-boot baseline
 * measured with identical passes, buffer and PI asset. */
static bool stress_baseline(const char *role, volatile uint32_t *buffer,
    size_t words, uint32_t baseline_field)
{
    uint32_t read_ticks = 0;
    bool pi_ok = false;
    bool ok = stress_run(buffer, words, baseline_field, baseline_field,
        &read_ticks, &pi_ok);
    debugf("T64RDRAM,LATENCY_BASELINE_STRESS,role=%s,field=%" PRIu32
        ",passed=%u,pi_passed=%u,read_ticks=%" PRIu32 ",passes=%u\n",
        role, baseline_field, ok ? 1u : 0u, pi_ok ? 1u : 0u,
        read_ticks, (unsigned)T64_PROBE_STRESS_PASSES);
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

    if (!stress_baseline("pre", buffer, words, baseline_field))
        return false;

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

    if (!stress_baseline("post", buffer, words, baseline_field))
        return false;

    journal_stage(T64_RDRAM_JOURNAL_DONE, baseline->ri.latency,
        baseline->ri.latency, (uint32_t)count, (uint32_t)count, 1, 0);
    debugf("T64RDRAM,LATENCY_SWEEP_END,status=passed,candidates=%lu\n",
        (unsigned long)count);
    return true;
}
#endif

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("rdram_probe", T64_BUILD_SHA);
    console_init();
    console_set_render_mode(RENDER_MANUAL);
    console_set_debug(false);

    bool usb_log = debug_init_usblog();
    bool emu_log = debug_init_emulog();
    /* The host's USB debug reader attaches only after `upload --reboot` returns; lines printed in the first
       ~0.5 s are lost (B-P1 capture 20261020-0114 lost START/RI/DEVICE). Give the reader time to attach. */
    wait_ms(3000);

    sc64aux_init(NULL);
    debugf("T64RDRAM,AUX_INIT,ready=%u\n", sc64aux_ready() ? 1u : 0u);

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
        ",error_clear_compiled=%u,buffer_bytes=%u\n",
        __VERSION__, get_memory_size(), is_memory_expanded() ? 1u : 0u,
        usb_log ? 1u : 0u, emu_log ? 1u : 0u,
        (unsigned)T64_PROBE_ENABLE_RI_LATENCY_SWEEP,
        (unsigned)T64_PROBE_ENABLE_RI_ERROR_DIAGNOSTIC,
        (unsigned)T64_PROBE_BUFFER_BYTES);
    log_snapshot(&baseline);
    log_ri_error_phase("boot_snapshot");
    log_devices(devices, device_count);
    log_ri_error_phase("after_discovery");
    show_snapshot(&baseline, devices, device_count,
        "Captured post-IPL3 state");

#if T64_PROBE_ENABLE_RI_ERROR_DIAGNOSTIC
    uint32_t error_diag_initial_raw = baseline.ri.rerror;
    uint32_t error_diag_after_clear_raw = UINT32_MAX;
    uint32_t error_diag_after_scratch_raw = UINT32_MAX;
    uint32_t error_diag_after_pi_raw = UINT32_MAX;
    uint32_t error_before_clear = t64_rdram_ri_error_status();
    bool error_clear_ok = t64_rdram_ri_clear_errors();
    error_diag_after_clear_raw = log_ri_error_phase("after_clear");
    debugf("T64RDRAM,RI_ERROR_CLEAR,before=%" PRIu32
        ",passed=%u,after=%" PRIu32 "\n",
        error_before_clear, error_clear_ok ? 1u : 0u,
        t64_rdram_ri_error_status());
    if (!error_clear_ok) {
        debugf("T64RDRAM,DONE,status=failed,mode=ri_error_diagnostic\n");
        debugf("T64BENCH,DONE\n");
        fflush(stderr);
        wait_for_host_reboot();
    }
#endif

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
        wait_for_host_reboot();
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
#if T64_PROBE_ENABLE_RI_ERROR_DIAGNOSTIC
    error_diag_after_scratch_raw = log_ri_error_phase("after_scratch");
#endif

    if (!baseline_ok) {
        console_clear();
        printf("BASELINE MEMORY TEST FAILED\n");
        printf("No timing writes attempted.\n");
        console_render();
        free_uncached((void *)buffer);
        wait_for_host_reboot();
    }

    console_clear();
    printf("Testing baseline PI DMA...\n\n");
    printf("CRC + raw completion intervals\n");
    printf("No RI timing writes yet.\n");
    console_render();

    bool baseline_pi_ok = pi_probe_init((uint8_t *)buffer, bytes);
    debugf("T64RDRAM,PI_BASELINE,status=%s\n",
        baseline_pi_ok ? "passed" : "failed");
#if T64_PROBE_ENABLE_RI_ERROR_DIAGNOSTIC
    error_diag_after_pi_raw = log_ri_error_phase("after_pi");
#endif
    if (!baseline_pi_ok) {
        console_clear();
        printf("BASELINE PI DMA TEST FAILED\n");
        printf("No RI timing writes attempted.\n");
        console_render();
        free_uncached((void *)buffer);
        wait_for_host_reboot();
    }

#if T64_PROBE_ENABLE_RI_ERROR_DIAGNOSTIC
    uint32_t final_errors = t64_rdram_ri_error_status();
    bool diagnostic_ok = baseline_ok && baseline_pi_ok && final_errors == 0u;
    uint32_t phase_pack =
        (error_diag_after_clear_raw & 0xFFu) |
        ((error_diag_after_scratch_raw & 0xFFu) << 8) |
        ((error_diag_after_pi_raw & 0xFFu) << 16) |
        ((final_errors & 0xFFu) << 24);
    journal_stage(T64_RDRAM_JOURNAL_DONE, baseline.ri.latency,
        baseline.ri.latency, 0, 0, error_diag_initial_raw, phase_pack);
    debugf("T64RDRAM,RI_ERROR_DIAGNOSTIC,initial_raw=%08" PRIx32
        ",after_clear_raw=%08" PRIx32
        ",after_scratch_raw=%08" PRIx32
        ",after_pi_raw=%08" PRIx32
        ",final_defined=%" PRIu32 ",journal_pack=%08" PRIx32
        ",status=%s\n",
        error_diag_initial_raw, error_diag_after_clear_raw,
        error_diag_after_scratch_raw, error_diag_after_pi_raw,
        final_errors, phase_pack, diagnostic_ok ? "passed" : "failed");
    debugf("T64RDRAM,DONE,status=%s,mode=ri_error_diagnostic\n",
        diagnostic_ok ? "passed" : "failed");

    console_clear();
    printf("RI ERROR DIAGNOSTIC %s\n\n",
        diagnostic_ok ? "PASSED" : "FAILED");
    printf("Initial raw RERROR: %08" PRIx32 "\n", baseline.ri.rerror);
    printf("Final defined bits: %" PRIu32 "\n", final_errors);
    printf("\nNo timing registers were written.\n");
    console_render();
#elif T64_PROBE_ENABLE_RI_LATENCY_SWEEP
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
    wait_for_host_reboot();
}
