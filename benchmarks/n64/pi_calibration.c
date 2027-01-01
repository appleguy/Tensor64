#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>
#include <malloc.h>

#include "hardware_telemetry.h"
#include "pi_calibration.h"
#include "common/t64_pwd0.h"

#define PI_CAL_ASSET "pi_blob.bin"
#define PI_CAL_ASSET_BYTES (4u << 20)
#define PI_CAL_MAX_SAMPLES 2000u
#define PI_CAL_GUARD_BYTES 160u

#ifndef T64_PI_FRONTIER_MIN_PWD
#define T64_PI_FRONTIER_MIN_PWD 0
#endif
#ifndef T64_PI_FRONTIER_MIN_PGS
#define T64_PI_FRONTIER_MIN_PGS 0
#endif
#ifndef T64_PI_FRONTIER_MIN_RLS
#define T64_PI_FRONTIER_MIN_RLS 0
#endif
#ifndef T64_PI_FRONTIER_MIN_IMPROVEMENT_PPM
#define T64_PI_FRONTIER_MIN_IMPROVEMENT_PPM 1000u
#endif
#ifndef T64_PI_WATCHDOG_SELFTEST
#define T64_PI_WATCHDOG_SELFTEST 0
#endif
#ifndef T64_PI_RESEARCH_SCOPE
#define T64_PI_RESEARCH_SCOPE 0
#endif

#define PI_CAL_DRAM_ADDR (*(volatile uint32_t *)0xA4600000u)
#define PI_CAL_CART_ADDR (*(volatile uint32_t *)0xA4600004u)
#define PI_CAL_RD_LEN    (*(volatile uint32_t *)0xA4600008u)
#define PI_CAL_WR_LEN    (*(volatile uint32_t *)0xA460000Cu)
#define PI_CAL_STATUS    (*(volatile uint32_t *)0xA4600010u)
#define PI_DOM1_LAT  (*(volatile uint32_t *)0xA4600014u)
#define PI_DOM1_PWD  (*(volatile uint32_t *)0xA4600018u)
#define PI_DOM1_PGS  (*(volatile uint32_t *)0xA460001Cu)
#define PI_DOM1_RLS  (*(volatile uint32_t *)0xA4600020u)

typedef struct {
    uint32_t lat, pwd, pgs, rls;
    const char *name;
} pi_profile_t;

typedef struct {
    uint32_t issue_pre;
    uint32_t issue_post;
    uint32_t done;
    uint32_t post_dram;
    uint32_t post_cart;
    uint32_t post_rd_len;
    uint32_t post_wr_len;
    uint32_t post_status;
} pi_raw_sample_t;

static uint32_t pi_ticks_min[PI_CAL_MAX_SAMPLES];
static uint32_t pi_ticks_max[PI_CAL_MAX_SAMPLES];
static bool pi_sc64_profile_clean;

/*
 * Independent R4300 timer watchdog for pathological PI states. The one-shot
 * timer is armed only around an issued PI DMA; healthy transfers stop it before
 * it fires, so the watchdog contributes no interrupt inside the measured
 * service window.
 */
#define PI_WATCHDOG_US 1500000
static timer_link_t *pi_watchdog_timer;
static volatile bool pi_watchdog_armed;
static volatile bool pi_watchdog_fired;
static volatile uint32_t pi_watchdog_status;
static volatile uint32_t pi_watchdog_dram;
static volatile uint32_t pi_watchdog_cart;
static volatile uint32_t pi_watchdog_rd_len;
static volatile uint32_t pi_watchdog_wr_len;
static volatile uint32_t pi_watchdog_tick;
static uint32_t pi_watchdog_safe_lat;
static uint32_t pi_watchdog_safe_pwd;
static uint32_t pi_watchdog_safe_pgs;
static uint32_t pi_watchdog_safe_rls;

static void pi_watchdog_callback(int ovfl)
{
    (void)ovfl;
    if (!pi_watchdog_armed)
        return;

    pi_watchdog_status = PI_CAL_STATUS;
    pi_watchdog_dram = PI_CAL_DRAM_ADDR;
    pi_watchdog_cart = PI_CAL_CART_ADDR;
    pi_watchdog_rd_len = PI_CAL_RD_LEN;
    pi_watchdog_wr_len = PI_CAL_WR_LEN;
    pi_watchdog_tick = TICKS_READ();
    pi_watchdog_fired = true;
    pi_watchdog_armed = false;

    /* PI reset + clear interrupt, then restore the boot-safe DOM1 profile. */
    PI_CAL_STATUS = 3u;
    PI_DOM1_LAT = pi_watchdog_safe_lat;
    PI_DOM1_PWD = pi_watchdog_safe_pwd;
    PI_DOM1_PGS = pi_watchdog_safe_pgs;
    PI_DOM1_RLS = pi_watchdog_safe_rls;
}

static bool pi_watchdog_init(const pi_profile_t *safe)
{
    if (!safe)
        return false;
    pi_watchdog_safe_lat = safe->lat;
    pi_watchdog_safe_pwd = safe->pwd;
    pi_watchdog_safe_pgs = safe->pgs;
    pi_watchdog_safe_rls = safe->rls;
    pi_watchdog_armed = false;
    pi_watchdog_fired = false;
    /* timer_init is refcounted; main initialized it before telemetry. */
    timer_init();
    pi_watchdog_timer = new_timer(TIMER_TICKS(PI_WATCHDOG_US),
        TF_DISABLED, pi_watchdog_callback);
    return pi_watchdog_timer != NULL;
}

static void pi_watchdog_arm(void)
{
    if (!pi_watchdog_timer)
        return;
    pi_watchdog_fired = false;
    pi_watchdog_armed = true;
    start_timer(pi_watchdog_timer, TIMER_TICKS(PI_WATCHDOG_US),
        TF_ONE_SHOT, pi_watchdog_callback);
}

static bool pi_watchdog_disarm(void)
{
    bool fired = pi_watchdog_fired;
    if (pi_watchdog_timer && pi_watchdog_armed) {
        pi_watchdog_armed = false;
        stop_timer(pi_watchdog_timer);
    }
    return fired;
}

static void pi_watchdog_report(void)
{
    t64_hwtelemetry_logf(
        "PI_WATCHDOG,fired=1,status=%08" PRIx32 ",dram=%08" PRIx32
        ",cart=%08" PRIx32 ",rd_len=%08" PRIx32 ",wr_len=%08" PRIx32
        ",tick=%" PRIu32 ",safe_lat=%" PRIu32 ",safe_pwd=%" PRIu32
        ",safe_pgs=%" PRIu32 ",safe_rls=%" PRIu32 "\n",
        (uint32_t)pi_watchdog_status, (uint32_t)pi_watchdog_dram,
        (uint32_t)pi_watchdog_cart, (uint32_t)pi_watchdog_rd_len,
        (uint32_t)pi_watchdog_wr_len, (uint32_t)pi_watchdog_tick,
        pi_watchdog_safe_lat, pi_watchdog_safe_pwd,
        pi_watchdog_safe_pgs, pi_watchdog_safe_rls);
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_ERROR, 0x50495744u, 1u,
        (uint32_t)pi_watchdog_status);
    t64_hwtelemetry_flush(false);
    fprintf(stderr,
        "T64LIVE,PI_WATCHDOG,status=%08" PRIx32 ",cart=%08" PRIx32
        ",tick=%" PRIu32 "\n",
        (uint32_t)pi_watchdog_status, (uint32_t)pi_watchdog_cart,
        (uint32_t)pi_watchdog_tick);
    fflush(stderr);
}

static uint32_t pi_crc32(const uint8_t *data, uint32_t size)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (uint32_t bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
    }
    return ~crc;
}

static uint32_t pi_guard_changes(const uint8_t *p, uint32_t count)
{
    uint32_t changed = 0;
    for (uint32_t i = 0; i < count; ++i)
        changed += p[i] != 0xA5u;
    return changed;
}

static uint32_t pi_xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void pi_sort_u32(uint32_t *values, uint32_t count)
{
    for (uint32_t i = 1; i < count; ++i) {
        uint32_t value = values[i];
        uint32_t j = i;
        while (j && values[j - 1] > value) {
            values[j] = values[j - 1];
            --j;
        }
        values[j] = value;
    }
}

static uint32_t pi_percentile(const uint32_t *values, uint32_t count, uint32_t pct)
{
    if (!count) return 0;
    uint32_t index = (uint32_t)(((uint64_t)(count - 1u) * pct + 50u) / 100u);
    return values[index];
}

static bool pi_wait_idle(uint32_t timeout_ticks)
{
    uint32_t start = TICKS_READ();
    while (PI_CAL_STATUS & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > timeout_ticks) {
            PI_CAL_STATUS = 3u;
            for (uint32_t spin = 0; spin < 100000u && (PI_CAL_STATUS & 3u); ++spin) { }
            return (PI_CAL_STATUS & 3u) == 0;
        }
    }
    return true;
}

static bool pi_set_profile(const pi_profile_t *p)
{
    if (!pi_wait_idle((uint32_t)TICKS_PER_SECOND / 10u))
        return false;
    if (p->pwd == 0 && !t64_pwd0_arm()) {
        t64_hwtelemetry_logf("STATUS,pi_set_profile,arm_failed,profile=%s\n", p->name);
        return false;
    }
    PI_DOM1_LAT = p->lat;
    PI_DOM1_PWD = p->pwd;
    PI_DOM1_PGS = p->pgs;
    PI_DOM1_RLS = p->rls;
    return (PI_DOM1_LAT & 0xFFu) == p->lat &&
        (PI_DOM1_PWD & 0xFFu) == p->pwd &&
        (PI_DOM1_PGS & 0x0Fu) == p->pgs &&
        (PI_DOM1_RLS & 0x03u) == p->rls;
}

static bool pi_raw_read(uint8_t *dst, uint32_t cart_addr, uint32_t bytes,
    pi_raw_sample_t *sample)
{
    if (!dst || !bytes || (cart_addr & 1u))
        return false;
    uint32_t timeout = (uint32_t)TICKS_PER_SECOND;
    if (!pi_wait_idle(timeout))
        return false;

    PI_CAL_DRAM_ADDR = (uint32_t)(uintptr_t)dst & 0x1FFFFFFFu;
    PI_CAL_CART_ADDR = cart_addr & 0x1FFFFFFFu;
    pi_watchdog_arm();
    uint32_t pre = TICKS_READ();
    PI_CAL_WR_LEN = bytes - 1u;
    uint32_t post = TICKS_READ();
    while (PI_CAL_STATUS & 3u) {
        if (pi_watchdog_fired)
            break;
        if ((uint32_t)(TICKS_READ() - post) > timeout) {
            PI_CAL_STATUS = 3u;
            (void)pi_watchdog_disarm();
            return false;
        }
    }
    uint32_t done = TICKS_READ();
    if (pi_watchdog_disarm()) {
        pi_watchdog_report();
        return false;
    }

    if (sample) {
        sample->issue_pre = pre;
        sample->issue_post = post;
        sample->done = done;
        sample->post_dram = PI_CAL_DRAM_ADDR;
        sample->post_cart = PI_CAL_CART_ADDR;
        sample->post_rd_len = PI_CAL_RD_LEN;
        sample->post_wr_len = PI_CAL_WR_LEN;
        sample->post_status = PI_CAL_STATUS;
    }
    return true;
}

static uint32_t pi_sample_count(uint32_t bytes, uint32_t stress_level)
{
    if (stress_level >= 2u) {
        if (bytes <= 4096u) return 2000u;
        if (bytes <= 65536u) return 500u;
        return 100u;
    }
    if (stress_level == 1u) {
        if (bytes <= 4096u) return 32u;
        if (bytes <= 65536u) return 16u;
        return 8u;
    }
    if (bytes <= 4096u) return 8u;
    if (bytes <= 65536u) return 5u;
    return 3u;
}

static bool pi_run_size_case(uint8_t *buffer, uint32_t base, uint32_t asset_bytes,
    const pi_profile_t *boot, const pi_profile_t *fast, uint32_t bytes,
    uint32_t stress_level)
{
    uint32_t samples = pi_sample_count(bytes, stress_level);
    if (samples > PI_CAL_MAX_SAMPLES || bytes + PI_CAL_GUARD_BYTES > PI_CAL_ASSET_BYTES + PI_CAL_GUARD_BYTES)
        return false;
    uint32_t span = asset_bytes > bytes ? asset_bytes - bytes : 0u;
    uint32_t src_off = span ? ((bytes * 13u + 0x1234u) % span) : 0u;
    src_off &= ~1u;
    uint8_t *dst = buffer + 16u;
    uint32_t expected_crc = 0;
    bool ok = true;
    uint64_t boot_issue_sum = 0, fast_issue_sum = 0;
    uint32_t boot_guard_changes = 0, fast_guard_changes = 0;
    pi_raw_sample_t last_boot = {0}, last_fast = {0};

    if (!pi_set_profile(boot)) return false;
    for (uint32_t i = 0; i < samples; ++i) {
        memset(buffer, 0xA5, bytes + PI_CAL_GUARD_BYTES);
        pi_raw_sample_t r;
        if (!pi_raw_read(dst, base + src_off, bytes, &r)) { ok = false; break; }
        uint32_t crc = pi_crc32(dst, bytes);
        boot_guard_changes += pi_guard_changes(dst + bytes, 16u);
        if (i == 0) expected_crc = crc;
        else if (crc != expected_crc) ok = false;
        pi_ticks_min[i] = r.done - r.issue_post;
        pi_ticks_max[i] = r.done - r.issue_pre;
        boot_issue_sum += r.issue_post - r.issue_pre;
        last_boot = r;
        if (!ok) break;
    }
    if (!ok) return false;
    pi_sort_u32(pi_ticks_min, samples);
    pi_sort_u32(pi_ticks_max, samples);
    uint32_t boot_min = pi_ticks_min[0];
    uint32_t boot_med = pi_percentile(pi_ticks_max, samples, 50u);
    uint32_t boot_p95 = pi_percentile(pi_ticks_max, samples, 95u);
    uint32_t boot_max = pi_ticks_max[samples - 1u];

    bool fast_ok = pi_set_profile(fast);
    uint32_t fast_crc_failures = 0;
    if (fast_ok) {
        for (uint32_t i = 0; i < samples; ++i) {
            memset(buffer, 0xA5, bytes + PI_CAL_GUARD_BYTES);
            pi_raw_sample_t r;
            if (!pi_raw_read(dst, base + src_off, bytes, &r)) {
                fast_ok = false;
                break;
            }
            uint32_t crc = pi_crc32(dst, bytes);
            fast_guard_changes += pi_guard_changes(dst + bytes, 16u);
            if (crc != expected_crc) ++fast_crc_failures;
            pi_ticks_min[i] = r.done - r.issue_post;
            pi_ticks_max[i] = r.done - r.issue_pre;
            fast_issue_sum += r.issue_post - r.issue_pre;
            last_fast = r;
        }
    }
    uint32_t fast_min = 0, fast_med = 0, fast_p95 = 0, fast_max = 0;
    if (fast_ok) {
        pi_sort_u32(pi_ticks_min, samples);
        pi_sort_u32(pi_ticks_max, samples);
        fast_min = pi_ticks_min[0];
        fast_med = pi_percentile(pi_ticks_max, samples, 50u);
        fast_p95 = pi_percentile(pi_ticks_max, samples, 95u);
        fast_max = pi_ticks_max[samples - 1u];
    }
    bool restored = pi_set_profile(boot);
    bool fast_clean = fast_ok && fast_crc_failures == 0u;
    pi_sc64_profile_clean &= fast_clean;

    t64_hwtelemetry_logf(
        "PI_RAW_SIZE,bytes=%" PRIu32 ",samples=%" PRIu32 ",src_off=%" PRIu32
        ",src_mod_2k=%" PRIu32 ",dst_mod_2k=%" PRIu32 ",crc=%08" PRIx32
        ",boot_min=%" PRIu32 ",boot_median_maxbound=%" PRIu32
        ",boot_p95_maxbound=%" PRIu32 ",boot_max=%" PRIu32
        ",boot_issue_window_sum=%" PRIu64
        ",fast_ok=%u,fast_clean=%u,fast_crc_failures=%" PRIu32
        ",fast_min=%" PRIu32 ",fast_median_maxbound=%" PRIu32
        ",fast_p95_maxbound=%" PRIu32 ",fast_max=%" PRIu32
        ",fast_issue_window_sum=%" PRIu64
        ",boot_guard_changes=%" PRIu32 ",fast_guard_changes=%" PRIu32
        ",boot_post_cart=%08" PRIx32 ",boot_post_dram=%08" PRIx32
        ",fast_post_cart=%08" PRIx32 ",fast_post_dram=%08" PRIx32 "\n",
        bytes, samples, src_off, src_off & 0x7FFu,
        ((uint32_t)(uintptr_t)dst) & 0x7FFu, expected_crc,
        boot_min, boot_med, boot_p95, boot_max, boot_issue_sum,
        (unsigned)fast_ok, (unsigned)fast_clean, fast_crc_failures,
        fast_min, fast_med, fast_p95, fast_max,
        fast_issue_sum, boot_guard_changes, fast_guard_changes,
        last_boot.post_cart, last_boot.post_dram,
        last_fast.post_cart, last_fast.post_dram);
    return restored;
}

static uint32_t pi_pattern_offset(uint32_t pattern, uint32_t index, uint32_t bytes,
    uint32_t asset_bytes, uint32_t *seed)
{
    uint32_t max_off = asset_bytes - bytes;
    if (pattern == 0u) { /* uniform */
        uint32_t slots = max_off / 16u + 1u;
        return (pi_xorshift32(seed) % slots) * 16u;
    }
    if (pattern == 1u) { /* same 2 KiB SDRAM row */
        uint32_t row = (0x40000u / 2048u) * 2048u;
        uint32_t room = 2048u > bytes ? 2048u - bytes : 0u;
        return row + ((index * 64u) % (room + 1u) & ~15u);
    }
    if (pattern == 2u) { /* nearby 64 KiB window */
        uint32_t window = 0x60000u;
        uint32_t room = 65536u - bytes;
        return window + ((pi_xorshift32(seed) % (room / 16u + 1u)) * 16u);
    }
    /* forced 2 KiB row hopping */
    uint32_t rows = (max_off / 2048u) + 1u;
    uint32_t row = (index * 131u + 17u) % rows;
    return row * 2048u;
}

static bool pi_run_pattern_case(uint8_t *buffer, uint32_t base, uint32_t asset_bytes,
    const pi_profile_t *boot, const pi_profile_t *fast, uint32_t pattern,
    uint32_t bytes, uint32_t requests)
{
    if (bytes > 2048u && pattern == 1u) return true;
    if (requests > PI_CAL_MAX_SAMPLES) requests = PI_CAL_MAX_SAMPLES;
    uint8_t *dst = buffer + 16u;
    uint32_t seed0 = 0x4E363452u ^ bytes ^ (pattern * 0x9E3779B9u);
    uint32_t seed = seed0;
    uint32_t sig_boot = 2166136261u, sig_fast = 2166136261u;
    uint64_t boot_min_sum = 0, boot_max_sum = 0, fast_min_sum = 0, fast_max_sum = 0;
    uint32_t first = TICKS_READ();

    if (!pi_set_profile(boot)) return false;
    for (uint32_t i = 0; i < requests; ++i) {
        uint32_t off = pi_pattern_offset(pattern, i, bytes, asset_bytes, &seed);
        pi_raw_sample_t r;
        if (!pi_raw_read(dst, base + off, bytes, &r)) return false;
        uint32_t crc = pi_crc32(dst, bytes);
        sig_boot = (sig_boot ^ crc ^ off) * 16777619u;
        boot_min_sum += r.done - r.issue_post;
        boot_max_sum += r.done - r.issue_pre;
    }
    uint32_t boot_wall = TICKS_READ() - first;

    bool fast_ok = pi_set_profile(fast);
    seed = seed0;
    first = TICKS_READ();
    if (fast_ok) {
        for (uint32_t i = 0; i < requests; ++i) {
            uint32_t off = pi_pattern_offset(pattern, i, bytes, asset_bytes, &seed);
            pi_raw_sample_t r;
            if (!pi_raw_read(dst, base + off, bytes, &r)) {
                fast_ok = false;
                break;
            }
            uint32_t crc = pi_crc32(dst, bytes);
            sig_fast = (sig_fast ^ crc ^ off) * 16777619u;
            fast_min_sum += r.done - r.issue_post;
            fast_max_sum += r.done - r.issue_pre;
        }
    }
    uint32_t fast_wall = TICKS_READ() - first;
    bool restored = pi_set_profile(boot);

    static const char *names[] = {"uniform", "same_2k_row", "nearby_64k", "forced_row_hop"};
    bool match = fast_ok && sig_boot == sig_fast;
    pi_sc64_profile_clean &= match;
    t64_hwtelemetry_logf(
        "PI_RAW_PATTERN,pattern=%s,bytes=%" PRIu32 ",requests=%" PRIu32
        ",seed=%08" PRIx32 ",boot_service_min_sum=%" PRIu64
        ",boot_service_max_sum=%" PRIu64 ",boot_wall=%" PRIu32
        ",fast_ok=%u,fast_service_min_sum=%" PRIu64
        ",fast_service_max_sum=%" PRIu64 ",fast_wall=%" PRIu32
        ",signature_boot=%08" PRIx32 ",signature_fast=%08" PRIx32
        ",match=%u\n",
        names[pattern], bytes, requests, seed0, boot_min_sum, boot_max_sum, boot_wall,
        (unsigned)fast_ok, fast_min_sum, fast_max_sum, fast_wall,
        sig_boot, sig_fast, (unsigned)match);
    return restored;
}

static bool pi_run_alignment_sweep(uint8_t *buffer, uint32_t base,
    const pi_profile_t *boot, const pi_profile_t *fast)
{
    enum { ALIGN_COUNT = 64 };
    const uint32_t bytes = 256u;
    uint32_t boot_ticks[ALIGN_COUNT] = {0};
    uint32_t fast_ticks[ALIGN_COUNT] = {0};
    uint32_t mismatch_lo = 0, mismatch_hi = 0;
    uint32_t boot_fail_lo = 0, boot_fail_hi = 0;
    uint32_t fast_fail_lo = 0, fast_fail_hi = 0;
    bool sweep_completed = true;

    for (uint32_t index = 0; index < ALIGN_COUNT; ++index) {
        uint32_t dst_off = index * 2u;
        /* Hold the cartridge source alignment fixed so this isolates RDRAM
         * destination alignment rather than confounding both sides. */
        uint32_t src_off = 0x400u;
        uint8_t *dst = buffer + dst_off;
        uint32_t boot_crc = 0, fast_crc = 0;
        pi_raw_sample_t a = {0}, b = {0};

        if (!pi_set_profile(boot)) {
            sweep_completed = false;
            break;
        }
        if (!pi_raw_read(dst, base + src_off, bytes, &a)) {
            if (index < 32u) boot_fail_lo |= 1u << index;
            else boot_fail_hi |= 1u << (index - 32u);
            (void)pi_set_profile(boot);
            continue;
        }
        boot_crc = pi_crc32(dst, bytes);
        boot_ticks[index] = a.done - a.issue_pre;

        bool fast_ok = pi_set_profile(fast) &&
            pi_raw_read(dst, base + src_off, bytes, &b);
        if (fast_ok) {
            fast_crc = pi_crc32(dst, bytes);
            fast_ticks[index] = b.done - b.issue_pre;
        } else {
            if (index < 32u) fast_fail_lo |= 1u << index;
            else fast_fail_hi |= 1u << (index - 32u);
        }
        bool match = fast_ok && boot_crc == fast_crc;
        if (!match) {
            if (index < 32u) mismatch_lo |= 1u << index;
            else mismatch_hi |= 1u << (index - 32u);
        }
        (void)pi_set_profile(boot);
    }

    t64_hwtelemetry_logf(
        "PI_RAW_ALIGN_SUMMARY,bytes=%u,count=%u,dst_start=0,dst_step=2,"
        "src_off=1024,mismatch_lo=%08" PRIx32
        ",mismatch_hi=%08" PRIx32 ",boot_fail_lo=%08" PRIx32
        ",boot_fail_hi=%08" PRIx32 ",fast_fail_lo=%08" PRIx32
        ",fast_fail_hi=%08" PRIx32 "\n",
        (unsigned)bytes, (unsigned)ALIGN_COUNT,
        mismatch_lo, mismatch_hi, boot_fail_lo, boot_fail_hi,
        fast_fail_lo, fast_fail_hi);

    for (uint32_t chunk = 0; chunk < 4u; ++chunk) {
        uint32_t first = chunk * 16u;
        t64_hwtelemetry_logf(
            "PI_RAW_ALIGN_SERIES,profile=boot,first_index=%" PRIu32
            ",ticks=%" PRIu32 ";%" PRIu32 ";%" PRIu32 ";%" PRIu32
            ";%" PRIu32 ";%" PRIu32 ";%" PRIu32 ";%" PRIu32
            ";%" PRIu32 ";%" PRIu32 ";%" PRIu32 ";%" PRIu32
            ";%" PRIu32 ";%" PRIu32 ";%" PRIu32 ";%" PRIu32 "\n",
            first,
            boot_ticks[first+0], boot_ticks[first+1], boot_ticks[first+2], boot_ticks[first+3],
            boot_ticks[first+4], boot_ticks[first+5], boot_ticks[first+6], boot_ticks[first+7],
            boot_ticks[first+8], boot_ticks[first+9], boot_ticks[first+10], boot_ticks[first+11],
            boot_ticks[first+12], boot_ticks[first+13], boot_ticks[first+14], boot_ticks[first+15]);
        t64_hwtelemetry_logf(
            "PI_RAW_ALIGN_SERIES,profile=sc64,first_index=%" PRIu32
            ",ticks=%" PRIu32 ";%" PRIu32 ";%" PRIu32 ";%" PRIu32
            ";%" PRIu32 ";%" PRIu32 ";%" PRIu32 ";%" PRIu32
            ";%" PRIu32 ";%" PRIu32 ";%" PRIu32 ";%" PRIu32
            ";%" PRIu32 ";%" PRIu32 ";%" PRIu32 ";%" PRIu32 "\n",
            first,
            fast_ticks[first+0], fast_ticks[first+1], fast_ticks[first+2], fast_ticks[first+3],
            fast_ticks[first+4], fast_ticks[first+5], fast_ticks[first+6], fast_ticks[first+7],
            fast_ticks[first+8], fast_ticks[first+9], fast_ticks[first+10], fast_ticks[first+11],
            fast_ticks[first+12], fast_ticks[first+13], fast_ticks[first+14], fast_ticks[first+15]);
    }
    if (mismatch_lo || mismatch_hi || fast_fail_lo || fast_fail_hi)
        pi_sc64_profile_clean = false;
    return sweep_completed && pi_set_profile(boot);
}

static bool pi_run_overfetch(uint8_t *buffer, uint32_t base,
    const pi_profile_t *boot, const pi_profile_t *fast)
{
    static const uint32_t gaps[] = {0u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u};
    const uint32_t useful = 256u;
    bool all_ok = true;
    for (uint32_t gi = 0; gi < sizeof(gaps) / sizeof(gaps[0]); ++gi) {
        uint32_t gap = gaps[gi];
        uint32_t off = 0x20000u + gi * 4096u;
        uint32_t span = useful * 2u + gap;
        uint32_t boot_two = 0, boot_one = 0, fast_two = 0, fast_one = 0;
        uint32_t boot_sig_two = 0, boot_sig_one = 0, fast_sig_two = 0, fast_sig_one = 0;

        const pi_profile_t *profiles[2] = {boot, fast};
        uint32_t *two_ticks[2] = {&boot_two, &fast_two};
        uint32_t *one_ticks[2] = {&boot_one, &fast_one};
        uint32_t *two_sig[2] = {&boot_sig_two, &fast_sig_two};
        uint32_t *one_sig[2] = {&boot_sig_one, &fast_sig_one};
        bool profile_ok[2] = {true, true};

        for (uint32_t pi = 0; pi < 2u; ++pi) {
            profile_ok[pi] = pi_set_profile(profiles[pi]);
            if (!profile_ok[pi]) continue;
            pi_raw_sample_t a, b, one;
            uint32_t t0 = TICKS_READ();
            profile_ok[pi] &= pi_raw_read(buffer, base + off, useful, &a);
            profile_ok[pi] &= pi_raw_read(buffer + useful, base + off + useful + gap, useful, &b);
            *two_ticks[pi] = TICKS_READ() - t0;
            *two_sig[pi] = pi_crc32(buffer, useful) ^
                (pi_crc32(buffer + useful, useful) * 16777619u);

            t0 = TICKS_READ();
            profile_ok[pi] &= pi_raw_read(buffer, base + off, span, &one);
            *one_ticks[pi] = TICKS_READ() - t0;
            *one_sig[pi] = pi_crc32(buffer, useful) ^
                (pi_crc32(buffer + useful + gap, useful) * 16777619u);
        }
        (void)pi_set_profile(boot);
        bool boot_match = profile_ok[0] && boot_sig_two == boot_sig_one;
        bool fast_match = profile_ok[1] && fast_sig_two == fast_sig_one &&
            boot_sig_two == fast_sig_two;
        bool match = boot_match && fast_match;
        all_ok &= boot_match;
        pi_sc64_profile_clean &= fast_match;
        t64_hwtelemetry_logf(
            "PI_OVERFETCH,useful_each=%u,gap=%" PRIu32 ",one_dma_bytes=%" PRIu32
            ",boot_two_ticks=%" PRIu32 ",boot_one_ticks=%" PRIu32
            ",fast_two_ticks=%" PRIu32 ",fast_one_ticks=%" PRIu32
            ",boot_signature=%08" PRIx32 ",fast_signature=%08" PRIx32
            ",boot_match=%u,fast_match=%u,match=%u\n",
            (unsigned)useful, gap, span, boot_two, boot_one, fast_two, fast_one,
            boot_sig_two, fast_sig_two, (unsigned)boot_match,
            (unsigned)fast_match, (unsigned)match);
    }
    return all_ok;
}

static bool pi_run_poststate(uint8_t *buffer, uint32_t base,
    const pi_profile_t *boot, const pi_profile_t *fast)
{
    bool all_ok = true;
    const pi_profile_t *profiles[2] = {boot, fast};
    for (uint32_t pi = 0; pi < 2u; ++pi) {
        if (!pi_set_profile(profiles[pi])) {
            all_ok = false;
            continue;
        }
        memset(buffer, 0xA5, 1024u);
        pi_raw_sample_t first;
        bool first_ok = pi_raw_read(buffer, base + 0x30000u, 383u, &first);
        uint32_t follow_pre = 0, follow_post = 0, follow_done = 0;
        bool follow_ok = first_ok && pi_wait_idle((uint32_t)TICKS_PER_SECOND / 10u);
        if (follow_ok) {
            follow_pre = TICKS_READ();
            PI_CAL_WR_LEN = 15u;
            follow_post = TICKS_READ();
            while (PI_CAL_STATUS & 3u) { }
            follow_done = TICKS_READ();
        }
        uint32_t sig = pi_crc32(buffer, 512u);
        t64_hwtelemetry_logf(
            "PI_POSTSTATE,profile=%s,first_ok=%u,first_bytes=383"
            ",post_dram=%08" PRIx32 ",post_cart=%08" PRIx32
            ",post_rd_len=%08" PRIx32 ",post_wr_len=%08" PRIx32
            ",post_status=%08" PRIx32 ",follow_ok=%u,follow_min=%" PRIu32
            ",follow_max=%" PRIu32 ",signature=%08" PRIx32 "\n",
            profiles[pi]->name, (unsigned)first_ok, first.post_dram, first.post_cart,
            first.post_rd_len, first.post_wr_len, first.post_status,
            (unsigned)follow_ok, follow_ok ? follow_done - follow_post : 0u,
            follow_ok ? follow_done - follow_pre : 0u, sig);
        all_ok &= first_ok && follow_ok;
    }
    (void)pi_set_profile(boot);
    return all_ok;
}


enum {
    PI_FRONTIER_FAIL_NONE = 0,
    PI_FRONTIER_FAIL_SET = 1,
    PI_FRONTIER_FAIL_DMA = 2,
    PI_FRONTIER_FAIL_CRC = 3,
    PI_FRONTIER_FAIL_GUARD = 4,
    PI_FRONTIER_FAIL_RESTORE = 5,
};

typedef struct {
    bool clean;
    uint32_t failure;
    uint32_t failed_case;
    uint32_t expected_crc;
    uint32_t observed_crc;
    uint64_t bytes;
    uint64_t service_min_ticks;
    uint64_t service_max_ticks;
    uint64_t issue_ticks;
} pi_frontier_result_t;

#define PI_FRONTIER_CASES 12u

static const uint32_t pi_frontier_sizes[PI_FRONTIER_CASES] = {
    32u, 64u, 128u, 256u, 512u, 1024u,
    2048u, 4096u, 16384u, 65536u, 262144u, 1048576u,
};

static const uint32_t pi_frontier_offsets[PI_FRONTIER_CASES] = {
    0x000000u, 0x0007E0u, 0x000800u, 0x000FF0u,
    0x012340u, 0x01F800u, 0x020000u, 0x03F800u,
    0x060000u, 0x0FF800u, 0x180000u, 0x280000u,
};

static uint32_t pi_frontier_reference_crc[PI_FRONTIER_CASES];

enum {
    PI_FRONTIER_SOURCE_FIXED = 0,
    PI_FRONTIER_SOURCE_CROSS_8 = 1,
    PI_FRONTIER_SOURCE_CROSS_HALF = 2,
};

enum {
    PI_FRONTIER_DEST_FIXED = 0,
    PI_FRONTIER_DEST_CROSS_8 = 1,
};

typedef struct {
    const char *name;
    uint32_t bytes;
    uint32_t source_mode;
    uint32_t destination_mode;
} pi_frontier_constraint_t;

static const pi_frontier_constraint_t pi_frontier_constraints[] = {
    {"dst_cross8_64", 64u, PI_FRONTIER_SOURCE_FIXED, PI_FRONTIER_DEST_CROSS_8},
    {"dst_cross8_1024", 1024u, PI_FRONTIER_SOURCE_FIXED, PI_FRONTIER_DEST_CROSS_8},
    {"src_cross8_64", 64u, PI_FRONTIER_SOURCE_CROSS_8, PI_FRONTIER_DEST_FIXED},
    {"src_half_1024", 1024u, PI_FRONTIER_SOURCE_CROSS_HALF, PI_FRONTIER_DEST_FIXED},
};

#define PI_FRONTIER_CONSTRAINT_CASES     ((uint32_t)(sizeof(pi_frontier_constraints) / sizeof(pi_frontier_constraints[0])))

static uint32_t pi_frontier_constraint_crc[PI_FRONTIER_CONSTRAINT_CASES];

static uint32_t pi_frontier_constraint_source_offset(uint32_t base,
    uint32_t bytes, uint32_t mode)
{
    const uint32_t anchor = 0x10000u;
    uint32_t boundary = anchor +
        ((0x800u - ((base + anchor) & 0x7FFu)) & 0x7FFu);
    switch (mode) {
    case PI_FRONTIER_SOURCE_CROSS_8:
        return boundary - bytes + 8u;
    case PI_FRONTIER_SOURCE_CROSS_HALF:
        return boundary - bytes / 2u;
    case PI_FRONTIER_SOURCE_FIXED:
    default:
        return boundary + 0x100u;
    }
}

static uint8_t *pi_frontier_constraint_destination(uint8_t *buffer,
    uint32_t bytes, uint32_t mode)
{
    uintptr_t boundary =
        ((uintptr_t)(buffer + 0x2000u) + 0x7FFu) & ~(uintptr_t)0x7FFu;
    if (mode == PI_FRONTIER_DEST_CROSS_8)
        return (uint8_t *)(boundary - bytes + 8u);
    return (uint8_t *)(boundary + 0x100u);
}

static bool pi_frontier_reference_constraints(uint8_t *buffer, uint32_t base)
{
    for (uint32_t i = 0; i < PI_FRONTIER_CONSTRAINT_CASES; ++i) {
        const pi_frontier_constraint_t *c = &pi_frontier_constraints[i];
        uint32_t off = pi_frontier_constraint_source_offset(
            base, c->bytes, c->source_mode);
        uint8_t *dst = pi_frontier_constraint_destination(
            buffer, c->bytes, c->destination_mode);
        if (off + c->bytes > PI_CAL_ASSET_BYTES)
            return false;

        memset(dst - 16u, 0xA5, c->bytes + 32u);
        pi_raw_sample_t sample = {0};
        if (!pi_raw_read(dst, base + off, c->bytes, &sample))
            return false;
        if (pi_guard_changes(dst - 16u, 16u) ||
            pi_guard_changes(dst + c->bytes, 16u))
            return false;
        pi_frontier_constraint_crc[i] = pi_crc32(dst, c->bytes);
    }

    t64_hwtelemetry_logf(
        "PI_FRONTIER_CONSTRAINT_REFERENCE,status=passed,cases=%" PRIu32 "\n",
        PI_FRONTIER_CONSTRAINT_CASES);
    return true;
}

static bool pi_frontier_candidate_constraints(uint8_t *buffer, uint32_t base,
    uint32_t candidate_index, pi_frontier_result_t *result)
{
    for (uint32_t i = 0; i < PI_FRONTIER_CONSTRAINT_CASES; ++i) {
        const pi_frontier_constraint_t *c = &pi_frontier_constraints[i];
        uint32_t off = pi_frontier_constraint_source_offset(
            base, c->bytes, c->source_mode);
        uint8_t *dst = pi_frontier_constraint_destination(
            buffer, c->bytes, c->destination_mode);

        memset(dst - 16u, 0xA5, c->bytes + 32u);
        pi_raw_sample_t sample = {0};
        bool dma_ok = pi_raw_read(dst, base + off, c->bytes, &sample);
        uint32_t observed_crc = dma_ok ? pi_crc32(dst, c->bytes) : 0u;
        uint32_t pre_guard = pi_guard_changes(dst - 16u, 16u);
        uint32_t post_guard = pi_guard_changes(dst + c->bytes, 16u);
        bool clean = dma_ok &&
            observed_crc == pi_frontier_constraint_crc[i] &&
            pre_guard == 0u && post_guard == 0u;

        if (!clean) {
            t64_hwtelemetry_logf(
                "PI_FRONTIER_CONSTRAINT_FAIL,candidate=%" PRIu32
                ",case=%" PRIu32 ",name=%s,bytes=%" PRIu32
                ",source_off=%" PRIu32 ",source_mod_2k=%" PRIu32
                ",dst_mod_2k=%" PRIu32 ",dma_ok=%u"
                ",expected_crc=%08" PRIx32 ",observed_crc=%08" PRIx32
                ",pre_guard_changes=%" PRIu32
                ",post_guard_changes=%" PRIu32
                ",raw_start_counter=%" PRIu32
                ",raw_issue_counter=%" PRIu32
                ",raw_end_counter=%" PRIu32 "\n",
                candidate_index, i, c->name, c->bytes, off,
                (base + off) & 0x7FFu,
                (uint32_t)((uintptr_t)dst & 0x7FFu),
                (unsigned)dma_ok,
                pi_frontier_constraint_crc[i], observed_crc,
                pre_guard, post_guard,
                sample.issue_pre, sample.issue_post, sample.done);
            result->failed_case = PI_FRONTIER_CASES + i;
            result->expected_crc = pi_frontier_constraint_crc[i];
            result->observed_crc = observed_crc;
            if (!dma_ok)
                result->failure = PI_FRONTIER_FAIL_DMA;
            else if (observed_crc != pi_frontier_constraint_crc[i])
                result->failure = PI_FRONTIER_FAIL_CRC;
            else
                result->failure = PI_FRONTIER_FAIL_GUARD;
            return false;
        }
    }
    return true;
}

static uint32_t pi_frontier_pack_profile(const pi_profile_t *p)
{
    return ((p->lat & 0xFFu) << 24) |
        ((p->pwd & 0xFFu) << 16) |
        ((p->pgs & 0xFFu) << 8) |
        (p->rls & 0xFFu);
}

static uint32_t pi_frontier_rate_milli_mb_s(uint64_t bytes, uint64_t ticks)
{
    if (!ticks) return 0;
    return (uint32_t)((bytes * (uint64_t)TICKS_PER_SECOND) / ticks / 1000u);
}

static bool pi_frontier_reference(uint8_t *buffer, uint32_t base,
    const pi_profile_t *boot)
{
    uint8_t *dst = buffer + 64u;
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 0u, PI_FRONTIER_CASES,
        pi_frontier_pack_profile(boot));
    if (!pi_set_profile(boot)) {
        t64_hwtelemetry_logf("PI_FRONTIER_REFERENCE_FAIL,reason=set_boot,case=0\n");
        return false;
    }

    for (uint32_t i = 0; i < PI_FRONTIER_CASES; ++i) {
        uint32_t bytes = pi_frontier_sizes[i];
        uint32_t off = pi_frontier_offsets[i];
        if (off + bytes > PI_CAL_ASSET_BYTES) {
            t64_hwtelemetry_logf(
                "PI_FRONTIER_REFERENCE_FAIL,reason=range,case=%" PRIu32
                ",bytes=%" PRIu32 ",off=%" PRIu32 "\n", i, bytes, off);
            return false;
        }

        uint32_t reference = 0;
        for (uint32_t rep = 0; rep < 2u; ++rep) {
            memset(dst, 0xA5, bytes + 32u);
            pi_raw_sample_t r = {0};
            if (!pi_raw_read(dst, base + off, bytes, &r)) {
                t64_hwtelemetry_logf(
                    "PI_FRONTIER_REFERENCE_FAIL,reason=dma,case=%" PRIu32
                    ",rep=%" PRIu32 ",bytes=%" PRIu32 ",off=%" PRIu32 "\n",
                    i, rep, bytes, off);
                return false;
            }
            uint32_t crc = pi_crc32(dst, bytes);
            uint32_t guards = pi_guard_changes(dst + bytes, 16u);
            if (guards) {
                t64_hwtelemetry_logf(
                    "PI_FRONTIER_REFERENCE_FAIL,reason=guard,case=%" PRIu32
                    ",rep=%" PRIu32 ",bytes=%" PRIu32 ",guards=%" PRIu32 "\n",
                    i, rep, bytes, guards);
                return false;
            }
            if (rep == 0) {
                reference = crc;
            } else if (crc != reference) {
                t64_hwtelemetry_logf(
                    "PI_FRONTIER_REFERENCE_FAIL,reason=crc,case=%" PRIu32
                    ",bytes=%" PRIu32 ",expected=%08" PRIx32
                    ",observed=%08" PRIx32 "\n",
                    i, bytes, reference, crc);
                return false;
            }
        }
        pi_frontier_reference_crc[i] = reference;
    }
    if (!pi_frontier_reference_constraints(buffer, base)) {
        t64_hwtelemetry_logf(
            "PI_FRONTIER_REFERENCE_FAIL,reason=research_constraints\n");
        return false;
    }
    bool restored = pi_set_profile(boot);
    t64_hwtelemetry_logf("PI_FRONTIER_REFERENCE,status=%s,cases=%u\n",
        restored ? "passed" : "restore_failed", (unsigned)PI_FRONTIER_CASES);
    if (restored)
        t64_hwtelemetry_flush(false);
    return restored;
}

static bool pi_frontier_candidate(uint8_t *buffer, uint32_t base,
    const pi_profile_t *boot, const pi_profile_t *candidate,
    uint32_t candidate_index, const char *axis,
    pi_frontier_result_t *result)
{
    memset(result, 0, sizeof(*result));
    result->clean = false;
    result->failed_case = UINT32_MAX;

    /* The sidecar survives even if the candidate wedges the CPU/PI before the
     * main telemetry buffer can be flushed. Always write it at conservative
     * timing before switching to the risky profile. */
    if (!pi_set_profile(boot)) {
        result->failure = PI_FRONTIER_FAIL_RESTORE;
        return false;
    }
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, candidate_index, 0u,
        pi_frontier_pack_profile(candidate));

    if (!pi_set_profile(candidate)) {
        result->failure = PI_FRONTIER_FAIL_SET;
    } else {
        uint8_t *dst = buffer + 64u;
        for (uint32_t i = 0; i < PI_FRONTIER_CASES; ++i) {
            uint32_t bytes = pi_frontier_sizes[i];
            uint32_t off = pi_frontier_offsets[i];
            memset(dst, 0xA5, bytes + 32u);
            pi_raw_sample_t r = {0};
            if (!pi_raw_read(dst, base + off, bytes, &r)) {
                result->failure = PI_FRONTIER_FAIL_DMA;
                result->failed_case = i;
                break;
            }

            result->bytes += bytes;
            result->service_min_ticks += (uint32_t)(r.done - r.issue_post);
            result->service_max_ticks += (uint32_t)(r.done - r.issue_pre);
            result->issue_ticks += (uint32_t)(r.issue_post - r.issue_pre);

            uint32_t crc = pi_crc32(dst, bytes);
            if (crc != pi_frontier_reference_crc[i]) {
                result->failure = PI_FRONTIER_FAIL_CRC;
                result->failed_case = i;
                result->expected_crc = pi_frontier_reference_crc[i];
                result->observed_crc = crc;
                break;
            }
            uint32_t guards = pi_guard_changes(dst + bytes, 16u);
            if (guards) {
                result->failure = PI_FRONTIER_FAIL_GUARD;
                result->failed_case = i;
                result->observed_crc = guards;
                break;
            }
        }
        if (result->failure == PI_FRONTIER_FAIL_NONE) {
            if (pi_frontier_candidate_constraints(
                    buffer, base, candidate_index, result))
                result->clean = true;
        }
    }

    bool restored = pi_set_profile(boot);
    if (!restored) {
        result->clean = false;
        result->failure = PI_FRONTIER_FAIL_RESTORE;
    }

    t64_hwtelemetry_logf(
        "PI_FRONTIER,index=%" PRIu32 ",axis=%s,lat=%" PRIu32
        ",pwd=%" PRIu32 ",pgs=%" PRIu32 ",rls=%" PRIu32
        ",clean=%u,failure=%" PRIu32 ",failed_case=%" PRIu32
        ",bytes=%" PRIu64 ",service_min_ticks=%" PRIu64
        ",service_max_ticks=%" PRIu64 ",issue_ticks=%" PRIu64
        ",rate_maxbound_milli_MB_s=%" PRIu32
        ",constraint_cases=%" PRIu32
        ",expected_crc=%08" PRIx32 ",observed_crc=%08" PRIx32 "\n",
        candidate_index, axis, candidate->lat, candidate->pwd,
        candidate->pgs, candidate->rls, (unsigned)result->clean,
        result->failure, result->failed_case, result->bytes,
        result->service_min_ticks, result->service_max_ticks,
        result->issue_ticks,
        pi_frontier_rate_milli_mb_s(result->bytes, result->service_max_ticks),
        PI_FRONTIER_CONSTRAINT_CASES,
        result->expected_crc, result->observed_crc);
    if (restored)
        t64_hwtelemetry_flush(false);
    return restored;
}


enum {
    PI_BURN_FAIL_NONE = 0,
    PI_BURN_FAIL_SET = 1,
    PI_BURN_FAIL_LONG_DMA = 2,
    PI_BURN_FAIL_LONG_CRC = 3,
    PI_BURN_FAIL_LONG_GUARD = 4,
    PI_BURN_FAIL_RANDOM_SAFE_DMA = 5,
    PI_BURN_FAIL_RANDOM_SET = 6,
    PI_BURN_FAIL_RANDOM_DMA = 7,
    PI_BURN_FAIL_RANDOM_CRC = 8,
    PI_BURN_FAIL_RANDOM_GUARD = 9,
    PI_BURN_FAIL_RESTORE = 10,
};


static bool pi_frontier_transition_heartbeat(uint8_t *buffer, uint32_t base,
    const pi_profile_t *boot, const pi_profile_t *from,
    const pi_profile_t *to, uint32_t path_id, uint32_t step_id)
{
    static const uint32_t sizes[] = {64u, 4096u, 65536u};
    static const uint32_t offs[] = {0x200u, 0x7F0u, 0x1F800u};
    uint32_t expected[3];
    uint8_t *dst = buffer + 64u;
    bool clean = true;

    /* Journal the exact edge before touching the aggressive profiles. */
    if (!pi_set_profile(boot))
        return false;
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, path_id, step_id,
        pi_frontier_pack_profile(to));

    for (uint32_t i = 0; i < 3u; ++i) {
        memset(dst, 0xA5, sizes[i] + 32u);
        pi_raw_sample_t r = {0};
        if (!pi_raw_read(dst, base + offs[i], sizes[i], &r))
            return false;
        expected[i] = pi_crc32(dst, sizes[i]);
    }

    /* Recreate the immediately preceding state, then make the single-register
     * transition under test without a conservative-profile detour. */
    if (!pi_set_profile(from))
        clean = false;
    if (clean) {
        memset(dst, 0xA5, 4096u + 32u);
        pi_raw_sample_t before = {0};
        if (!pi_raw_read(dst, base + offs[1], 4096u, &before) ||
            pi_crc32(dst, 4096u) != expected[1])
            clean = false;
    }
    if (clean && !pi_set_profile(to))
        clean = false;

    for (uint32_t i = 0; clean && i < 3u; ++i) {
        memset(dst, 0xA5, sizes[i] + 32u);
        pi_raw_sample_t r = {0};
        if (!pi_raw_read(dst, base + offs[i], sizes[i], &r)) {
            clean = false;
            break;
        }
        if (pi_crc32(dst, sizes[i]) != expected[i] ||
            pi_guard_changes(dst + sizes[i], 16u)) {
            clean = false;
            break;
        }
    }

    bool restored = pi_set_profile(boot);
    t64_hwtelemetry_logf(
        "PI_FRONTIER_HEARTBEAT,path=%" PRIu32 ",step=%" PRIu32
        ",from_lat=%" PRIu32 ",from_pwd=%" PRIu32
        ",from_pgs=%" PRIu32 ",from_rls=%" PRIu32
        ",lat=%" PRIu32 ",pwd=%" PRIu32 ",pgs=%" PRIu32 ",rls=%" PRIu32
        ",clean=%u\n",
        path_id, step_id, from->lat, from->pwd, from->pgs, from->rls,
        to->lat, to->pwd, to->pgs, to->rls,
        (unsigned)(clean && restored));
    if (restored)
        t64_hwtelemetry_flush(false);
    return clean && restored;
}

static bool pi_frontier_walk_to(uint8_t *buffer, uint32_t base,
    const pi_profile_t *boot, const pi_profile_t *start,
    const pi_profile_t *target, uint32_t path_id)
{
    pi_profile_t cur = *start;
    uint32_t step = 0u;

#define WALK_FIELD(field) do { \
    while (cur.field != target->field) { \
        pi_profile_t next = cur; \
        if (next.field < target->field) ++next.field; else --next.field; \
        if (!pi_frontier_transition_heartbeat(buffer, base, boot, &cur, &next, \
                path_id, ++step)) \
            return false; \
        cur = next; \
    } \
} while (0)

    /* Alternate order to expose history dependence while keeping every edge
     * a true one-register transition from the immediately preceding state. */
    if (path_id & 1u) {
        WALK_FIELD(pwd);
        WALK_FIELD(rls);
        WALK_FIELD(lat);
        WALK_FIELD(pgs);
    } else {
        WALK_FIELD(lat);
        WALK_FIELD(rls);
        WALK_FIELD(pwd);
        WALK_FIELD(pgs);
    }
#undef WALK_FIELD
    return true;
}

static bool pi_frontier_burnin(uint8_t *buffer, uint32_t base,
    const pi_profile_t *boot, const pi_profile_t *candidate,
    uint32_t stress_level, uint32_t path_id)
{
    uint8_t *dst = buffer + 64u;
    uint32_t long_repeats = stress_level >= 4u ? 256u : 64u;
    uint32_t random_requests = stress_level >= 4u ? 2000u : 512u;
    uint32_t long_bytes = 1u << 20;
    uint32_t long_off = 0x200000u;
    uint32_t reference_crc = 0;
    uint64_t service_max_ticks = 0;
    uint64_t total_bytes = 0;
    uint32_t fail_reason = PI_BURN_FAIL_NONE;
    uint32_t fail_index = UINT32_MAX;
    bool clean = true;

    if (!pi_set_profile(boot))
        return false;
    memset(dst, 0xA5, long_bytes + 32u);
    pi_raw_sample_t ref = {0};
    if (!pi_raw_read(dst, base + long_off, long_bytes, &ref))
        return false;
    reference_crc = pi_crc32(dst, long_bytes);
    if (pi_guard_changes(dst + long_bytes, 16u))
        return false;

    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, path_id, 0xFFFFFFFEu,
        pi_frontier_pack_profile(candidate));

    if (!pi_set_profile(candidate)) {
        clean = false;
        fail_reason = PI_BURN_FAIL_SET;
    }

    for (uint32_t i = 0; clean && i < long_repeats; ++i) {
        t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, path_id, i,
            pi_frontier_pack_profile(candidate));
        memset(dst, 0xA5, long_bytes + 32u);
        pi_raw_sample_t r = {0};
        if (!pi_raw_read(dst, base + long_off, long_bytes, &r)) {
            clean = false; fail_reason = PI_BURN_FAIL_LONG_DMA; fail_index = i; break;
        }
        uint32_t crc = pi_crc32(dst, long_bytes);
        if (crc != reference_crc) {
            clean = false; fail_reason = PI_BURN_FAIL_LONG_CRC; fail_index = i; break;
        }
        if (pi_guard_changes(dst + long_bytes, 16u)) {
            clean = false; fail_reason = PI_BURN_FAIL_LONG_GUARD; fail_index = i; break;
        }
        service_max_ticks += (uint32_t)(r.done - r.issue_pre);
        total_bytes += long_bytes;
    }

    static const uint32_t random_sizes[] = {
        32u, 64u, 128u, 256u, 512u, 1024u, 4096u, 16384u, 65536u,
    };
    uint32_t seed = 0x54463435u ^ path_id;
    for (uint32_t i = 0; clean && i < random_requests; ++i) {
        uint32_t size = random_sizes[
            pi_xorshift32(&seed) % (sizeof(random_sizes) / sizeof(random_sizes[0]))];
        uint32_t slots = (PI_CAL_ASSET_BYTES - size) / 16u + 1u;
        uint32_t off = (pi_xorshift32(&seed) % slots) * 16u;

        if (!pi_set_profile(boot)) {
            clean = false; fail_reason = PI_BURN_FAIL_RANDOM_SAFE_DMA; fail_index = i; break;
        }
        pi_raw_sample_t a = {0};
        if (!pi_raw_read(dst, base + off, size, &a)) {
            clean = false; fail_reason = PI_BURN_FAIL_RANDOM_SAFE_DMA; fail_index = i; break;
        }
        uint32_t expected = pi_crc32(dst, size);

        memset(dst, 0xA5, size + 32u);
        if (!pi_set_profile(candidate)) {
            clean = false; fail_reason = PI_BURN_FAIL_RANDOM_SET; fail_index = i; break;
        }
        pi_raw_sample_t b = {0};
        if (!pi_raw_read(dst, base + off, size, &b)) {
            clean = false; fail_reason = PI_BURN_FAIL_RANDOM_DMA; fail_index = i; break;
        }
        uint32_t observed = pi_crc32(dst, size);
        if (observed != expected) {
            clean = false; fail_reason = PI_BURN_FAIL_RANDOM_CRC; fail_index = i; break;
        }
        if (pi_guard_changes(dst + size, 16u)) {
            clean = false; fail_reason = PI_BURN_FAIL_RANDOM_GUARD; fail_index = i; break;
        }
        service_max_ticks += (uint32_t)(b.done - b.issue_pre);
        total_bytes += size;
    }

    bool restored = pi_set_profile(boot);
    if (!restored) {
        clean = false;
        fail_reason = PI_BURN_FAIL_RESTORE;
    }
    t64_hwtelemetry_logf(
        "PI_FRONTIER_BURNIN,path=%" PRIu32 ",lat=%" PRIu32 ",pwd=%" PRIu32
        ",pgs=%" PRIu32 ",rls=%" PRIu32 ",long_repeats=%" PRIu32
        ",random_requests=%" PRIu32 ",clean=%u,fail_reason=%" PRIu32
        ",fail_index=%" PRIu32 ",total_bytes=%" PRIu64
        ",service_max_ticks=%" PRIu64 ",rate_maxbound_milli_MB_s=%" PRIu32 "\n",
        path_id, candidate->lat, candidate->pwd, candidate->pgs, candidate->rls,
        long_repeats, random_requests, (unsigned)clean, fail_reason, fail_index,
        total_bytes, service_max_ticks,
        pi_frontier_rate_milli_mb_s(total_bytes, service_max_ticks));
    t64_hwtelemetry_logf("STATUS,pi_frontier_candidate_burnin_%u,%s\n",
        (unsigned)path_id, clean ? "passed" : "failed");
    t64_hwtelemetry_flush(false);
    fprintf(stderr,
        "T64LIVE,PI_BURNIN_RESULT,path=%" PRIu32 ",clean=%u,reason=%" PRIu32
        ",index=%" PRIu32 ",bytes=%" PRIu64 "\n",
        path_id, (unsigned)clean, fail_reason, fail_index, total_bytes);
    fflush(stderr);
    return clean && restored;
}

static bool pi_frontier_neighborhood(uint8_t *buffer, uint32_t base,
    const pi_profile_t *boot, uint32_t stress_level)
{
    static const pi_profile_t targets[] = {
        /*
         * v1.10 reliability qualification.  Keep every destructive/marginal
         * PWD=6 experiment out of this ROM: repeat the best candidate enough
         * times that a cold-boot/intermittency problem has a chance to surface.
         * LAT=0 is retained only as a matched control because it has shown no
         * throughput benefit and becomes harmful near the timing cliff.
         */
        {5u, 7u, 15u, 1u, "q_5_7_15_1_a"},
        {5u, 7u, 15u, 1u, "q_5_7_15_1_b"},
        {0u, 7u, 15u, 1u, "q_0_7_15_1_a"},
        {5u, 7u, 15u, 1u, "q_5_7_15_1_c"},
        {0u, 7u, 15u, 1u, "q_0_7_15_1_b"},
        {5u, 7u, 15u, 1u, "q_5_7_15_1_d"},
    };
    const pi_profile_t start = {
        .lat = 5u, .pwd = 12u, .pgs = 15u, .rls = 2u,
        .name = "sc64_start",
    };

    for (uint32_t i = 0; i < sizeof(targets) / sizeof(targets[0]); ++i) {
        uint32_t path_id = i + 1u;
        t64_hwtelemetry_logf(
            "PI_FRONTIER_NEIGHBORHOOD,path=%" PRIu32 ",lat=%" PRIu32
            ",pwd=%" PRIu32 ",pgs=%" PRIu32 ",rls=%" PRIu32 ",state=start\n",
            path_id, targets[i].lat, targets[i].pwd, targets[i].pgs, targets[i].rls);
        t64_hwtelemetry_flush(false);
        fprintf(stderr,
            "T64LIVE,PI_PATH_START,path=%" PRIu32 ",lat=%" PRIu32
            ",pwd=%" PRIu32 ",pgs=%" PRIu32 ",rls=%" PRIu32 "\n",
            path_id, targets[i].lat, targets[i].pwd, targets[i].pgs,
            targets[i].rls);
        fflush(stderr);
        if (!pi_frontier_walk_to(buffer, base, boot, &start, &targets[i], path_id))
            return false;
        if (!pi_frontier_burnin(buffer, base, boot, &targets[i], stress_level, path_id))
            return false;
    }
    t64_hwtelemetry_logf("STATUS,pi_frontier_neighborhood,passed\n");
    t64_hwtelemetry_flush(false);
    return true;
}

static bool pi_frontier_materially_faster(uint64_t candidate_ticks,
    uint64_t current_ticks)
{
    if (candidate_ticks >= current_ticks)
        return false;
    uint64_t improvement = current_ticks - candidate_ticks;
    return improvement * 1000000u >=
        current_ticks * (uint64_t)T64_PI_FRONTIER_MIN_IMPROVEMENT_PPM;
}

static bool pi_run_frontier(uint8_t *buffer, uint32_t base,
    const pi_profile_t *boot, const pi_profile_t *sc64, uint32_t stress_level)
{
    if (!pi_frontier_reference(buffer, base, boot)) {
        t64_hwtelemetry_logf("STATUS,pi_frontier_search,failed,reference\n");
        return false;
    }

    uint32_t index = 1u;
    pi_frontier_result_t r = {0};
    if (!pi_frontier_candidate(buffer, base, boot, sc64, index++,
            "sc64_baseline", &r))
        return false;
    if (!r.clean) {
        t64_hwtelemetry_logf("STATUS,pi_frontier_sc64_baseline,failed\n");
        t64_hwtelemetry_logf("STATUS,pi_frontier_search,passed\n");
        return true;
    }
    t64_hwtelemetry_logf("STATUS,pi_frontier_sc64_baseline,passed\n");

    uint32_t best_lat = sc64->lat;
    uint32_t best_pwd = sc64->pwd;
    uint32_t best_pgs = sc64->pgs;
    uint32_t best_rls = sc64->rls;
    uint64_t best_pgs_ticks = r.service_max_ticks;

    for (int32_t lat = (int32_t)sc64->lat - 1; lat >= 0; --lat) {
        pi_profile_t c = *sc64; c.lat = (uint32_t)lat;
        if (!pi_frontier_candidate(buffer, base, boot, &c, index++, "lat", &r))
            return false;
        if (!r.clean) break;
        best_lat = c.lat;
    }

    for (int32_t pwd = (int32_t)sc64->pwd - 1;
         pwd >= (int32_t)T64_PI_FRONTIER_MIN_PWD; --pwd) {
        pi_profile_t c = *sc64; c.pwd = (uint32_t)pwd;
        if (!pi_frontier_candidate(buffer, base, boot, &c, index++, "pwd", &r))
            return false;
        if (!r.clean) break;
        best_pwd = c.pwd;
    }

    for (int32_t rls = (int32_t)sc64->rls - 1;
         rls >= (int32_t)T64_PI_FRONTIER_MIN_RLS; --rls) {
        pi_profile_t c = *sc64; c.rls = (uint32_t)rls;
        if (!pi_frontier_candidate(buffer, base, boot, &c, index++, "rls", &r))
            return false;
        if (!r.clean) break;
        best_rls = c.rls;
    }

    for (int32_t pgs = 14; pgs >= (int32_t)T64_PI_FRONTIER_MIN_PGS; --pgs) {
        pi_profile_t c = *sc64; c.pgs = (uint32_t)pgs;
        if (!pi_frontier_candidate(buffer, base, boot, &c, index++, "pgs", &r))
            return false;
        if (r.clean && r.service_max_ticks < best_pgs_ticks) {
            best_pgs = c.pgs;
            best_pgs_ticks = r.service_max_ticks;
        }
    }

    /* Alternate libcart/EverDrive family point, useful as a cross-cart control. */
    pi_profile_t ed = {.lat=4u, .pwd=12u, .pgs=7u, .rls=3u, .name="libcart_ed"};
    if (!pi_frontier_candidate(buffer, base, boot, &ed, index++, "libcart_ed", &r))
        return false;

    /* Approach the interaction frontier one register step at a time. We never
     * jump directly to the independently most aggressive tuple, and we do not
     * spend timing margin merely because a more aggressive setting is clean.
     * A step must improve the matched canary by a material amount. */
    pi_profile_t current = *sc64;
    current.pgs = best_pgs;
    if (!pi_frontier_candidate(buffer, base, boot, &current, index++,
            "combo_baseline", &r))
        return false;
    if (!r.clean)
        return false;
    uint64_t current_ticks = r.service_max_ticks;
    t64_hwtelemetry_logf(
        "PI_FRONTIER_COMBO_START,lat_floor=%" PRIu32 ",pwd_floor=%" PRIu32
        ",pgs=%" PRIu32 ",rls_floor=%" PRIu32
        ",baseline_ticks=%" PRIu64 ",min_improvement_ppm=%u\n",
        best_lat, best_pwd, best_pgs, best_rls, current_ticks,
        (unsigned)T64_PI_FRONTIER_MIN_IMPROVEMENT_PPM);
    t64_hwtelemetry_flush(false);
    bool lat_blocked = false, pwd_blocked = false, rls_blocked = false;
    for (uint32_t round = 0; round < 32u; ++round) {
        bool have_choice = false;
        pi_profile_t choice = current;
        uint64_t choice_ticks = UINT64_MAX;
        uint32_t choice_axis = 0;

        if (!lat_blocked && current.lat > best_lat) {
            pi_profile_t c = current; --c.lat;
            if (!pi_frontier_candidate(buffer, base, boot, &c, index++, "combo_lat", &r))
                return false;
            if (r.clean && pi_frontier_materially_faster(
                    r.service_max_ticks, current_ticks)) {
                have_choice = true; choice = c; choice_ticks = r.service_max_ticks; choice_axis = 1u;
            } else {
                lat_blocked = true;
                if (r.clean)
                    t64_hwtelemetry_logf(
                        "PI_FRONTIER_NO_BENEFIT,axis=lat,current_ticks=%" PRIu64
                        ",candidate_ticks=%" PRIu64 ",min_improvement_ppm=%u\n",
                        current_ticks, r.service_max_ticks,
                        (unsigned)T64_PI_FRONTIER_MIN_IMPROVEMENT_PPM);
            }
        }
        if (!pwd_blocked && current.pwd > best_pwd) {
            pi_profile_t c = current; --c.pwd;
            if (!pi_frontier_candidate(buffer, base, boot, &c, index++, "combo_pwd", &r))
                return false;
            if (r.clean && pi_frontier_materially_faster(
                    r.service_max_ticks, current_ticks)) {
                if (!have_choice || r.service_max_ticks < choice_ticks) {
                    have_choice = true; choice = c; choice_ticks = r.service_max_ticks; choice_axis = 2u;
                }
            } else {
                pwd_blocked = true;
                if (r.clean)
                    t64_hwtelemetry_logf(
                        "PI_FRONTIER_NO_BENEFIT,axis=pwd,current_ticks=%" PRIu64
                        ",candidate_ticks=%" PRIu64 ",min_improvement_ppm=%u\n",
                        current_ticks, r.service_max_ticks,
                        (unsigned)T64_PI_FRONTIER_MIN_IMPROVEMENT_PPM);
            }
        }
        if (!rls_blocked && current.rls > best_rls) {
            pi_profile_t c = current; --c.rls;
            if (!pi_frontier_candidate(buffer, base, boot, &c, index++, "combo_rls", &r))
                return false;
            if (r.clean && pi_frontier_materially_faster(
                    r.service_max_ticks, current_ticks)) {
                if (!have_choice || r.service_max_ticks < choice_ticks) {
                    have_choice = true; choice = c; choice_ticks = r.service_max_ticks; choice_axis = 3u;
                }
            } else {
                rls_blocked = true;
                if (r.clean)
                    t64_hwtelemetry_logf(
                        "PI_FRONTIER_NO_BENEFIT,axis=rls,current_ticks=%" PRIu64
                        ",candidate_ticks=%" PRIu64 ",min_improvement_ppm=%u\n",
                        current_ticks, r.service_max_ticks,
                        (unsigned)T64_PI_FRONTIER_MIN_IMPROVEMENT_PPM);
            }
        }

        if (!have_choice)
            break;
        current = choice;
        current_ticks = choice_ticks;
        if (choice_axis != 1u && current.lat <= best_lat) lat_blocked = true;
        if (choice_axis != 2u && current.pwd <= best_pwd) pwd_blocked = true;
        if (choice_axis != 3u && current.rls <= best_rls) rls_blocked = true;
    }

    t64_hwtelemetry_logf(
        "PI_FRONTIER_BEST,lat=%" PRIu32 ",pwd=%" PRIu32
        ",pgs=%" PRIu32 ",rls=%" PRIu32 ",canary_ticks=%" PRIu64
        ",independent_lat=%" PRIu32 ",independent_pwd=%" PRIu32
        ",independent_pgs=%" PRIu32 ",independent_rls=%" PRIu32
        ",configured_min_pwd=%u,configured_min_pgs=%u,configured_min_rls=%u"
        ",selection_min_improvement_ppm=%u\n",
        current.lat, current.pwd, current.pgs, current.rls, current_ticks,
        best_lat, best_pwd, best_pgs, best_rls,
        (unsigned)T64_PI_FRONTIER_MIN_PWD,
        (unsigned)T64_PI_FRONTIER_MIN_PGS,
        (unsigned)T64_PI_FRONTIER_MIN_RLS,
        (unsigned)T64_PI_FRONTIER_MIN_IMPROVEMENT_PPM);

    if (!pi_frontier_neighborhood(buffer, base, boot, stress_level))
        return false;
    if (!pi_frontier_burnin(buffer, base, boot, &current, stress_level, 100u))
        return false;

    t64_hwtelemetry_logf("STATUS,pi_frontier_search,passed\n");
    return true;
}

bool t64_pi_calibration_run(bool memory_expanded, bool quiet, uint32_t stress_level)
{
    pi_sc64_profile_clean = true;
    int ret = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base = ret == DFS_ESUCCESS ? dfs_rom_addr(PI_CAL_ASSET) : 0u;
    int asset_size = ret == DFS_ESUCCESS ? dfs_rom_size(PI_CAL_ASSET) : 0;
    if (!base || asset_size < (int)PI_CAL_ASSET_BYTES) {
        t64_hwtelemetry_logf("STATUS,pi_calibration,failed,asset_or_dfs=%d\n", ret);
        return false;
    }

    pi_profile_t boot = {
        .lat = PI_DOM1_LAT & 0xFFu,
        .pwd = PI_DOM1_PWD & 0xFFu,
        .pgs = PI_DOM1_PGS & 0x0Fu,
        .rls = PI_DOM1_RLS & 0x03u,
        .name = "boot",
    };
    pi_profile_t sc64 = {
        .lat = 40u, .pwd = 0u, .pgs = 0x0Fu, .rls = 0u,
        .name = "pwd0_40_0_0f_0",
    };

    if (!pi_watchdog_init(&boot)) {
        t64_hwtelemetry_logf("STATUS,pi_calibration,failed,watchdog_init\n");
        return false;
    }
#if T64_PI_WATCHDOG_SELFTEST
    t64_hwtelemetry_logf(
        "META,schema=14,kind=pi_watchdog_selftest,ticks_per_sec=%" PRIu32
        ",rdram_bytes=%d,expansion_pak=%u,timeout_us=%u"
        ",boot_lat=%" PRIu32 ",boot_pwd=%" PRIu32
        ",boot_pgs=%" PRIu32 ",boot_rls=%" PRIu32 "\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(), (unsigned)memory_expanded,
        (unsigned)PI_WATCHDOG_US, boot.lat, boot.pwd, boot.pgs, boot.rls);
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 0x50495744u, 0u,
        (uint32_t)PI_WATCHDOG_US);
    t64_hwtelemetry_flush(false);
    fprintf(stderr, "T64LIVE,PI_WATCHDOG_SELFTEST,armed\n");
    fflush(stderr);
    pi_watchdog_arm();
    uint32_t watchdog_selftest_start = TICKS_READ();
    while (!pi_watchdog_fired &&
        (uint32_t)(TICKS_READ() - watchdog_selftest_start) <
            (uint32_t)TICKS_PER_SECOND * 3u) {
        /* Intentionally wait for the independent CPU timer interrupt. */
    }
    if (!pi_watchdog_disarm()) {
        t64_hwtelemetry_logf(
            "STATUS,pi_calibration,failed,watchdog_selftest_no_fire\n");
        return false;
    }
    pi_watchdog_report();
    t64_hwtelemetry_logf("STATUS,pi_watchdog_selftest,passed\n");
    t64_hwtelemetry_flush(false);
    fprintf(stderr, "T64LIVE,PI_WATCHDOG_SELFTEST,passed\n");
    fflush(stderr);
    return true;
#endif

    uint8_t *buffer = malloc_uncached(PI_CAL_ASSET_BYTES + PI_CAL_GUARD_BYTES);
    if (!buffer) {
        t64_hwtelemetry_logf("STATUS,pi_calibration,failed,allocation\n");
        return false;
    }

    t64_hwtelemetry_logf(
        "META,schema=%u,kind=%s,ticks_per_sec=%" PRIu32
        ",rdram_bytes=%d,expansion_pak=%u,quiet=%u,stress_level=%" PRIu32
        ",boot_lat=%" PRIu32 ",boot_pwd=%" PRIu32 ",boot_pgs=%" PRIu32
        ",boot_rls=%" PRIu32 ",sc64_lat=40,sc64_pwd=0,sc64_pgs=15,sc64_rls=0\n",
        stress_level >= 3u ? 7u : 6u,
        stress_level >= 3u ? "pi_frontier" : "pi_calibration",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(), (unsigned)memory_expanded,
        (unsigned)quiet, stress_level, boot.lat, boot.pwd, boot.pgs, boot.rls);
    t64_hwtelemetry_logf(
        "NOTE,raw_PI_direct;issue_bracket=pre_WR_LEN,post_WR_LEN,first_busy_clear;"
        "SC64_profile_from_SC64_test_and_libcart;no_live_logging_inside_timed_windows;"
        "pi_watchdog=one_shot_1500ms_r4300_timer\n");
    t64_hwtelemetry_flush(false);

    if (quiet)
        console_close();

    if (stress_level >= 3u) {
        if (!t64_pwd0_arm()) {
            t64_hwtelemetry_logf("STATUS,pi_calibration,failed,reason=pwd0_arm\n");
            free_uncached(buffer);
            return false;
        }
        bool frontier_ok = pi_run_frontier(buffer, base, &boot, &sc64, stress_level);
        (void)pi_set_profile(&boot);
        t64_pwd0_disarm();
        t64_hwtelemetry_logf("STATUS,pi_calibration,%s\n",
            frontier_ok ? "passed" : "failed");
        free_uncached(buffer);
        if (quiet) {
            console_init();
            console_set_debug(true);
            console_clear();
            printf("Tensor64 PI frontier\n\n%s\n\nResults saved to SRAM.\n",
                frontier_ok ? "Search complete" : "Search interrupted / failed");
            console_render();
        }
        return frontier_ok;
    }

    bool size_ok = true;
    static const uint32_t sizes[] = {
        2u, 6u, 14u, 30u, 62u,
        126u, 127u, 128u, 129u,
        254u, 255u, 256u, 257u,
        510u, 511u, 512u, 513u,
        1022u, 1023u, 1024u, 1025u,
        2046u, 2047u, 2048u, 2049u,
        4096u, 16384u, 65536u, 262144u, 1048576u,
    };
    if (!t64_pwd0_arm()) {
        t64_hwtelemetry_logf("STATUS,pi_calibration,failed,reason=pwd0_arm\n");
        free_uncached(buffer);
        return false;
    }
    for (uint32_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i)
        size_ok &= pi_run_size_case(buffer, base, (uint32_t)asset_size,
            &boot, &sc64, sizes[i], stress_level);
    (void)pi_set_profile(&boot);
    t64_pwd0_disarm();
    t64_hwtelemetry_logf("STATUS,pi_size_sweep,%s\n", size_ok ? "passed" : "failed");
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 1u, 5u, size_ok);
    t64_hwtelemetry_flush(false);

    bool align_ok = pi_run_alignment_sweep(buffer, base, &boot, &sc64);
    (void)pi_set_profile(&boot);
    t64_hwtelemetry_logf("STATUS,pi_alignment_raw,%s\n", align_ok ? "passed" : "failed");
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 2u, 5u, align_ok);
    t64_hwtelemetry_flush(false);

    bool pattern_ok = true;
    uint32_t requests = stress_level >= 2u ? 1000u : (stress_level ? 128u : 32u);
    static const uint32_t pattern_sizes[] = {256u, 1024u, 4096u, 16384u};
    for (uint32_t p = 0; p < 4u; ++p)
        for (uint32_t s = 0; s < sizeof(pattern_sizes) / sizeof(pattern_sizes[0]); ++s)
            pattern_ok &= pi_run_pattern_case(buffer, base, (uint32_t)asset_size,
                &boot, &sc64, p, pattern_sizes[s], requests);
    (void)pi_set_profile(&boot);
    t64_hwtelemetry_logf("STATUS,pi_pattern_sweep,%s\n", pattern_ok ? "passed" : "failed");
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 3u, 5u, pattern_ok);
    t64_hwtelemetry_flush(false);

    bool overfetch_ok = pi_run_overfetch(buffer, base, &boot, &sc64);
    (void)pi_set_profile(&boot);
    t64_hwtelemetry_logf("STATUS,pi_overfetch,%s\n", overfetch_ok ? "passed" : "failed");
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 4u, 5u, overfetch_ok);
    t64_hwtelemetry_flush(false);

    bool poststate_ok = pi_run_poststate(buffer, base, &boot, &sc64);
    (void)pi_set_profile(&boot);
    t64_hwtelemetry_logf("STATUS,pi_poststate,%s\n", poststate_ok ? "passed" : "failed");
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_STARTUP, 5u, 5u, poststate_ok);

    bool ok = size_ok && align_ok && pattern_ok && overfetch_ok && poststate_ok;
    t64_hwtelemetry_logf("STATUS,pi_sc64_profile_full_matrix_clean,%s\n",
        pi_sc64_profile_clean ? "passed" : "failed");
    t64_hwtelemetry_logf("STATUS,pi_calibration,%s\n", ok ? "passed" : "failed");

    free_uncached(buffer);
    (void)pi_set_profile(&boot);

    if (quiet) {
        console_init();
        console_set_debug(true);
        console_clear();
        printf("Tensor64 PI calibration\n\n%s\n\nResults saved to SRAM.\n",
            ok ? "Complete" : "Incomplete / failed");
        console_render();
    }
    return ok;
}


static uint32_t pi_mismatch_count(const uint8_t *expected, const uint8_t *actual,
    uint32_t bytes, uint32_t *first_mismatch)
{
    uint32_t mismatches = 0;
    uint32_t first = UINT32_MAX;
    for (uint32_t i = 0; i < bytes; ++i) {
        if (expected[i] != actual[i]) {
            if (first == UINT32_MAX)
                first = i;
            ++mismatches;
        }
    }
    if (first_mismatch)
        *first_mismatch = first;
    return mismatches;
}

static bool pi_research_destination_edge(uint8_t *storage, uint32_t cart_base,
    uint32_t asset_bytes)
{
    static const uint32_t sizes[] = {32u, 64u, 128u, 256u, 512u, 1024u};
    static const char *const placements[] = {
        "within_2k", "ends_at_0x800", "cross_8", "cross_16",
    };
    const uint32_t source_offset = 0x4200u;
    uintptr_t aligned_addr = ((uintptr_t)storage + 2047u) & ~(uintptr_t)2047u;
    uint8_t *aligned = (uint8_t *)aligned_addr;
    uint8_t *reference = aligned + 0x1100u;
    bool all_ok = true;

    for (uint32_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        uint32_t bytes = sizes[si];
        if (source_offset + bytes > asset_bytes)
            return false;

        memset(reference - 16u, 0xA5, bytes + 32u);
        pi_raw_sample_t reference_sample = {0};
        if (!pi_raw_read(reference, cart_base + source_offset, bytes,
                &reference_sample)) {
            t64_hwtelemetry_logf(
                "PI_RDRAM_EDGE_REFERENCE,bytes=%" PRIu32
                ",status=dma_failed\n", bytes);
            return false;
        }
        uint32_t reference_pre_guard = pi_guard_changes(reference - 16u, 16u);
        uint32_t reference_post_guard =
            pi_guard_changes(reference + bytes, 16u);
        if (reference_pre_guard || reference_post_guard)
            return false;
        uint32_t expected_crc = pi_crc32(reference, bytes);

        uint32_t starts[4] = {
            0x100u,
            0x800u - bytes,
            0x800u - bytes + 8u,
            0x800u - bytes + 16u,
        };
        for (uint32_t pi = 0; pi < 4u; ++pi) {
            uint8_t *dst = aligned + starts[pi];
            memset(dst - 16u, 0xA5, bytes + 32u);
            pi_raw_sample_t sample = {0};
            bool dma_ok = pi_raw_read(dst, cart_base + source_offset, bytes,
                &sample);
            uint32_t observed_crc = dma_ok ? pi_crc32(dst, bytes) : 0u;
            uint32_t first_mismatch = UINT32_MAX;
            uint32_t mismatches = dma_ok
                ? pi_mismatch_count(reference, dst, bytes, &first_mismatch)
                : bytes;
            uint32_t pre_guard = pi_guard_changes(dst - 16u, 16u);
            uint32_t post_guard = pi_guard_changes(dst + bytes, 16u);
            bool match = dma_ok && mismatches == 0u &&
                pre_guard == 0u && post_guard == 0u &&
                observed_crc == expected_crc;
            all_ok &= match;

            t64_hwtelemetry_logf(
                "PI_RDRAM_EDGE,placement=%s,bytes=%" PRIu32
                ",source_off=%" PRIu32 ",source_mod_2k=%" PRIu32
                ",dst_mod_2k=%" PRIu32 ",dst_end_mod_2k=%" PRIu32
                ",expected_crc=%08" PRIx32 ",observed_crc=%08" PRIx32
                ",mismatch_bytes=%" PRIu32 ",first_mismatch=%" PRIu32
                ",pre_guard_changes=%" PRIu32
                ",post_guard_changes=%" PRIu32 ",dma_ok=%u,match=%u"
                ",raw_start_counter=%" PRIu32
                ",raw_issue_counter=%" PRIu32
                ",raw_end_counter=%" PRIu32 "\n",
                placements[pi], bytes, source_offset, source_offset & 0x7FFu,
                PhysicalAddr(dst) & 0x7FFu,
                (PhysicalAddr(dst) + bytes) & 0x7FFu,
                expected_crc, observed_crc, mismatches, first_mismatch,
                pre_guard, post_guard, (unsigned)dma_ok, (unsigned)match,
                sample.issue_pre, sample.issue_post, sample.done);
        }
    }
    return all_ok;
}


static bool pi_research_compare_transfer(uint8_t *reference, uint8_t *dst,
    uint32_t cart_addr, uint32_t bytes, pi_raw_sample_t *sample,
    uint32_t *expected_crc, uint32_t *observed_crc, uint32_t *mismatch_bytes,
    uint32_t *pre_guard_changes, uint32_t *post_guard_changes)
{
    memset(reference - 16u, 0xA5, bytes + 32u);
    pi_raw_sample_t reference_sample = {0};
    if (!pi_raw_read(reference, cart_addr, bytes, &reference_sample))
        return false;
    if (pi_guard_changes(reference - 16u, 16u) ||
            pi_guard_changes(reference + bytes, 16u))
        return false;

    *expected_crc = pi_crc32(reference, bytes);
    memset(dst - 16u, 0xA5, bytes + 32u);
    if (!pi_raw_read(dst, cart_addr, bytes, sample)) {
        *observed_crc = 0u;
        *mismatch_bytes = bytes;
        *pre_guard_changes = pi_guard_changes(dst - 16u, 16u);
        *post_guard_changes = pi_guard_changes(dst + bytes, 16u);
        return false;
    }

    *observed_crc = pi_crc32(dst, bytes);
    *mismatch_bytes = pi_mismatch_count(reference, dst, bytes, NULL);
    *pre_guard_changes = pi_guard_changes(dst - 16u, 16u);
    *post_guard_changes = pi_guard_changes(dst + bytes, 16u);
    return *expected_crc == *observed_crc && *mismatch_bytes == 0u &&
        *pre_guard_changes == 0u && *post_guard_changes == 0u;
}

static bool pi_research_transaction_scale(uint8_t *storage, uint32_t cart_base,
    uint32_t asset_bytes)
{
    static const uint32_t sizes[] = {
        8u, 16u, 24u, 32u, 40u, 48u, 56u, 64u,
        96u, 128u, 256u, 512u, 1024u,
    };
    const uint32_t source_offset = 0x6200u;
    uintptr_t aligned_addr = ((uintptr_t)storage + 2047u) & ~(uintptr_t)2047u;
    uint8_t *aligned = (uint8_t *)aligned_addr;
    uint8_t *reference = aligned + 0x2100u;
    uint8_t *dst = aligned + 0x2900u;
    bool all_ok = true;

    for (uint32_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        uint32_t bytes = sizes[si];
        if (source_offset + bytes > asset_bytes)
            return false;
        for (uint32_t sample_index = 0; sample_index < 3u; ++sample_index) {
            pi_raw_sample_t sample = {0};
            uint32_t expected_crc = 0, observed_crc = 0, mismatches = 0;
            uint32_t pre_guard = 0, post_guard = 0;
            bool match = pi_research_compare_transfer(
                reference, dst, cart_base + source_offset, bytes, &sample,
                &expected_crc, &observed_crc, &mismatches,
                &pre_guard, &post_guard);
            all_ok &= match;
            t64_hwtelemetry_logf(
                "PI_TRANSACTION_SCALE,bytes=%" PRIu32 ",sample=%" PRIu32
                ",source_off=%" PRIu32 ",source_mod_2k=%" PRIu32
                ",source_mod_8=%" PRIu32 ",dst_mod_2k=%" PRIu32
                ",dst_mod_16=%" PRIu32
                ",expected_crc=%08" PRIx32 ",observed_crc=%08" PRIx32
                ",mismatch_bytes=%" PRIu32
                ",pre_guard_changes=%" PRIu32
                ",post_guard_changes=%" PRIu32 ",match=%u"
                ",raw_start_counter=%" PRIu32
                ",raw_issue_counter=%" PRIu32
                ",raw_end_counter=%" PRIu32 "\n",
                bytes, sample_index, source_offset, source_offset & 0x7FFu,
                source_offset & 7u, PhysicalAddr(dst) & 0x7FFu,
                PhysicalAddr(dst) & 15u, expected_crc, observed_crc,
                mismatches, pre_guard, post_guard, (unsigned)match,
                sample.issue_pre, sample.issue_post, sample.done);
        }
    }
    return all_ok;
}

static bool pi_research_transaction_alignment(uint8_t *storage,
    uint32_t cart_base, uint32_t asset_bytes)
{
    static const uint32_t sizes[] = {32u, 64u};
    static const uint32_t source_adjust[] = {0u, 2u, 4u, 6u};
    static const uint32_t destination_adjust[] = {0u, 8u};
    const uint32_t source_base = 0x6200u;
    uintptr_t aligned_addr = ((uintptr_t)storage + 2047u) & ~(uintptr_t)2047u;
    uint8_t *aligned = (uint8_t *)aligned_addr;
    uint8_t *reference = aligned + 0x4100u;
    bool all_ok = true;

    for (uint32_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        uint32_t bytes = sizes[si];
        for (uint32_t source_index = 0;
                source_index < sizeof(source_adjust) / sizeof(source_adjust[0]);
                ++source_index) {
            uint32_t source_offset = source_base + source_adjust[source_index];
            if (source_offset + bytes > asset_bytes)
                return false;
            for (uint32_t dst_index = 0;
                    dst_index < sizeof(destination_adjust) /
                        sizeof(destination_adjust[0]);
                    ++dst_index) {
                uint8_t *dst = aligned + 0x4900u +
                    destination_adjust[dst_index];
                pi_raw_sample_t sample = {0};
                uint32_t expected_crc = 0, observed_crc = 0, mismatches = 0;
                uint32_t pre_guard = 0, post_guard = 0;
                bool match = pi_research_compare_transfer(
                    reference, dst, cart_base + source_offset, bytes, &sample,
                    &expected_crc, &observed_crc, &mismatches,
                    &pre_guard, &post_guard);
                all_ok &= match;
                t64_hwtelemetry_logf(
                    "PI_TRANSACTION_ALIGNMENT,bytes=%" PRIu32
                    ",source_off=%" PRIu32 ",source_mod_2k=%" PRIu32
                    ",source_mod_8=%" PRIu32 ",dst_mod_2k=%" PRIu32
                    ",dst_mod_16=%" PRIu32
                    ",expected_crc=%08" PRIx32
                    ",observed_crc=%08" PRIx32
                    ",mismatch_bytes=%" PRIu32
                    ",pre_guard_changes=%" PRIu32
                    ",post_guard_changes=%" PRIu32 ",match=%u"
                    ",raw_start_counter=%" PRIu32
                    ",raw_issue_counter=%" PRIu32
                    ",raw_end_counter=%" PRIu32 "\n",
                    bytes, source_offset, source_offset & 0x7FFu,
                    source_offset & 7u, PhysicalAddr(dst) & 0x7FFu,
                    PhysicalAddr(dst) & 15u, expected_crc, observed_crc,
                    mismatches, pre_guard, post_guard, (unsigned)match,
                    sample.issue_pre, sample.issue_post, sample.done);
            }
        }
    }
    return all_ok;
}

static bool pi_research_transaction_alignment_repeat(uint8_t *storage,
    uint32_t cart_base, uint32_t asset_bytes)
{
    static const uint32_t source_adjust[] = {0u, 2u, 4u, 6u};
    static const uint32_t destination_adjust[] = {0u, 8u};
    const uint32_t bytes = 32u;
    const uint32_t source_base = 0x6200u;
    uintptr_t aligned_addr = ((uintptr_t)storage + 2047u) & ~(uintptr_t)2047u;
    uint8_t *aligned = (uint8_t *)aligned_addr;
    uint8_t *reference = aligned + 0x4100u;
    bool all_ok = true;

    for (uint32_t sample_index = 0; sample_index < 7u; ++sample_index) {
        for (uint32_t order = 0; order < 8u; ++order) {
            /* Rotate the eight cells each round so one cell is not always
             * measured after the same predecessor. 3 is coprime with 8. */
            uint32_t cell = (order + sample_index * 3u) & 7u;
            uint32_t source_index = cell >> 1;
            uint32_t dst_index = cell & 1u;
            uint32_t source_offset = source_base + source_adjust[source_index];
            uint8_t *dst = aligned + 0x4900u + destination_adjust[dst_index];
            if (source_offset + bytes > asset_bytes)
                return false;

            pi_raw_sample_t sample = {0};
            uint32_t expected_crc = 0, observed_crc = 0, mismatches = 0;
            uint32_t pre_guard = 0, post_guard = 0;
            bool match = pi_research_compare_transfer(
                reference, dst, cart_base + source_offset, bytes, &sample,
                &expected_crc, &observed_crc, &mismatches,
                &pre_guard, &post_guard);
            all_ok &= match;
            t64_hwtelemetry_logf(
                "PI_TRANSACTION_ALIGNMENT,bytes=%" PRIu32
                ",sample=%" PRIu32 ",order=%" PRIu32 ",cell=%" PRIu32
                ",source_off=%" PRIu32 ",source_mod_2k=%" PRIu32
                ",source_mod_8=%" PRIu32 ",dst_mod_2k=%" PRIu32
                ",dst_mod_16=%" PRIu32
                ",expected_crc=%08" PRIx32
                ",observed_crc=%08" PRIx32
                ",mismatch_bytes=%" PRIu32
                ",pre_guard_changes=%" PRIu32
                ",post_guard_changes=%" PRIu32 ",match=%u"
                ",raw_start_counter=%" PRIu32
                ",raw_issue_counter=%" PRIu32
                ",raw_end_counter=%" PRIu32 "\n",
                bytes, sample_index, order, cell, source_offset,
                source_offset & 0x7FFu, source_offset & 7u,
                PhysicalAddr(dst) & 0x7FFu, PhysicalAddr(dst) & 15u,
                expected_crc, observed_crc, mismatches, pre_guard, post_guard,
                (unsigned)match, sample.issue_pre, sample.issue_post,
                sample.done);
        }
    }
    return all_ok;
}

static bool pi_research_expected_no_cross_64k(uint8_t *dst,
    uint32_t cart_addr, uint32_t bytes, uint32_t *chunks_out)
{
    uint32_t copied = 0u;
    uint32_t chunks = 0u;
    while (copied < bytes) {
        uint32_t address = cart_addr + copied;
        uint32_t window_remaining = 0x10000u - (address & 0xFFFFu);
        uint32_t chunk = bytes - copied;
        if (chunk > window_remaining)
            chunk = window_remaining;
        pi_raw_sample_t ignored = {0};
        if (!pi_raw_read(dst + copied, address, chunk, &ignored))
            return false;
        copied += chunk;
        ++chunks;
    }
    if (chunks_out)
        *chunks_out = chunks;
    return true;
}

static bool pi_research_source_decode64k(uint8_t *storage,
    uint32_t cart_base, uint32_t asset_bytes)
{
    static const uint32_t sizes[] = {64u, 256u, 1024u, 4096u};
    static const char *const modes[] = {
        "within_before", "ends_at_64k", "cross_half", "within_after",
    };

    uint32_t boundary_offset = (0x10000u - (cart_base & 0xFFFFu)) & 0xFFFFu;
    while (boundary_offset < 0x8000u)
        boundary_offset += 0x10000u;
    if (boundary_offset + 0x8000u > asset_bytes)
        return false;

    uintptr_t aligned_addr = ((uintptr_t)storage + 2047u) & ~(uintptr_t)2047u;
    uint8_t *aligned = (uint8_t *)aligned_addr;
    uint8_t *reference = aligned + 0x100u;
    uint8_t *dst = aligned + 0x2100u;
    bool all_ok = true;

    for (uint32_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        uint32_t bytes = sizes[si];
        uint32_t starts[4] = {
            boundary_offset - 0x2000u - bytes,
            boundary_offset - bytes,
            boundary_offset - bytes / 2u,
            boundary_offset + 0x1000u,
        };
        for (uint32_t mi = 0; mi < 4u; ++mi) {
            uint32_t source_offset = starts[mi];
            uint32_t cart_addr = cart_base + source_offset;
            if (source_offset + bytes > asset_bytes)
                return false;

            memset(reference - 16u, 0xA5, bytes + 32u);
            uint32_t reference_chunks = 0u;
            bool reference_ok = pi_research_expected_no_cross_64k(
                reference, cart_addr, bytes, &reference_chunks);
            uint32_t reference_pre_guard =
                pi_guard_changes(reference - 16u, 16u);
            uint32_t reference_post_guard =
                pi_guard_changes(reference + bytes, 16u);
            if (!reference_ok || reference_pre_guard || reference_post_guard)
                return false;
            uint32_t expected_crc = pi_crc32(reference, bytes);

            for (uint32_t sample_index = 0; sample_index < 3u; ++sample_index) {
                memset(dst - 16u, 0xA5, bytes + 32u);
                pi_raw_sample_t sample = {0};
                bool dma_ok = pi_raw_read(dst, cart_addr, bytes, &sample);
                uint32_t observed_crc = dma_ok ? pi_crc32(dst, bytes) : 0u;
                uint32_t mismatches = dma_ok
                    ? pi_mismatch_count(reference, dst, bytes, NULL)
                    : bytes;
                uint32_t pre_guard = pi_guard_changes(dst - 16u, 16u);
                uint32_t post_guard = pi_guard_changes(dst + bytes, 16u);
                bool match = dma_ok && mismatches == 0u &&
                    pre_guard == 0u && post_guard == 0u &&
                    observed_crc == expected_crc;
                all_ok &= match;

                uint32_t start_upper16 = cart_addr >> 16;
                uint32_t end_upper16 = (cart_addr + bytes - 1u) >> 16;
                bool crosses_64k = start_upper16 != end_upper16;
                t64_hwtelemetry_logf(
                    "PI_SOURCE_DECODE64K,mode=%s,bytes=%" PRIu32
                    ",sample=%" PRIu32 ",source_off=%" PRIu32
                    ",source_cart_addr=0x%08" PRIx32
                    ",source_start_upper16=0x%04" PRIx32
                    ",source_end_upper16=0x%04" PRIx32
                    ",crosses_64k=%u,reference_chunks=%" PRIu32
                    ",expected_crc=%08" PRIx32
                    ",observed_crc=%08" PRIx32
                    ",mismatch_bytes=%" PRIu32
                    ",pre_guard_changes=%" PRIu32
                    ",post_guard_changes=%" PRIu32
                    ",dma_ok=%u,match=%u"
                    ",raw_start_counter=%" PRIu32
                    ",raw_issue_counter=%" PRIu32
                    ",raw_end_counter=%" PRIu32 "\n",
                    modes[mi], bytes, sample_index, source_offset, cart_addr,
                    start_upper16, end_upper16, (unsigned)crosses_64k,
                    reference_chunks, expected_crc, observed_crc, mismatches,
                    pre_guard, post_guard, (unsigned)dma_ok, (unsigned)match,
                    sample.issue_pre, sample.issue_post, sample.done);
            }
        }
    }
    return all_ok;
}

static uint32_t pi_source_rows_touched(uint32_t source_offset, uint32_t bytes)
{
    uint32_t start_mod = source_offset & 0x7FFu;
    return ((start_mod + bytes - 1u) >> 11) + 1u;
}

static bool pi_research_source_row(uint8_t *storage, uint32_t cart_base,
    uint32_t asset_bytes)
{
    static const uint32_t boundary_sizes[] = {64u, 256u, 1024u};
    static const char *const modes[] = {
        "within_2k", "ends_at_2k", "cross_8", "cross_half",
    };
    const uint32_t row_base = 0x12000u;
    uintptr_t aligned_addr = ((uintptr_t)storage + 2047u) & ~(uintptr_t)2047u;
    uint8_t *aligned = (uint8_t *)aligned_addr;
    uint8_t *dst = aligned + 0x100u;
    uint8_t *reference = aligned + 0x4100u;
    bool all_ok = true;

    for (uint32_t si = 0;
            si < sizeof(boundary_sizes) / sizeof(boundary_sizes[0]); ++si) {
        uint32_t bytes = boundary_sizes[si];
        uint32_t starts[4] = {
            0x100u,
            0x800u - bytes,
            0x800u - bytes + 8u,
            0x800u - bytes + bytes / 2u,
        };
        for (uint32_t mi = 0; mi < 4u; ++mi) {
            uint32_t source_offset = row_base + starts[mi];
            if (source_offset + bytes > asset_bytes)
                return false;
            for (uint32_t sample_index = 0; sample_index < 3u; ++sample_index) {
                pi_raw_sample_t sample = {0};
                uint32_t expected_crc = 0, observed_crc = 0, mismatches = 0;
                uint32_t pre_guard = 0, post_guard = 0;
                bool match = pi_research_compare_transfer(
                    reference, dst, cart_base + source_offset, bytes, &sample,
                    &expected_crc, &observed_crc, &mismatches,
                    &pre_guard, &post_guard);
                all_ok &= match;
                t64_hwtelemetry_logf(
                    "PI_SOURCE_ROW,mode=%s,bytes=%" PRIu32
                    ",sample=%" PRIu32 ",source_off=%" PRIu32
                    ",source_mod_2k=%" PRIu32
                    ",source_end_mod_2k=%" PRIu32
                    ",source_rows_touched=%" PRIu32
                    ",dst_mod_2k=%" PRIu32
                    ",expected_crc=%08" PRIx32
                    ",observed_crc=%08" PRIx32
                    ",mismatch_bytes=%" PRIu32
                    ",pre_guard_changes=%" PRIu32
                    ",post_guard_changes=%" PRIu32 ",match=%u"
                    ",raw_start_counter=%" PRIu32
                    ",raw_issue_counter=%" PRIu32
                    ",raw_end_counter=%" PRIu32 "\n",
                    modes[mi], bytes, sample_index, source_offset,
                    source_offset & 0x7FFu,
                    (source_offset + bytes) & 0x7FFu,
                    pi_source_rows_touched(source_offset, bytes),
                    PhysicalAddr(dst) & 0x7FFu,
                    expected_crc, observed_crc, mismatches,
                    pre_guard, post_guard, (unsigned)match,
                    sample.issue_pre, sample.issue_post, sample.done);
            }
        }
    }

    static const uint32_t multi_sizes[] = {2048u, 4096u, 8192u};
    for (uint32_t si = 0;
            si < sizeof(multi_sizes) / sizeof(multi_sizes[0]); ++si) {
        uint32_t bytes = multi_sizes[si];
        uint32_t source_offset = row_base + 0x400u;
        if (source_offset + bytes > asset_bytes)
            return false;
        for (uint32_t sample_index = 0; sample_index < 3u; ++sample_index) {
            pi_raw_sample_t sample = {0};
            uint32_t expected_crc = 0, observed_crc = 0, mismatches = 0;
            uint32_t pre_guard = 0, post_guard = 0;
            bool match = pi_research_compare_transfer(
                reference, dst, cart_base + source_offset, bytes, &sample,
                &expected_crc, &observed_crc, &mismatches,
                &pre_guard, &post_guard);
            all_ok &= match;
            t64_hwtelemetry_logf(
                "PI_SOURCE_ROW,mode=multirow,bytes=%" PRIu32
                ",sample=%" PRIu32 ",source_off=%" PRIu32
                ",source_mod_2k=%" PRIu32
                ",source_end_mod_2k=%" PRIu32
                ",source_rows_touched=%" PRIu32
                ",dst_mod_2k=%" PRIu32
                ",expected_crc=%08" PRIx32
                ",observed_crc=%08" PRIx32
                ",mismatch_bytes=%" PRIu32
                ",pre_guard_changes=%" PRIu32
                ",post_guard_changes=%" PRIu32 ",match=%u"
                ",raw_start_counter=%" PRIu32
                ",raw_issue_counter=%" PRIu32
                ",raw_end_counter=%" PRIu32 "\n",
                bytes, sample_index, source_offset, source_offset & 0x7FFu,
                (source_offset + bytes) & 0x7FFu,
                pi_source_rows_touched(source_offset, bytes),
                PhysicalAddr(dst) & 0x7FFu,
                expected_crc, observed_crc, mismatches,
                pre_guard, post_guard, (unsigned)match,
                sample.issue_pre, sample.issue_post, sample.done);
        }
    }
    return all_ok;
}

bool t64_pi_research_run(bool memory_expanded)
{
    int dfs_status = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base = dfs_status == DFS_ESUCCESS
        ? dfs_rom_addr(PI_CAL_ASSET) : 0u;
    int asset_size = dfs_status == DFS_ESUCCESS
        ? dfs_rom_size(PI_CAL_ASSET) : 0;
    uint32_t minimum_asset_bytes =
        T64_PI_RESEARCH_SCOPE == 1 ? 0x16000u :
        (T64_PI_RESEARCH_SCOPE == 2 ? 0x30000u : 0x6600u);
    if (!base || asset_size < (int)minimum_asset_bytes) {
        t64_hwtelemetry_logf(
            "STATUS,pi_research,failed,asset,dfs=%d,bytes=%d,required=%" PRIu32 "\n",
            dfs_status, asset_size, minimum_asset_bytes);
        return false;
    }

    uint8_t *storage = malloc_uncached(32768u);
    if (!storage) {
        t64_hwtelemetry_logf("STATUS,pi_research,failed,allocation\n");
        return false;
    }

#if T64_PI_RESEARCH_SCOPE == 1
    t64_hwtelemetry_logf(
        "META,schema=18,kind=pi_research,research_revision=3,"
        "scope=sc64_source_row,ticks_per_sec=%" PRIu32
        ",rdram_bytes=%d,expansion_pak=%u\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(),
        (unsigned)memory_expanded);
    t64_hwtelemetry_logf(
        "NOTE,sc64_2k_source_row_is_hypothesis_under_test;"
        "destination_fixed;source_positions_controlled;"
        "64k_decode_boundary_not_crossed;raw_cp0_count_endpoints_preserved\n");

    bool row_ok = pi_research_source_row(storage, base, (uint32_t)asset_size);
    t64_hwtelemetry_logf(
        "STATUS,pi_research_source_row,%s\n", row_ok ? "passed" : "failed");
    t64_hwtelemetry_logf(
        "STATUS,pi_research,%s\n", row_ok ? "passed" : "failed");
    free_uncached(storage);
    return row_ok;
#elif T64_PI_RESEARCH_SCOPE == 2
    t64_hwtelemetry_logf(
        "META,schema=18,kind=pi_research,research_revision=4,"
        "scope=sc64_source_decode_64k,ticks_per_sec=%" PRIu32
        ",rdram_bytes=%d,expansion_pak=%u\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(),
        (unsigned)memory_expanded);
    t64_hwtelemetry_logf(
        "NOTE,sc64_64k_source_decode_caveat_is_hypothesis_under_test;"
        "single_measured_dma_compared_against_non_crossing_stitched_reference;"
        "destination_fixed;raw_cp0_count_endpoints_preserved\n");

    bool decode64k_ok = pi_research_source_decode64k(
        storage, base, (uint32_t)asset_size);
    t64_hwtelemetry_logf(
        "STATUS,pi_research_source_decode64k,%s\n",
        decode64k_ok ? "passed" : "failed");
    t64_hwtelemetry_logf(
        "STATUS,pi_research,%s\n", decode64k_ok ? "passed" : "failed");
    free_uncached(storage);
    return decode64k_ok;
#elif T64_PI_RESEARCH_SCOPE == 3
    t64_hwtelemetry_logf(
        "META,schema=18,kind=pi_research,research_revision=5,"
        "scope=transaction_alignment_repeat,ticks_per_sec=%" PRIu32
        ",rdram_bytes=%d,expansion_pak=%u\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(),
        (unsigned)memory_expanded);
    t64_hwtelemetry_logf(
        "NOTE,alignment_repeat_targets_single_observation_outlier;"
        "bytes=32;samples_per_cell=7;rotated_cell_order=1;"
        "raw_cp0_count_endpoints_preserved\n");

    bool repeat_ok = pi_research_transaction_alignment_repeat(
        storage, base, (uint32_t)asset_size);
    t64_hwtelemetry_logf(
        "STATUS,pi_research_alignment_repeat,%s\n",
        repeat_ok ? "passed" : "failed");
    t64_hwtelemetry_logf(
        "STATUS,pi_research,%s\n", repeat_ok ? "passed" : "failed");
    free_uncached(storage);
    return repeat_ok;
#else
    t64_hwtelemetry_logf(
        "META,schema=18,kind=pi_research,research_revision=2,"
        "scope=rdram_destination_edge+transaction_scale,ticks_per_sec=%" PRIu32
        ",rdram_bytes=%d,expansion_pak=%u\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(),
        (unsigned)memory_expanded);
    t64_hwtelemetry_logf(
        "NOTE,rdram_0x800_destination_edge_is_independent_from_sc64_2k_source_row;"
        "source_fixed_within_row;uncached_destination;guards=16_bytes_each_side;"
        "raw_cp0_count_endpoints_preserved\n");

    bool edge_ok = pi_research_destination_edge(storage, base,
        (uint32_t)asset_size);
    t64_hwtelemetry_logf(
        "STATUS,pi_research_destination_edge,%s\n",
        edge_ok ? "passed" : "failed");

    bool scale_ok = pi_research_transaction_scale(storage, base,
        (uint32_t)asset_size);
    t64_hwtelemetry_logf(
        "STATUS,pi_research_transaction_scale,%s\n",
        scale_ok ? "passed" : "failed");

    bool alignment_ok = pi_research_transaction_alignment(storage, base,
        (uint32_t)asset_size);
    t64_hwtelemetry_logf(
        "STATUS,pi_research_transaction_alignment,%s\n",
        alignment_ok ? "passed" : "failed");

    bool all_ok = edge_ok && scale_ok && alignment_ok;
    t64_hwtelemetry_logf(
        "STATUS,pi_research,%s\n", all_ok ? "passed" : "failed");
    free_uncached(storage);
    return all_ok;
#endif
}
