#include <inttypes.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libdragon.h>
#include <malloc.h>

#include "hardware_telemetry.h"
#if T64_SC64_DEV_RELAUNCH
#include "sc64aux.h"
#endif
#include "rsp/gemv_i4.h"

#ifndef T64_MODEL_FALCON_DECODER
#define T64_MODEL_FALCON_DECODER 0
#endif
#ifndef T64_FALCON_PIN_SLABS
#define T64_FALCON_PIN_SLABS 7u
#endif
#ifndef T64_FALCON_STATUS_INDICATOR
#define T64_FALCON_STATUS_INDICATOR 1u
#endif
#ifndef T64_FALCON_STALL_DIAGNOSTICS
#define T64_FALCON_STALL_DIAGNOSTICS 0u
#endif
#ifndef T64_FALCON_DEV_RELAUNCH
#define T64_FALCON_DEV_RELAUNCH 0u
#endif
#ifndef T64_SC64_DEV_RELAUNCH
#define T64_SC64_DEV_RELAUNCH 0u
#endif
#ifndef T64_SMOL_PROMPT
#define T64_SMOL_PROMPT 0u
#endif
#ifndef T64_SMOL_MAX_NEW
#define T64_SMOL_MAX_NEW 0u
#endif
#ifndef T64_SMOL_PROMPT_TRUNC
#define T64_SMOL_PROMPT_TRUNC 0u
#endif

/* Production (X5V6_PROD) sizes the staging buffer to the measured B1 SRAM payload high-water (29,957 B + 32 B header)
 * plus margin; the default keeps the whole 32 KiB SRAM window. */
#ifndef T64_HW_LOG_BYTES
#define T64_HW_LOG_BYTES 32768u
#endif
#define HW_LOG_BYTES T64_HW_LOG_BYTES
#define HW_HEADER_BYTES 32u
#define HW_LIVE_BYTES T64_HW_LIVE_BYTES
#define HW_LIVE_OFFSET T64_HW_LIVE_OFFSET
#if T64_HW_LOG_BYTES < T64_HW_SRAM_BYTES
#define HW_PAYLOAD_CAP (HW_LOG_BYTES - HW_HEADER_BYTES)
#else
#define HW_PAYLOAD_CAP (T64_HW_PAYLOAD_END - HW_HEADER_BYTES)
#endif
#define HW_RUN_MARKER 0x52554E21u /* RUN! */
#define HW_DONE_MARKER 0x444F4E45u /* DONE */
#define HW_PART_MARKER 0x50415254u /* PART */
#define HW_PI_ASSET_BYTES (1u << 20)
#define HW_SAMPLES 5u
#define HW_CPU_SCRATCH_BYTES (1u << 20)
#define HW_CACHE_WORKSET_BYTES (1u << 15)
#define HW_MODEL_PATH "model_weights.bin"
#define HW_MODEL_MAX_TENSORS 256u
#define HW_MODEL_MAX_SLABS 512u
#define HW_MODEL_BLOCK_SAMPLE_CAP (2u * HW_MODEL_MAX_BLOCK_BYTES)
#define HW_MODEL_SAMPLES 3u
#define HW_MODEL_MAX_BLOCK_BYTES 488448u
#define HW_MODEL_BLOCK_MAX_REQUESTS (HW_MODEL_BLOCK_SAMPLE_CAP / 4096u)
#define HW_MODEL_RSP_ROWS 32u
#define HW_MODEL_RSP_WEIGHT_BYTES (HW_MODEL_RSP_ROWS * 32u)
#define HW_PI_REG(o) (*(volatile uint32_t *)(0xA4600000u + (o)))
#define HW_PI_STATUS HW_PI_REG(0x10)
#define HW_PI_RESET 0x00000001u
#define HW_PI_CLR_INTR 0x00000002u
#define HW_CRASH_PI_TIMEOUT_TICKS ((uint32_t)TICKS_PER_SECOND / 4u)

typedef struct {
    uint32_t offset;
    uint32_t bytes;
    uint16_t tensor;
    uint16_t slab;
} hw_model_slab_t;

static uint8_t hw_model_header[256] __attribute__((aligned(16)));
static uint8_t hw_model_directory[HW_MODEL_MAX_TENSORS * 32u] __attribute__((aligned(16)));
static uint8_t *hw_model_buffer;
static uint32_t hw_model_buffer_bytes;
static uint8_t hw_model_rsp_weights[HW_MODEL_RSP_WEIGHT_BYTES] __attribute__((aligned(16)));
static int16_t hw_model_rsp_activation[64] __attribute__((aligned(16)));
/* gemv_i4v command 0 writes a 32-bit result per row (128 B at 32 rows). */
static uint32_t hw_model_rsp_output[HW_MODEL_RSP_ROWS] __attribute__((aligned(16)));
static uint32_t hw_model_rsp_checksums;

static uint8_t hw_log[HW_LOG_BYTES] __attribute__((aligned(16)));
static uint32_t hw_log_len;
static uint32_t hw_flush_sequence;
static uint32_t hw_live_sequence;
static uint32_t hw_watchdog_sequence;
static bool hw_log_truncated;
static bool hw_truncated_row_written;
static volatile uint32_t hw_sink_u32;
static volatile float hw_sink_f32;

static uint32_t hw_crc32(const uint8_t *data, uint32_t size)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (uint32_t bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
    }
    return ~crc;
}

static void hw_put_be32(uint8_t *p, uint32_t value)
{
    p[0] = (uint8_t)(value >> 24);
    p[1] = (uint8_t)(value >> 16);
    p[2] = (uint8_t)(value >> 8);
    p[3] = (uint8_t)value;
}

static uint32_t hw_get_be32(const uint8_t *p)
{
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 |
        (uint32_t)p[2] << 8 | (uint32_t)p[3];
}

static bool hw_pi_wait_idle_bounded(uint32_t timeout_ticks)
{
    uint32_t start = TICKS_READ();
    while (HW_PI_STATUS & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > timeout_ticks)
            return false;
    }
    return true;
}

static bool hw_crash_sram_write_bounded(const void *src, uint32_t cart_addr,
    uint32_t bytes)
{
    if (!src || !bytes || ((uintptr_t)src & 7u) || (cart_addr & 1u) ||
        (bytes & 1u))
        return false;

    /*
     * Never call dma_write_raw_async() here: libdragon itself performs an
     * unbounded pre-issue PI busy wait.  Exception recovery needs a hard upper
     * bound even when PI is the component that failed.
     */
    HW_PI_STATUS = HW_PI_RESET | HW_PI_CLR_INTR;
    if (!hw_pi_wait_idle_bounded(HW_CRASH_PI_TIMEOUT_TICKS))
        return false;

    data_cache_hit_writeback((void *)src, bytes);
    HW_PI_REG(0x00) = (uint32_t)(uintptr_t)src & 0x1FFFFFFFu;
    HW_PI_REG(0x04) = cart_addr;
    /* RDRAM -> cartridge uses PI_RD_LEN (matches dma_write_raw_async). */
    HW_PI_REG(0x08) = bytes - 1u;

    if (!hw_pi_wait_idle_bounded(HW_CRASH_PI_TIMEOUT_TICKS)) {
        HW_PI_STATUS = HW_PI_RESET | HW_PI_CLR_INTR;
        return false;
    }
    return true;
}

static bool hw_model_pi_start(void *dst, uint32_t pi_address, uint32_t bytes,
    uint32_t *issue_tick)
{
    if (!dst || !bytes || (bytes & 1u) || ((uintptr_t)dst & 7u) || (pi_address & 1u))
        return false;
    while (HW_PI_STATUS & 3u) { }
    data_cache_hit_invalidate(dst, bytes);
    HW_PI_REG(0x00) = (uint32_t)dst & 0x1FFFFFFFu;
    HW_PI_REG(0x04) = pi_address & 0x1FFFFFFFu;
    if (issue_tick) *issue_tick = TICKS_READ();
    HW_PI_REG(0x0C) = bytes - 1u;
    return true;
}

static uint32_t hw_model_pi_wait(void *dst, uint32_t bytes)
{
    while (HW_PI_STATUS & 3u) { }
    uint32_t done = TICKS_READ();
    data_cache_hit_invalidate(dst, bytes);
    return done;
}

static bool hw_model_pi_read(void *dst, uint32_t pi_address, uint32_t bytes)
{
    if (!hw_model_pi_start(dst, pi_address, bytes, NULL)) return false;
    (void)hw_model_pi_wait(dst, bytes);
    return true;
}

void t64_hwtelemetry_init(void)
{
    memset(hw_log, 0, sizeof(hw_log));
    hw_log_len = 0;
    hw_flush_sequence = 0;
    hw_live_sequence = 0;
    hw_watchdog_sequence = 0;
    hw_log_truncated = false;
    hw_truncated_row_written = false;

    if (strncmp(T64_ROM_BUILD_ID, "t64rom1:", 8u) == 0)
        t64_hwtelemetry_logf("META,rom_build_id=%s\n", T64_ROM_BUILD_ID);

    static uint8_t clear_trailer[
        T64_HW_SRAM_BYTES - T64_HW_JOURNAL_OFFSET] __attribute__((aligned(16)));
    memset(clear_trailer, 0, sizeof(clear_trailer));
    data_cache_hit_writeback(clear_trailer, sizeof(clear_trailer));
    dma_write_raw_async(clear_trailer,
        0x08000000u + T64_HW_JOURNAL_OFFSET, sizeof(clear_trailer));
    dma_wait();
}

void t64_hwtelemetry_heartbeat(void)
{
    /*
     * The host watchdog consumes the normal SC64 debug stream passively.
     * Renew only on explicit forward progress, never from a timer interrupt.
     * Keep the message compact because a few long-running physical probes emit
     * heartbeats between PI chunks.
     */
    debugf("T64WATCH,HEARTBEAT,seq=%" PRIu32 "\n", ++hw_watchdog_sequence);
#if T64_SC64_DEV_RELAUNCH
    /* Best-effort cart-side breadcrumb; host supervision does not rely on it. */
    sc64aux_progress();
#endif
}

void t64_hwtelemetry_checkpoint(t64_hw_stage_t stage, uint32_t current,
    uint32_t total, uint32_t detail)
{
    uint8_t live[HW_LIVE_BYTES] __attribute__((aligned(16)));
    memset(live, 0, sizeof(live));
    memcpy(live, "T64LIVE1", 8);
    hw_put_be32(live + 8, ++hw_live_sequence);
    hw_put_be32(live + 12, (uint32_t)stage);
    hw_put_be32(live + 16, current);
    hw_put_be32(live + 20, total);
    hw_put_be32(live + 24, detail);
    hw_put_be32(live + 28, TICKS_READ());
    hw_put_be32(live + 32, hw_flush_sequence);
    hw_put_be32(live + 36, 0u);
    hw_put_be32(live + 40, hw_crc32(live, 40));
    data_cache_hit_writeback(live, sizeof(live));
    dma_write_raw_async(live, 0x08000000u + HW_LIVE_OFFSET, sizeof(live));
    dma_wait();
    t64_hwtelemetry_heartbeat();
}


bool t64_hwtelemetry_crash_record(const exception_t *ex)
{
    /*
     * Version 2 persists libdragon's entire exception register frame.  This is
     * intentionally separate from the 64-byte live checkpoint so a CPU
     * exception does not destroy the last pre-risk breadcrumb.
     *
     * Wire layout:
     *   0..7     magic T64CRSH2
     *   8..59    13 big-endian metadata words
     *   60..603  reg_block_t (native N64 byte order)
     *   604..607 CRC32 over bytes 0..603
     */
    static uint8_t crash[T64_HW_CRASH_BYTES] __attribute__((aligned(16)));
    memset(crash, 0, sizeof(crash));
    memcpy(crash, "T64CRSH2", 8);
    hw_put_be32(crash + 8, 2u);
    hw_put_be32(crash + 12, ex ? (uint32_t)ex->type : 0xFFFFFFFFu);
    hw_put_be32(crash + 16, ex ? (uint32_t)ex->code : 0xFFFFFFFFu);
    hw_put_be32(crash + 20, C0_BADVADDR());
    hw_put_be32(crash + 24, TICKS_READ());
    hw_put_be32(crash + 28, hw_live_sequence);
    hw_put_be32(crash + 32, hw_flush_sequence);
    hw_put_be32(crash + 36, HW_PI_STATUS);
    hw_put_be32(crash + 40, HW_PI_REG(0x00));
    hw_put_be32(crash + 44, HW_PI_REG(0x04));
    hw_put_be32(crash + 48, HW_PI_REG(0x08));
    hw_put_be32(crash + 52, HW_PI_REG(0x0C));
    hw_put_be32(crash + 56, (uint32_t)sizeof(reg_block_t));
    if (ex && ex->regs)
        memcpy(crash + 60, ex->regs, sizeof(reg_block_t));
    hw_put_be32(crash + 604, hw_crc32(crash, 604));

    /*
     * Preserve the pre-reset PI state above, then abort any in-flight cart DMA.
     * Crash persistence itself uses PI to reach SRAM; without this reset an
     * exception taken while PI is wedged can deadlock before the capsule lands.
     */
#if T64_SC64_DEV_RELAUNCH
    sc64aux_prepare_recovery_io();
#else
    HW_PI_STATUS = HW_PI_RESET | HW_PI_CLR_INTR;
#endif

    return hw_crash_sram_write_bounded(
        crash, 0x08000000u + T64_HW_CRASH_OFFSET, sizeof(crash));
}

void t64_hwtelemetry_show_status(const char *phase, uint32_t current, uint32_t total)
{
    console_clear();
    printf("Tensor64 Hardware Benchmark\n\n");
    printf("%s\n", phase ? phase : "Starting");
    if (total)
        printf("Case %" PRIu32 " of %" PRIu32 "\n", current, total);
    printf("\nMeasurements run with video active.\n");
    printf("Screen refresh is outside timed sections.\n");
    console_render();
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_CASE, current, total, 0u);
}

void t64_hwtelemetry_show_substatus(const char *phase, uint32_t current,
    uint32_t total, const char *subphase, uint32_t subcurrent, uint32_t subtotal)
{
    console_clear();
    printf("Tensor64 Hardware Benchmark\n\n");
    printf("%s\n", phase ? phase : "Starting");
    if (total)
        printf("Case %" PRIu32 " of %" PRIu32 "\n", current, total);
    if (subphase)
        printf("%s\n", subphase);
    if (subtotal)
        printf("Sub-step %" PRIu32 " of %" PRIu32 "\n", subcurrent, subtotal);
    printf("\nMeasurements run with video active.\n");
    printf("Screen refresh is outside timed sections.\n");
    console_render();
    t64_hwtelemetry_checkpoint(T64_HW_STAGE_CASE, current, total,
        ((subcurrent & 0xFFFFu) << 16) | (subtotal & 0xFFFFu));
}

void t64_hwtelemetry_logf(const char *fmt, ...)
{
    static const char truncated[] = "T64HW,TRUNCATED,1\n";
    const uint32_t truncated_bytes = (uint32_t)sizeof(truncated) - 1u;
    if (hw_log_truncated || hw_log_len > HW_PAYLOAD_CAP - truncated_bytes) {
        hw_log_truncated = true;
        return;
    }
    uint32_t remaining = HW_PAYLOAD_CAP - hw_log_len;
    uint32_t prefix_cap = remaining - truncated_bytes;
    if (!prefix_cap) {
        hw_log_truncated = true;
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf((char *)hw_log + HW_HEADER_BYTES + hw_log_len,
        prefix_cap + 1u, fmt, ap);
    va_end(ap);
    if (n < 0)
        return;
    {
        /* Failure/completion lines also go to USB so host runners fail fast. */
        const char *line = (const char *)hw_log + HW_HEADER_BYTES + hw_log_len;
        if (!strncmp(line, "ERROR,", 6) || !strncmp(line, "STATUS,", 7))
            debugf("%s", line);
    }
    if ((uint32_t)n > prefix_cap) {
        hw_log_len += prefix_cap;
        hw_log_truncated = true;
    } else {
        hw_log_len += (uint32_t)n;
    }
}

#if defined(X5V6_PROD) && X5V6_PROD
#include "t64_rec.h"
/* Compact record (t64_rec.h) written straight into the payload. A record that does not fit is dropped whole and the
 * log is marked truncated, like logf. */
void t64_hwtelemetry_rec(uint32_t id, const t64_rec_arg *a)
{
    static const char truncated[] = "T64HW,TRUNCATED,1\n";
    const uint32_t truncated_bytes = (uint32_t)sizeof(truncated) - 1u;
    if (hw_log_truncated || hw_log_len > HW_PAYLOAD_CAP - truncated_bytes) {
        hw_log_truncated = true;
        return;
    }
    char *base = (char *)hw_log + HW_HEADER_BYTES + hw_log_len;
    unsigned n = t64_rec_write(base, base + (HW_PAYLOAD_CAP - hw_log_len - truncated_bytes), id, a);
    if (n) hw_log_len += n; else hw_log_truncated = true;
}
#endif

void t64_hwtelemetry_flush(bool complete)
{
    if (hw_log_truncated && !hw_truncated_row_written) {
        static const char truncated[] = "T64HW,TRUNCATED,1\n";
        uint32_t truncated_bytes = (uint32_t)sizeof(truncated) - 1u;
        if (hw_log_len <= HW_PAYLOAD_CAP - truncated_bytes) {
            memcpy(hw_log + HW_HEADER_BYTES + hw_log_len, truncated, truncated_bytes);
            hw_log_len += truncated_bytes;
            hw_truncated_row_written = true;
        }
    }
    uint32_t padded = (HW_HEADER_BYTES + hw_log_len + 15u) & ~15u;
    memcpy(hw_log, "T64HW02\0", 8);
    hw_put_be32(hw_log + 8, hw_log_len);
    hw_put_be32(hw_log + 12, hw_crc32(hw_log + HW_HEADER_BYTES, hw_log_len));
    hw_put_be32(hw_log + 16, HW_PART_MARKER);
    hw_put_be32(hw_log + 20, ++hw_flush_sequence);
    hw_put_be32(hw_log + 24, (uint32_t)TICKS_PER_SECOND);
    hw_put_be32(hw_log + 28, 2u);
    data_cache_hit_writeback(hw_log, padded);
    dma_write_raw_async(hw_log, 0x08000000u, padded);
    dma_wait();

    /* A separate final word distinguishes a completed record from a torn save. */
    /* A truncated log may be durable, but it is never a complete capture. */
    bool capture_complete = complete && !hw_log_truncated;
    uint32_t marker = capture_complete ? HW_DONE_MARKER : HW_RUN_MARKER;
    hw_put_be32(hw_log + 16, marker);
    data_cache_hit_writeback(hw_log + 16, 4);
    dma_write_raw_async(hw_log + 16, 0x08000010u, 4);
    dma_wait();
    if (capture_complete)
        debugf("T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=%" PRIu32 "\n", hw_flush_sequence);
    else if (hw_log_truncated)
        debugf("T64BENCH,SAVE_DMA_COMPLETE,INCOMPLETE_TRUNCATED,seq=%" PRIu32 "\n",
            hw_flush_sequence);
    else
        debugf("T64BENCH,SAVE_DMA_COMPLETE,RUN,seq=%" PRIu32 "\n", hw_flush_sequence);
#if T64_SC64_DEV_RELAUNCH
    sc64aux_finish(capture_complete);
#endif
}

static uint32_t hw_checksum(const uint8_t *bytes, uint32_t length)
{
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < length; ++i)
        h = (h ^ bytes[i]) * 16777619u;
    return h;
}

static uint32_t hw_xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void hw_sort_u32(uint32_t *values, uint32_t count)
{
    for (uint32_t i = 1; i < count; ++i) {
        uint32_t value = values[i], j = i;
        while (j && values[j - 1u] > value) {
            values[j] = values[j - 1u];
            --j;
        }
        values[j] = value;
    }
}

static uint32_t hw_percentile(const uint32_t *sorted, uint32_t count, uint32_t pct)
{
    if (!count) return 0;
    uint32_t index = ((count * pct + 99u) / 100u);
    if (index) --index;
    if (index >= count) index = count - 1u;
    return sorted[index];
}

static uint32_t hw_rate_milli_mb_s(uint32_t bytes, uint64_t ticks)
{
    if (!ticks) return 0;
    return (uint32_t)(((uint64_t)bytes * TICKS_PER_SECOND * 1000u) /
        (ticks * 1000000u));
}

static uint32_t hw_fast_signature(const uint8_t *bytes, uint32_t length, uint32_t seed)
{
    if (!length) return seed;
    seed = (seed ^ bytes[0]) * 16777619u;
    seed = (seed ^ bytes[length >> 1]) * 16777619u;
    seed = (seed ^ bytes[length - 1u]) * 16777619u;
    return seed;
}

#if T64_MODEL_FALCON_DECODER
static hw_model_slab_t hw_model_slabs[HW_MODEL_MAX_SLABS];
static uint32_t hw_model_slab_count;
static uint32_t hw_model_total_bytes;
static uint32_t hw_model_pi_base;
static uint32_t hw_model_tensor1_offset;

static bool hw_model_open(void)
{
    if (dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS) {
        t64_hwtelemetry_logf("MODEL_PI,SKIP,dfs_init_failed\n");
        return false;
    }
    uint32_t dfs_base = dfs_rom_addr(HW_MODEL_PATH);
    int file_bytes = dfs_rom_size(HW_MODEL_PATH);
    if (!dfs_base || file_bytes < 256) {
        t64_hwtelemetry_logf("MODEL_PI,SKIP,model_weights_missing,%08" PRIx32 ",%d\n",
            dfs_base, file_bytes);
        return false;
    }
    hw_model_pi_base = (dfs_base | 0x10000000u) & 0x1FFFFFFFu;
    if (!hw_model_pi_read(hw_model_header, hw_model_pi_base, sizeof(hw_model_header))) {
        t64_hwtelemetry_logf("MODEL_PI,SKIP,header_dma_failed\n");
        return false;
    }
    if (memcmp(hw_model_header, "T64FHM01", 8) != 0) {
        t64_hwtelemetry_logf("MODEL_PI,SKIP,bad_pack_magic\n");
        return false;
    }
    uint32_t declared_bytes = hw_get_be32(hw_model_header + 12);
    uint32_t dir_offset = hw_get_be32(hw_model_header + 52);
    uint32_t tensor_count = hw_get_be32(hw_model_header + 56);
    if (declared_bytes != (uint32_t)file_bytes || tensor_count < 2u ||
        tensor_count > HW_MODEL_MAX_TENSORS ||
        (uint64_t)dir_offset + (uint64_t)tensor_count * 32u > declared_bytes ||
        dir_offset & 15u) {
        t64_hwtelemetry_logf("MODEL_PI,SKIP,bad_pack_layout,%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
            declared_bytes, dir_offset, tensor_count);
        return false;
    }
    uint32_t dir_bytes = tensor_count * 32u;
    if (!hw_model_pi_read(hw_model_directory, hw_model_pi_base + dir_offset, dir_bytes)) {
        t64_hwtelemetry_logf("MODEL_PI,SKIP,directory_dma_failed\n");
        return false;
    }

    hw_model_slab_count = 0;
    hw_model_tensor1_offset = 0;
    uint32_t tensor0_count = hw_get_be32(hw_model_directory + 12);
    /* Match production: all layer tensors in order, followed by unpinned vocab slabs. */
    for (uint32_t pass = 0; pass < 2u; ++pass) {
        for (uint32_t ti = 0; ti < tensor_count; ++ti) {
            if ((pass == 0u && ti == 0u) || (pass == 1u && ti != 0u)) continue;
            const uint8_t *entry = hw_model_directory + ti * 32u;
            uint32_t slabs = hw_get_be32(entry + 12);
            uint32_t offset = hw_get_be32(entry + 16);
            uint32_t bytes = hw_get_be32(entry + 20);
            if (!slabs || !bytes || (offset & 15u) || (bytes & 15u) ||
                bytes > HW_MODEL_MAX_BLOCK_BYTES ||
                (uint64_t)offset + (uint64_t)slabs * bytes > declared_bytes) {
                t64_hwtelemetry_logf("MODEL_PI,SKIP,bad_tensor_entry,%" PRIu32 "\n", ti);
                return false;
            }
            if (ti == 1u) hw_model_tensor1_offset = offset;
            for (uint32_t si = 0; si < slabs; ++si) {
                /* The decoder pins vocab slabs [0,7) in RDRAM and streams the rest. */
                if (ti == 0u && si < T64_FALCON_PIN_SLABS) continue;
                if (hw_model_slab_count >= HW_MODEL_MAX_SLABS) {
                    t64_hwtelemetry_logf("MODEL_PI,SKIP,too_many_slabs,%" PRIu32 "\n",
                        hw_model_slab_count);
                    return false;
                }
                hw_model_slabs[hw_model_slab_count++] = (hw_model_slab_t) {
                    .offset = offset + si * bytes,
                    .bytes = bytes,
                    .tensor = (uint16_t)ti,
                    .slab = (uint16_t)si
                };
            }
        }
    }
    if (!hw_model_tensor1_offset || !hw_model_slab_count ||
        tensor0_count <= T64_FALCON_PIN_SLABS) {
        t64_hwtelemetry_logf("MODEL_PI,SKIP,missing_decode_slabs\n");
        return false;
    }
    hw_model_total_bytes = declared_bytes;
    t64_hwtelemetry_logf("MODEL_PI,PACK,bytes=%" PRIu32 ",tensors=%" PRIu32
        ",stream_slabs=%" PRIu32 ",tensor1_offset=%" PRIu32
        ",tensor0_pin_slabs=%u\n", declared_bytes, tensor_count,
        hw_model_slab_count, hw_model_tensor1_offset, (unsigned)T64_FALCON_PIN_SLABS);

    for (uint32_t i = 0; i < 64u; ++i)
        hw_model_rsp_activation[i] = (int16_t)((int32_t)(i * 73u % 2047u) - 1023);
    if (!hw_model_pi_read(hw_model_rsp_weights, hw_model_pi_base + hw_model_tensor1_offset,
        sizeof(hw_model_rsp_weights))) {
        t64_hwtelemetry_logf("MODEL_PI,SKIP,rsp_fixture_dma_failed\n");
        return false;
    }
    data_cache_hit_writeback(hw_model_rsp_weights, sizeof(hw_model_rsp_weights));
    data_cache_hit_writeback(hw_model_rsp_activation, sizeof(hw_model_rsp_activation));
    t64_hwtelemetry_logf("MODEL_PI,RSP_FIXTURE,rows=%u,weight_bytes=%u,traffic_bytes_per_weight_byte=1\n",
        HW_MODEL_RSP_ROWS, HW_MODEL_RSP_WEIGHT_BYTES);
    return true;
}

static bool hw_model_block_case(uint32_t bytes, uint32_t pattern, uint32_t traffic,
    uint32_t sample)
{
    uint32_t transfer_count = hw_model_buffer_bytes / bytes;
    if (!transfer_count || transfer_count > HW_MODEL_BLOCK_MAX_REQUESTS) {
        t64_hwtelemetry_logf("PI_BLOCK,ERROR,buffer_capacity,%" PRIu32 ",%" PRIu32 "\n",
            bytes, hw_model_buffer_bytes);
        return false;
    }
    uint32_t sample_bytes = transfer_count * bytes;
    uint32_t pi_ticks[HW_MODEL_BLOCK_MAX_REQUESTS];
    uint32_t combined_ticks[HW_MODEL_BLOCK_MAX_REQUESTS];
    uint32_t done = 0, seed = 0x6D2B79F5u ^ (bytes * 33u) ^ (sample * 0x9E3779B9u);
    uint64_t sum_pi_ticks = 0, sum_exposed_ticks = 0, sum_rsp_ticks = 0;
    uint64_t case_start = TICKS_READ();
    uint32_t cursor = sample * bytes;
    uint32_t max_offset = hw_model_total_bytes - bytes;
    for (uint32_t i = 0; i < transfer_count; ++i) {
        uint32_t src_offset;
        if (pattern == 0u) {
            if ((uint64_t)cursor + bytes > hw_model_total_bytes) cursor = 0;
            src_offset = cursor;
            cursor += bytes;
        } else {
            uint32_t slots = max_offset / 16u + 1u;
            src_offset = (hw_xorshift32(&seed) % slots) * 16u;
        }
        uint8_t *dst = hw_model_buffer + done;
        uint32_t start;
        if (!hw_model_pi_start(dst, hw_model_pi_base + src_offset, bytes, &start)) {
            t64_hwtelemetry_logf("PI_BLOCK,ERROR,bad_dma_args,%" PRIu32 ",%" PRIu32 "\n",
                bytes, src_offset);
            return false;
        }
        uint32_t rsp_start = TICKS_READ();
        if (traffic) {
            data_cache_hit_invalidate(hw_model_rsp_output, sizeof(hw_model_rsp_output));
            uint32_t commands = (bytes * 3u / 4u + HW_MODEL_RSP_WEIGHT_BYTES - 1u) /
                HW_MODEL_RSP_WEIGHT_BYTES;
            for (uint32_t j = 0; j < commands; ++j)
                gemv_i4v_submit(hw_model_rsp_weights, hw_model_rsp_activation,
                    (uint16_t *)hw_model_rsp_output, HW_MODEL_RSP_ROWS);
        }
        uint32_t rsp_submit_done = TICKS_READ();
        uint32_t pi_done = hw_model_pi_wait(dst, bytes);
        sum_exposed_ticks += pi_done - rsp_submit_done;
        if (traffic) rspq_wait();
        uint32_t combined_done = TICKS_READ();
        if (traffic) sum_rsp_ticks += combined_done - rsp_start;
        pi_ticks[i] = pi_done - start;
        combined_ticks[i] = combined_done - start;
        sum_pi_ticks += pi_ticks[i];
        done += bytes;
    }
    uint64_t case_ticks = TICKS_READ() - case_start;
    uint32_t checksum = hw_checksum(hw_model_buffer, sample_bytes);
    data_cache_hit_invalidate(hw_model_rsp_output, sizeof(hw_model_rsp_output));
    hw_model_rsp_checksums ^= hw_model_rsp_output[sample % HW_MODEL_RSP_ROWS];
    hw_sort_u32(pi_ticks, transfer_count);
    hw_sort_u32(combined_ticks, transfer_count);
    uint32_t last = transfer_count - 1u;
    t64_hwtelemetry_logf("PI_BLOCK,%s,%s,%" PRIu32 ",%" PRIu32 ",%" PRIu32
        ",%" PRIu32 ",%" PRIu32 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
        ",%u,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
        ",%08" PRIx32 "\n",
        pattern ? "random_uniform" : "sequential", traffic ? "rsp" : "idle_vi",
        bytes, sample, hw_model_buffer_bytes, sample_bytes,
        transfer_count, sum_pi_ticks, case_ticks, sum_exposed_ticks, sum_rsp_ticks,
        (unsigned)(traffic == 0u),
        traffic == 0u ? hw_rate_milli_mb_s(sample_bytes, sum_pi_ticks) : 0u,
        hw_rate_milli_mb_s(sample_bytes, case_ticks),
        pi_ticks[0], hw_percentile(pi_ticks, transfer_count, 50u),
        hw_percentile(pi_ticks, transfer_count, 95u), pi_ticks[last],
        combined_ticks[0], hw_percentile(combined_ticks, transfer_count, 50u),
        hw_percentile(combined_ticks, transfer_count, 95u),
        combined_ticks[last], checksum);
    return true;
}

static bool hw_model_transfer(uint32_t offset, uint32_t bytes, uint32_t traffic,
    uint32_t *signature_out, uint32_t *pi_tick_out, uint32_t *combined_tick_out,
    uint64_t *exposed_ticks, uint64_t *rsp_ticks)
{
    uint32_t start;
    if (!hw_model_pi_start(hw_model_buffer, hw_model_pi_base + offset, bytes,
        &start)) {
        *pi_tick_out = *combined_tick_out = 0;
        return false;
    }
    uint32_t rsp_start = TICKS_READ();
    if (traffic) {
        data_cache_hit_invalidate(hw_model_rsp_output, sizeof(hw_model_rsp_output));
        uint32_t commands = (bytes * 3u / 4u + HW_MODEL_RSP_WEIGHT_BYTES - 1u) /
            HW_MODEL_RSP_WEIGHT_BYTES;
        for (uint32_t j = 0; j < commands; ++j)
            gemv_i4v_submit(hw_model_rsp_weights, hw_model_rsp_activation,
                (uint16_t *)hw_model_rsp_output, HW_MODEL_RSP_ROWS);
    }
    uint32_t rsp_submit_done = TICKS_READ();
    uint32_t pi_done = hw_model_pi_wait(hw_model_buffer, bytes);
    *exposed_ticks += pi_done - rsp_submit_done;
    if (traffic) rspq_wait();
    uint32_t combined_done = TICKS_READ();
    if (traffic) *rsp_ticks += combined_done - rsp_start;
    if (traffic) data_cache_hit_invalidate(hw_model_rsp_output, sizeof(hw_model_rsp_output));
    *pi_tick_out = pi_done - start;
    *combined_tick_out = combined_done - start;
    *signature_out = hw_fast_signature(hw_model_buffer, bytes, 2166136261u);
    return true;
}

static bool hw_model_descriptor_case(uint32_t random_order, uint32_t traffic)
{
    static hw_model_slab_t order[HW_MODEL_MAX_SLABS];
    uint32_t pi_ticks[HW_MODEL_MAX_SLABS], combined_ticks[HW_MODEL_MAX_SLABS];
    uint32_t count = hw_model_slab_count;
    if (!count || count > HW_MODEL_MAX_SLABS) return false;
    memcpy(order, hw_model_slabs, count * sizeof(order[0]));
    if (random_order) {
        uint32_t seed = 0x4E363452u;
        for (uint32_t i = count - 1u; i > 0; --i) {
            uint32_t j = hw_xorshift32(&seed) % (i + 1u);
            hw_model_slab_t tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }
    }
    uint64_t bytes = 0, sum_pi_ticks = 0, sum_exposed_ticks = 0, sum_rsp_ticks = 0;
    uint32_t checksum = 2166136261u;
    uint64_t case_start = TICKS_READ();
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t pi_ticks_one, combined_one, signature;
        if (!hw_model_transfer(order[i].offset, order[i].bytes, traffic,
            &signature, &pi_ticks_one, &combined_one, &sum_exposed_ticks, &sum_rsp_ticks)) {
            t64_hwtelemetry_logf("PI_DECODE_SLABS,ERROR,dma_start,%s,%s,index=%" PRIu32 "\n",
                random_order ? "seeded_permutation" : "falcon_layer_then_head_order",
                traffic ? "rsp" : "idle_vi", i);
            return false;
        }
        pi_ticks[i] = pi_ticks_one;
        combined_ticks[i] = combined_one;
        sum_pi_ticks += pi_ticks_one;
        bytes += order[i].bytes;
        checksum = (checksum ^ signature ^ order[i].offset ^ order[i].bytes) * 16777619u;
    }
    uint64_t case_ticks = TICKS_READ() - case_start;
    hw_sort_u32(pi_ticks, count);
    hw_sort_u32(combined_ticks, count);
    uint32_t pi_last = pi_ticks[0], combined_last = combined_ticks[0];
    for (uint32_t i = 1; i < count; ++i) {
        pi_last = pi_ticks[i];
        combined_last = combined_ticks[i];
    }
    t64_hwtelemetry_logf("PI_DECODE_SLABS,%s,%s,%" PRIu32 ",%" PRIu64
        ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%u,%" PRIu32 ",%" PRIu32
        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
        ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
        random_order ? "seeded_permutation" : "falcon_layer_then_head_order",
        traffic ? "rsp" : "idle_vi", count, bytes, sum_pi_ticks,
        case_ticks, sum_exposed_ticks, sum_rsp_ticks, (unsigned)(traffic == 0u),
        traffic == 0u ? hw_rate_milli_mb_s((uint32_t)bytes, sum_pi_ticks) : 0u,
        hw_rate_milli_mb_s((uint32_t)bytes, case_ticks),
        pi_ticks[0], hw_percentile(pi_ticks, count, 50u),
        hw_percentile(pi_ticks, count, 95u), pi_last,
        combined_ticks[0], hw_percentile(combined_ticks, count, 50u),
        hw_percentile(combined_ticks, count, 95u), combined_last, checksum);
    return true;
}

static bool hw_model_pi_suite(void *pi_buffer, uint32_t pi_buffer_bytes)
{
    /* The decoder initialized rspq and this overlay before reaching the capture. */
    gemv_i4v_init();
    if (!pi_buffer || ((uintptr_t)pi_buffer & 15u) ||
        pi_buffer_bytes < HW_MODEL_MAX_BLOCK_BYTES) {
        t64_hwtelemetry_logf("MODEL_PI,SKIP,invalid_ring_buffer,%" PRIu32 "\n",
            pi_buffer_bytes);
        return false;
    }
    hw_model_buffer = pi_buffer;
    hw_model_buffer_bytes = pi_buffer_bytes;
    if (!hw_model_open()) return false;
    static const uint32_t block_sizes[] = {4096u, 16384u, 65536u, 262144u, HW_MODEL_MAX_BLOCK_BYTES};
    t64_hwtelemetry_logf("PI_FIELDS,pattern,traffic,block_bytes,sample,target_bytes,actual_bytes,requests,sum_issue_to_observed_done_ticks,wall_ticks,exposed_ticks,rsp_submit_to_drain_ticks,pi_service_rate_valid,pi_service_rate_MB_s_milli,wall_rate_MB_s_milli,observed_min,observed_median,observed_p95,observed_max,final_min,final_median,final_p95,final_max,checksum_fnv1a32\n");
    t64_hwtelemetry_logf("PI_DECODE_FIELDS,order,traffic,slab_count,bytes,sum_issue_to_observed_done_ticks,wall_ticks,exposed_ticks,rsp_submit_to_drain_ticks,pi_service_rate_valid,pi_service_rate_MB_s_milli,wall_rate_MB_s_milli,observed_min,observed_median,observed_p95,observed_max,final_min,final_median,final_p95,final_max,checksum_fnv1a32\n");
    t64_hwtelemetry_logf("NOTE,pattern=sequential|random_uniform;traffic=idle_vi|rsp;rates_are_milli_decimal_MB_s;checksum=FNV1a32\n");
    t64_hwtelemetry_logf("NOTE,PI service rate is valid only without RSP submission; overlap completion intervals include CPU command-submission time; 23.8 MiB_s USB_load is separate; planning threshold=24.000 MB_s decimal\n");
    t64_hwtelemetry_logf("PI_CONFIG,dom1_lat=%" PRIu32 ",dom1_pwd=%" PRIu32
        ",dom1_pgs=%" PRIu32 ",dom1_rls=%" PRIu32
        ",vi=console_scanout,seed=0x4E363452\n",
        (*(volatile uint32_t *)0xA4600014u) & 0xFFu,
        (*(volatile uint32_t *)0xA4600018u) & 0xFFu,
        (*(volatile uint32_t *)0xA460001Cu) & 0x0Fu,
        (*(volatile uint32_t *)0xA4600020u) & 0x03u);
    bool cases_ok = true;
    for (uint32_t block = 0; block < sizeof(block_sizes) / sizeof(block_sizes[0]); ++block)
        for (uint32_t pattern = 0; pattern < 2u; ++pattern)
            for (uint32_t traffic = 0; traffic < 2u; ++traffic)
                for (uint32_t sample = 0; sample < HW_MODEL_SAMPLES; ++sample)
                    if (!hw_model_block_case(block_sizes[block], pattern, traffic, sample))
                        cases_ok = false;
    t64_hwtelemetry_flush(false);
    if (!hw_model_descriptor_case(0u, 0u)) cases_ok = false;
    if (!hw_model_descriptor_case(1u, 0u)) cases_ok = false;
    t64_hwtelemetry_flush(false);
    if (!hw_model_descriptor_case(0u, 1u)) cases_ok = false;
    if (!hw_model_descriptor_case(1u, 1u)) cases_ok = false;
    t64_hwtelemetry_logf("STATUS,model_pi_suite,%s,rsp_checksum=%08" PRIx32 "\n",
        cases_ok ? "passed" : "incomplete", hw_model_rsp_checksums);
    hw_model_buffer = NULL;
    hw_model_buffer_bytes = 0;
    return cases_ok;
}
#endif

static uint32_t hw_cpu_integer(uint32_t count, uint32_t mode)
{
    uint32_t a = 0x1234567u, b = 0x7654321u;
    for (uint32_t i = 0; i < count; ++i) {
        if (mode == 0) a = a + (b ^ i);
        else if (mode == 1) a = a * 33u + (b ^ i);
        else if (mode == 2) a = (a >> 3) | (a << 29);
        else a += (i & 1u) ? b : (b ^ i);
    }
    hw_sink_u32 = a;
    return a;
}

static uint32_t hw_cpu_float(uint32_t count, uint32_t mode)
{
    float a0 = 1.125f, a1 = 1.375f, a2 = 1.625f, a3 = 1.875f;
    if (mode == 0) {
        for (uint32_t i = 0; i < count; ++i) {
            a0 += 0.0001f; a1 += 0.0002f; a2 += 0.0003f; a3 += 0.0004f;
        }
    } else if (mode == 1) {
        for (uint32_t i = 0; i < count; ++i) {
            a0 *= 0.999999f; a1 *= 0.999998f;
            a2 *= 0.999997f; a3 *= 0.999996f;
        }
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            a0 = a0 * 0.999999f + 0.000001f;
            a1 = a1 * 0.999998f + 0.000002f;
            a2 = a2 * 0.999997f + 0.000003f;
            a3 = a3 * 0.999996f + 0.000004f;
        }
    }
    hw_sink_f32 = a0 + a1 + a2 + a3;
    union { float f; uint32_t u; } bits0 = { .f = a0 }, bits1 = { .f = a1 };
    union { float f; uint32_t u; } bits2 = { .f = a2 }, bits3 = { .f = a3 };
    return bits0.u ^ bits1.u ^ bits2.u ^ bits3.u;
}

static void hw_cpu_suite(void)
{
    static const char *const names[] = {"int_add_xor", "int_mul", "rotate", "branch_mix"};
    for (uint32_t mode = 0; mode < 4; ++mode) {
        for (uint32_t sample = 0; sample < HW_SAMPLES; ++sample) {
            uint32_t start = TICKS_READ();
            uint32_t checksum = hw_cpu_integer(300000u, mode);
            uint32_t ticks = TICKS_READ() - start;
            t64_hwtelemetry_logf("CPU,%s,%" PRIu32 ",300000,%" PRIu32 ",%08" PRIx32 "\n",
                names[mode], sample, ticks, checksum);
        }
    }
    static const char *const fp_names[] = {"fpadd_x4", "fpmul_x4", "fpmul_add_x4"};
    for (uint32_t mode = 0; mode < 3; ++mode) {
        for (uint32_t sample = 0; sample < HW_SAMPLES; ++sample) {
            uint32_t start = TICKS_READ();
            uint32_t checksum = hw_cpu_float(100000u, mode);
            uint32_t ticks = TICKS_READ() - start;
            t64_hwtelemetry_logf("CPU,%s,%" PRIu32 ",100000,%" PRIu32 ",%08" PRIx32 "\n",
                fp_names[mode], sample, ticks, checksum);
        }
    }
}

static bool hw_memory_suite(void)
{
    uint8_t *src = malloc_uncached(HW_CPU_SCRATCH_BYTES);
    uint8_t *dst = malloc_uncached(HW_CPU_SCRATCH_BYTES);
    uint8_t *cached = malloc(HW_CACHE_WORKSET_BYTES);
    if (!src || !dst || !cached) {
        t64_hwtelemetry_logf("MEMORY,SKIP,allocation_failed\n");
        if (src) free_uncached(src);
        if (dst) free_uncached(dst);
        free(cached);
        t64_hwtelemetry_logf("STATUS,memory_suite,failed\n");
        return false;
    }
    for (uint32_t i = 0; i < HW_CPU_SCRATCH_BYTES; ++i) {
        src[i] = (uint8_t)(i * 37u + (i >> 8));
        dst[i] = 0;
    }
    for (uint32_t i = 0; i < HW_CACHE_WORKSET_BYTES; ++i)
        cached[i] = src[i];
    static const uint32_t sizes[] = {4096u, 16384u, 65536u, 262144u, 1048576u};
    for (uint32_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        uint32_t n = sizes[si];
        for (uint32_t mode = 0; mode < 4; ++mode) {
            for (uint32_t sample = 0; sample < HW_SAMPLES; ++sample) {
                uint32_t start = TICKS_READ();
                uint32_t checksum = 2166136261u;
                if (mode == 0) {
                    volatile uint8_t *read_src = src;
                    for (uint32_t rep = 0; rep < 4; ++rep)
                        for (uint32_t i = 0; i < n; ++i) checksum += read_src[i];
                } else if (mode == 1) {
                    volatile uint8_t *write_dst = dst;
                    for (uint32_t rep = 0; rep < 4; ++rep)
                        for (uint32_t i = 0; i < n; ++i) write_dst[i] = (uint8_t)(src[i] + rep);
                    checksum = hw_checksum(dst, n);
                } else if (mode == 2) {
                    for (uint32_t rep = 0; rep < 4; ++rep)
                        memcpy(dst, src, n);
                    checksum = hw_checksum(dst, n);
                } else {
                    for (uint32_t rep = 0; rep < 4; ++rep)
                        for (uint32_t i = 0; i < n; i += 64u) checksum = (checksum ^ src[i]) * 16777619u;
                }
                uint32_t ticks = TICKS_READ() - start;
                t64_hwtelemetry_logf("MEM,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",4,%" PRIu32 ",%08" PRIx32 "\n",
                    n, mode, sample, ticks, checksum);
            }
        }
    }
    /*
     * Cached-hot versus cache-bypassing reads across a bounded working-set
     * curve. Keep stride and repetition count fixed so working-set size is the
     * independent variable.
     */
    static const uint32_t cache_sizes[] = {
        2048u, 4096u, 8192u, 16384u, 32768u
    };
    for (uint32_t si = 0; si < sizeof(cache_sizes) / sizeof(cache_sizes[0]); ++si) {
        uint32_t n = cache_sizes[si];
        for (uint32_t sample = 0; sample < HW_SAMPLES; ++sample) {
            uint32_t sum = 0;
            uint32_t start = TICKS_READ();
            for (uint32_t rep = 0; rep < 256u; ++rep)
                for (uint32_t i = 0; i < n; i += 16u) sum += cached[i];
            uint32_t hot_ticks = TICKS_READ() - start;
            start = TICKS_READ();
            for (uint32_t rep = 0; rep < 256u; ++rep)
                for (uint32_t i = 0; i < n; i += 16u) sum += src[i];
            uint32_t uncached_ticks = TICKS_READ() - start;
            t64_hwtelemetry_logf(
                "CACHE_CURVE,working_set_bytes=%" PRIu32
                ",stride_bytes=16,repetitions=256,sample=%" PRIu32
                ",cached_ticks=%" PRIu32 ",uncached_ticks=%" PRIu32
                ",checksum=%08" PRIx32 "\n",
                n, sample, hot_ticks, uncached_ticks, sum);
        }
    }
    free_uncached(src);
    free_uncached(dst);
    free(cached);
    t64_hwtelemetry_logf("STATUS,memory_suite,passed\n");
    return true;
}

static bool hw_pi_overlap_suite(void)
{
    int ret = dfs_init(DFS_DEFAULT_LOCATION);
    if (ret != DFS_ESUCCESS) {
        t64_hwtelemetry_logf("PI_OVERLAP,SKIP,dfs_init,%d\n", ret);
        return false;
    }
    uint32_t base = dfs_rom_addr("pi_blob.bin");
    int asset_size = dfs_rom_size("pi_blob.bin");
    if (base == 0 || asset_size < (int)HW_PI_ASSET_BYTES) {
        t64_hwtelemetry_logf("PI_OVERLAP,SKIP,asset_missing,%08" PRIx32 ",%d\n", base, asset_size);
        return false;
    }
    uint8_t *buffer = malloc_uncached(HW_PI_ASSET_BYTES);
    if (!buffer) {
        t64_hwtelemetry_logf("PI_OVERLAP,SKIP,allocation_failed\n");
        return false;
    }
    for (uint32_t sample = 0; sample < HW_SAMPLES; ++sample) {
        uint32_t start = TICKS_READ();
        dma_read_async(buffer, base, HW_PI_ASSET_BYTES);
        uint32_t submit_done = TICKS_READ();
        uint32_t cpu = hw_cpu_integer(300000u, 1);
        uint32_t compute_done = TICKS_READ();
        dma_wait();
        uint32_t done = TICKS_READ();
        t64_hwtelemetry_logf("OVERLAP,pi1m_cpu_intmul,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 ",%08" PRIx32 "\n",
            sample, submit_done - start, compute_done - submit_done,
            done - start, hw_checksum(buffer, HW_PI_ASSET_BYTES), cpu);
    }
    free_uncached(buffer);
    t64_hwtelemetry_logf("STATUS,pi_overlap_suite,passed\n");
    return true;
}

static bool hw_pi_alignment_suite(void)
{
    const uint32_t sizes[] = {4096u, 16384u};
    const uint32_t aligns[] = {0u, 1u, 2u, 3u, 8u, 15u};
    int ret = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base = ret == DFS_ESUCCESS ? dfs_rom_addr("pi_blob.bin") : 0;
    int asset_size = ret == DFS_ESUCCESS ? dfs_rom_size("pi_blob.bin") : 0;
    if (base == 0 || asset_size < (int)HW_PI_ASSET_BYTES) {
        t64_hwtelemetry_logf("PI_ALIGN,SKIP,asset_or_dfs,%d,%08" PRIx32 ",%d\n", ret, base, asset_size);
        return false;
    }
    uint8_t *allocation = malloc_uncached(16384u + 16u);
    if (!allocation) {
        t64_hwtelemetry_logf("PI_ALIGN,SKIP,allocation_failed\n");
        return false;
    }
    for (uint32_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        uint32_t bytes = sizes[si];
        for (uint32_t ai = 0; ai < sizeof(aligns) / sizeof(aligns[0]); ++ai) {
            for (uint32_t sample = 0; sample < HW_SAMPLES; ++sample) {
                uint32_t src_offset = aligns[ai];
                uint32_t dst_index = (ai + sample * 2u) % 6u;
                uint32_t pi_parity = (base + src_offset) & 1u;
                while ((aligns[dst_index] & 1u) != pi_parity)
                    dst_index = (dst_index + 1u) % 6u;
                uint32_t dst_offset = aligns[dst_index];
                uint8_t *dst = allocation + dst_offset;
                uint32_t start = TICKS_READ();
                dma_read(dst, base + src_offset, bytes);
                uint32_t ticks = TICKS_READ() - start;
                t64_hwtelemetry_logf("PI_ALIGN,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
                    bytes, src_offset, dst_offset, sample, ticks, hw_checksum(dst, bytes));
            }
        }
    }
    free_uncached(allocation);
    t64_hwtelemetry_logf("STATUS,pi_alignment_suite,passed\n");
    return true;
}

bool t64_hwtelemetry_run(bool memory_expanded)
{
    t64_hwtelemetry_logf("META,schema=2,source=physical-capable-rom,save_id=NZL,ticks_per_sec=%" PRIu32 ",rdram_bytes=%d,expansion_pak=%u,libdragon=e356bf3,gcc=%s\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(), (unsigned)memory_expanded, __VERSION__);
    t64_hwtelemetry_logf("NOTE,CP0_Count_elapsed_ticks_not_retired_instructions;timings_are_console_guest_counts_not_host_time\n");
    t64_hwtelemetry_logf("NOTE,cache_modes_are_inferred_from_cached_malloc_vs_malloc_uncached;no_hardware_hit_counters\n");
    t64_hwtelemetry_logf("CPU_FIELDS,kind,sample,iterations,ticks,checksum;fp_kinds_use_4_independent_accumulators\nMEM_FIELDS,bytes,mode(0=uncached_read,1=uncached_write,2=uncached_copy,3=uncached_stride64),sample,repeats,ticks,checksum\nPI_ALIGN_FIELDS,bytes,rom_source_byte_offset,destination_byte_offset,sample,ticks,checksum\n");
    hw_cpu_suite();
    t64_hwtelemetry_flush(false);
    bool memory_ok = hw_memory_suite();
    t64_hwtelemetry_flush(false);
    bool overlap_ok = hw_pi_overlap_suite();
    bool alignment_ok = hw_pi_alignment_suite();
    t64_hwtelemetry_logf("STATUS,overall,%s\n",
        memory_ok && overlap_ok && alignment_ok ? "passed" : "incomplete");
    t64_hwtelemetry_flush(false);
    return memory_ok && overlap_ok && alignment_ok;
}

bool t64_hwtelemetry_run_model_pi(bool memory_expanded, void *pi_buffer,
    uint32_t pi_buffer_bytes)
{
#if T64_MODEL_FALCON_DECODER
    uint32_t lat = (*(volatile uint32_t *)0xA4600014u) & 0xFFu;
    uint32_t pwd = (*(volatile uint32_t *)0xA4600018u) & 0xFFu;
    uint32_t pgs = (*(volatile uint32_t *)0xA460001Cu) & 0x0Fu;
    uint32_t rls = (*(volatile uint32_t *)0xA4600020u) & 0x03u;
    t64_hwtelemetry_logf("META,schema=3,source=Falcon-H1-real-pack-PI-capture,save_id=NZL,ticks_per_sec=%" PRIu32
        ",rdram_bytes=%d,expansion_pak=%u,libdragon=e356bf3,gcc=%s,sc64_firmware=manual"
        ",dom1_lat=%" PRIu32 ",dom1_pwd=%" PRIu32 ",dom1_pgs=%" PRIu32 ",dom1_rls=%" PRIu32
        ",vi=console_scanout,smol_prompt=%u,smol_max_new=%u"
        ",smol_prompt_trunc=%u,falcon_pin_slabs=%u,status_indicator=%u"
        ",stall_diagnostics=%u,dev_relaunch=%u\n",
        (uint32_t)TICKS_PER_SECOND, get_memory_size(), (unsigned)memory_expanded,
        __VERSION__, lat, pwd, pgs, rls, (unsigned)T64_SMOL_PROMPT, (unsigned)T64_SMOL_MAX_NEW,
        (unsigned)T64_SMOL_PROMPT_TRUNC, (unsigned)T64_FALCON_PIN_SLABS,
        (unsigned)T64_FALCON_STATUS_INDICATOR, (unsigned)T64_FALCON_STALL_DIAGNOSTICS,
        (unsigned)T64_FALCON_DEV_RELAUNCH);
    t64_hwtelemetry_logf("NOTE,includes_actual_Falcon_decode_then_controlled_PI_sweeps;PI_is_cart_ROM_to_RDRAM_not_microSD_or_USB_load\n");
    t64_hwtelemetry_logf("NOTE,23.8_MiB_s_USB_figure_is_not_PI_measurement;24_MB_s_planning_case_is_decimal\n");
    t64_hwtelemetry_logf("NOTE,VI_scanout_stays_enabled_on_the_static_telemetry_screen_for_controlled_sweeps\n");
    console_clear();
    printf("FALCON PI TELEMETRY\nThe model pack is being read from cartridge ROM.\nKeep the console connected to a display.\n\nPI sweeps run with VI scanout active.\n");
    console_render();
    bool pi_ok = hw_model_pi_suite(pi_buffer, pi_buffer_bytes);
    bool ok = pi_ok;
    t64_hwtelemetry_logf("STATUS,model_pi_overall,%s\n", ok ? "passed" : "incomplete");
    t64_hwtelemetry_flush(false);
    return ok;
#else
    (void)memory_expanded;
    (void)pi_buffer;
    (void)pi_buffer_bytes;
    t64_hwtelemetry_logf("STATUS,model_pi_overall,skipped,requires_MODEL_FALCON_DECODER\n");
    return false;
#endif
}
