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

#define HW_LOG_BYTES 32768u
#define HW_HEADER_BYTES 32u
#define HW_PAYLOAD_CAP (HW_LOG_BYTES - HW_HEADER_BYTES)
#define HW_RUN_MARKER 0x52554E21u /* RUN! */
#define HW_DONE_MARKER 0x444F4E45u /* DONE */
#define HW_PART_MARKER 0x50415254u /* PART */
#define HW_PI_ASSET_BYTES (1u << 20)
#define HW_SAMPLES 5u
#define HW_CPU_SCRATCH_BYTES (1u << 20)
#define HW_CACHE_WORKSET_BYTES (1u << 14)

static uint8_t hw_log[HW_LOG_BYTES] __attribute__((aligned(16)));
static uint8_t hw_verify[HW_LOG_BYTES] __attribute__((aligned(16)));
static uint32_t hw_log_len;
static uint32_t hw_flush_sequence;
static bool hw_log_truncated;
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

void t64_hwtelemetry_init(void)
{
    memset(hw_log, 0, sizeof(hw_log));
    hw_log_len = 0;
    hw_flush_sequence = 0;
    hw_log_truncated = false;
}

void t64_hwtelemetry_logf(const char *fmt, ...)
{
    if (hw_log_len >= HW_PAYLOAD_CAP - 32u) {
        hw_log_truncated = true;
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf((char *)hw_log + HW_HEADER_BYTES + hw_log_len,
        HW_PAYLOAD_CAP - hw_log_len, fmt, ap);
    va_end(ap);
    if (n < 0)
        return;
    if ((uint32_t)n >= HW_PAYLOAD_CAP - hw_log_len - 32u) {
        hw_log_len = HW_PAYLOAD_CAP - 32u;
        hw_log_truncated = true;
    } else {
        hw_log_len += (uint32_t)n;
    }
}

void t64_hwtelemetry_flush(bool complete)
{
    if (hw_log_truncated) {
        static const char truncated[] = "T64HW,TRUNCATED,1\n";
        memcpy(hw_log + HW_HEADER_BYTES + hw_log_len, truncated, sizeof(truncated) - 1u);
        hw_log_len += sizeof(truncated) - 1u;
    }
    uint32_t padded = (HW_HEADER_BYTES + hw_log_len + 15u) & ~15u;
    memcpy(hw_log, "T64HW02\0", 8);
    hw_put_be32(hw_log + 8, hw_log_len);
    hw_put_be32(hw_log + 12, hw_crc32(hw_log + HW_HEADER_BYTES, hw_log_len));
    hw_put_be32(hw_log + 16, HW_PART_MARKER);
    hw_put_be32(hw_log + 20, ++hw_flush_sequence);
    hw_put_be32(hw_log + 24, (uint32_t)TICKS_PER_SECOND);
    hw_put_be32(hw_log + 28, 0);
    data_cache_hit_writeback(hw_log, padded);
    dma_write_raw_async(hw_log, 0x08000000u, padded);
    dma_wait();

    /* A separate final word distinguishes a completed record from a torn save. */
    uint32_t marker = complete ? HW_DONE_MARKER : HW_RUN_MARKER;
    hw_put_be32(hw_log, marker);
    data_cache_hit_writeback(hw_log, 4);
    dma_write_raw_async(hw_log, 0x08000010u, 4);
    dma_wait();
    hw_put_be32(hw_log, 0);
    data_cache_hit_invalidate(hw_verify, padded);
    dma_read_raw_async(hw_verify, 0x08000000u, padded);
    dma_wait();
    data_cache_hit_invalidate(hw_verify, padded);
    uint32_t save_ok = memcmp(hw_verify, "T64HW02\0", 8) == 0 &&
        hw_verify[16] == (complete ? 0x44u : 0x52u) &&
        hw_verify[17] == (complete ? 0x4Fu : 0x55u) &&
        hw_verify[18] == 0x4Eu &&
        hw_verify[19] == (complete ? 0x45u : 0x21u) &&
        hw_crc32(hw_verify + HW_HEADER_BYTES, hw_log_len) ==
            ((uint32_t)hw_verify[12] << 24 | (uint32_t)hw_verify[13] << 16 |
             (uint32_t)hw_verify[14] << 8 | (uint32_t)hw_verify[15]);
    debugf("T64BENCH,SAVE_VERIFY,%" PRIu32 "\n", save_ok);
    if (complete)
        debugf("T64BENCH,DONE\n");
    else
        debugf("T64BENCH,SAVE_CHECKPOINT,%" PRIu32 "\n", hw_flush_sequence);
}

static uint32_t hw_checksum(const uint8_t *bytes, uint32_t length)
{
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < length; ++i)
        h = (h ^ bytes[i]) * 16777619u;
    return h;
}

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
    /* Cached-hot versus cache-bypassing reads of a 16 KiB working set. */
    for (uint32_t sample = 0; sample < HW_SAMPLES; ++sample) {
        uint32_t sum = 0;
        uint32_t start = TICKS_READ();
        for (uint32_t rep = 0; rep < 256u; ++rep)
            for (uint32_t i = 0; i < 16384u; i += 16u) sum += cached[i];
        uint32_t hot_ticks = TICKS_READ() - start;
        start = TICKS_READ();
        for (uint32_t rep = 0; rep < 256u; ++rep)
            for (uint32_t i = 0; i < 16384u; i += 16u) sum += src[i];
        uint32_t uncached_ticks = TICKS_READ() - start;
        t64_hwtelemetry_logf("CACHE,16KiB,stride16,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32 "\n",
            sample, hot_ticks, uncached_ticks, sum);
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
