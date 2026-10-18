#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <libdragon.h>
#include <libcart/cart.h>
#include <malloc.h>

#include "hardware_telemetry.h"
#include "rsp/gemv_i4v_probe.h"
#include "sd_probe_geometry.h"

#ifndef T64_SD_STREAMING_PROBE_MODE
#define T64_SD_STREAMING_PROBE_MODE 1
#endif

#define T64_PROBE_TICKS_PER_SECOND 46875000u
#define T64_SD_GEOMETRY_PROBE_LBA 8192u
#define T64_PA_SAMPLE_COUNT 2000u
#define T64_PA_RANGE_SECTORS (2u * 1024u * 1024u)
#define T64_PA_PI_CHUNK_BYTES 65536u
#define T64_PB_STAGE_CHUNK_BYTES (1024u * 1024u)
#define T64_PB_VERIFY_CHUNK_BYTES 65536u
#define T64_PC_BUFFER_BYTES (2u * 1024u * 1024u)
#define T64_PC_RDRAM_CAP_BYTES 7597480u
#define T64_CART_BASE 0x10000000u
#define T64_CART_STAGE_ADDR 0x11000000u
#define T64_PI_STATUS (*(volatile uint32_t *)0xA4600010u)
#define T64_PI_DOM1_LAT (*(volatile uint32_t *)0xA4600014u)
#define T64_PI_DOM1_PWD (*(volatile uint32_t *)0xA4600018u)
#define T64_PI_DOM1_PGS (*(volatile uint32_t *)0xA460001Cu)
#define T64_PI_DOM1_RLS (*(volatile uint32_t *)0xA4600020u)
#define T64_SP_STATUS (*(volatile uint32_t *)0xA4040010u)
#define T64_SP_STATUS_HALT 0x00000001u
#define T64_RSP_MAX_REPEAT 8192u
#define T64_RSP_CAL_REPEAT 4096u
#define T64_RSP_OUTPUT_HALFWORDS 64u

typedef struct {
    uint32_t base;
    uint32_t bytes;
    uint32_t aligned_base;
    uint32_t aligned_alias;
    uint32_t aligned_bytes;
} t64_pi_asset_t;

typedef struct {
    uint32_t partition_first_lba;
    uint32_t partition_last_lba;
    uint32_t layout;
} t64_sd_card_geometry_t;

static uint8_t t64_rsp_weights[1024] __attribute__((aligned(16)));
static int16_t t64_rsp_activation[64] __attribute__((aligned(16)));
static uint16_t t64_rsp_output[T64_RSP_OUTPUT_HALFWORDS]
    __attribute__((aligned(16)));

static bool t64_pi_wait_idle(void)
{
    uint32_t start = TICKS_READ();
    while (T64_PI_STATUS & 3u) {
        if ((uint32_t)(TICKS_READ() - start) > T64_PROBE_TICKS_PER_SECOND)
            return false;
    }
    return true;
}

static bool t64_set_pi_timing(uint32_t lat, uint32_t pwd,
                              uint32_t pgs, uint32_t rls)
{
    if (!t64_pi_wait_idle())
        return false;
    T64_PI_DOM1_LAT = lat;
    T64_PI_DOM1_PWD = pwd;
    T64_PI_DOM1_PGS = pgs;
    T64_PI_DOM1_RLS = rls;
    return true;
}

static void t64_capture_pi_timing(uint32_t out[4])
{
    out[0] = T64_PI_DOM1_LAT & 0xFFu;
    out[1] = T64_PI_DOM1_PWD & 0xFFu;
    out[2] = T64_PI_DOM1_PGS & 0x0Fu;
    out[3] = T64_PI_DOM1_RLS & 0x03u;
}

static bool t64_init_cart(bool need_sd)
{
    int rc = cart_init();
    if (rc != 0 || cart_type != CART_SC) {
        t64_hwtelemetry_logf(
            "ERROR,cart_init,rc=%d,cart_type=%d,cart_size=%" PRIu32 "\n",
            rc, cart_type, cart_size);
        return false;
    }
    t64_hwtelemetry_logf(
        "STATUS,cart_init,cart_type=%d,cart_size=%" PRIu32
        ",rom_write_enabled_by_libdragon=1\n", cart_type, cart_size);
    if (need_sd) {
        rc = cart_card_init();
        if (rc != 0) {
            t64_hwtelemetry_logf("ERROR,sd_init,rc=%d\n", rc);
            return false;
        }
        t64_hwtelemetry_logf("STATUS,sd_init,ok\n");
    }
    return true;
}

static bool t64_read_sd_geometry(uint32_t last_required_lba,
                                 uint8_t sector0[512],
                                 t64_sd_card_geometry_t *geometry)
{
    if (cart_card_rd_dram(sector0, 0u, 1u) != 0) {
        t64_hwtelemetry_logf("ERROR,sd_lba0_read_failed\n");
        return false;
    }
    t64_sd_geometry_t parsed;
    if (!t64_sd_geometry_from_sector0(sector0,
            T64_SD_GEOMETRY_PROBE_LBA, T64_SD_GEOMETRY_PROBE_LBA,
            &parsed)) {
        t64_hwtelemetry_logf(
            "ERROR,sd_layout_not_verified,probe_lba=%u\n",
            T64_SD_GEOMETRY_PROBE_LBA);
        return false;
    }
    if (parsed.partition_last_lba < last_required_lba) {
        t64_hwtelemetry_logf(
            "ERROR,sd_partition_too_small,layout=%u,first=%" PRIu32
            ",last=%" PRIu32 ",required_last=%" PRIu32 "\n",
            parsed.layout, parsed.partition_first_lba,
            parsed.partition_last_lba, last_required_lba);
        return false;
    }
    geometry->partition_first_lba = parsed.partition_first_lba;
    geometry->partition_last_lba = parsed.partition_last_lba;
    geometry->layout = parsed.layout;
    t64_hwtelemetry_logf(
        "META,sd_layout=%u,partition_first_lba=%" PRIu32
        ",partition_last_lba=%" PRIu32 ",declared_sectors=%" PRIu32 "\n",
        parsed.layout, parsed.partition_first_lba,
        parsed.partition_last_lba, parsed.declared_sectors);
    return true;
}

static bool t64_init_pi_asset(uint32_t minimum_bytes, t64_pi_asset_t *asset)
{
    int rc = dfs_init(DFS_DEFAULT_LOCATION);
    uint32_t base = rc == DFS_ESUCCESS ? dfs_rom_addr("pi_blob.bin") : 0u;
    int bytes = rc == DFS_ESUCCESS ? dfs_rom_size("pi_blob.bin") : 0;
    if (!base || bytes <= 0) {
        t64_hwtelemetry_logf(
            "ERROR,pi_asset_missing,dfs=%d,base=%08" PRIx32
            ",bytes=%d\n", rc, base, bytes);
        return false;
    }
    /* DragonFS returns a KSEG1 cartridge alias; async PI DMA wants bus space. */
    uint32_t pi_base = base & 0x1FFFFFFFu;
    if (pi_base < 0x10000000u || pi_base >= 0x20000000u ||
        (uint64_t)pi_base + (uint32_t)bytes > 0x20000000u) {
        t64_hwtelemetry_logf(
            "ERROR,pi_asset_outside_rom_window,base=%08" PRIx32
            ",pi_base=%08" PRIx32 ",bytes=%d\n", base, pi_base, bytes);
        return false;
    }
    uint32_t aligned = (pi_base + 0xFFFFu) & ~0xFFFFu;
    uint32_t skipped = aligned - pi_base;
    if ((uint32_t)bytes < skipped + minimum_bytes) {
        t64_hwtelemetry_logf(
            "ERROR,pi_asset_too_small,base=%08" PRIx32
            ",bytes=%d,aligned_skip=%" PRIu32 ",required=%" PRIu32 "\n",
            base, bytes, skipped, minimum_bytes);
        return false;
    }
    asset->base = base;
    asset->bytes = (uint32_t)bytes;
    asset->aligned_base = aligned;
    asset->aligned_alias = 0xA0000000u | aligned;
    asset->aligned_bytes = (uint32_t)bytes - skipped;
    t64_hwtelemetry_logf(
        "META,pi_asset_base=%08" PRIx32 ",pi_asset_bytes=%" PRIu32
        ",pi_asset_aligned_base=%08" PRIx32
        ",pi_asset_aligned_bytes=%" PRIu32 "\n",
        asset->base, asset->bytes, asset->aligned_base,
        asset->aligned_bytes);
    return true;
}

static void t64_rsp_drain(uint32_t timeout_ms)
{
    rspq_syncpoint_t sync = rspq_syncpoint_new();
    rspq_flush();
    uint32_t start = TICKS_READ();
    uint32_t limit_ticks = (uint32_t)((uint64_t)timeout_ms * T64_PROBE_TICKS_PER_SECOND / 1000u);
    while (!rspq_syncpoint_check(sync)) {
        if ((uint32_t)(TICKS_READ() - start) > limit_ticks) {
            t64_hwtelemetry_logf("ERROR,rsp_drain_timed_out,ms=%" PRIu32 "\n", timeout_ms);
            break;
        }
    }
}

static void t64_init_rsp_fixture(void)
{
    for (uint32_t i = 0; i < sizeof(t64_rsp_weights); ++i)
        t64_rsp_weights[i] = (uint8_t)(i * 37u + 11u);
    for (uint32_t i = 0; i < 64u; ++i)
        t64_rsp_activation[i] = (int16_t)((int32_t)(i * 7u) - 64);
    memset(t64_rsp_output, 0, sizeof(t64_rsp_output));
    gemv_i4v_probe_preload(t64_rsp_weights, t64_rsp_activation);
    t64_rsp_drain(2000);
    gemv_i4v_probe_store(t64_rsp_output);
    t64_rsp_drain(2000);
}

static bool t64_rsp_is_running(void)
{
    return (T64_SP_STATUS & T64_SP_STATUS_HALT) == 0u;
}

static void t64_rsp_queue_repeats(uint64_t repeats)
{
    while (repeats) {
        uint32_t part = repeats > T64_RSP_MAX_REPEAT
            ? T64_RSP_MAX_REPEAT : (uint32_t)repeats;
        gemv_i4v_probe_compute(part);
        repeats -= part;
    }
}

static rspq_block_t *t64_make_rsp_block(const uint8_t *weights,
                                        uint32_t repeats)
{
    rspq_block_begin();
    gemv_i4v_probe_preload(weights, t64_rsp_activation);
    t64_rsp_queue_repeats(repeats);
    gemv_i4v_probe_store(t64_rsp_output);
    return rspq_block_end();
}

static uint32_t t64_run_rsp_block(rspq_block_t *block)
{
    uint32_t start = TICKS_READ();
    rspq_block_run(block);
    t64_rsp_drain(2000);
    return TICKS_READ() - start;
}

static uint32_t t64_crc32_update(uint32_t crc, const uint8_t *bytes, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i) {
        crc ^= bytes[i];
        for (uint32_t bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
    }
    return crc;
}

static uint32_t t64_crc32(const uint8_t *bytes, uint32_t count)
{
    return ~t64_crc32_update(0xFFFFFFFFu, bytes, count);
}

static bool t64_probe_cleanup(uint32_t old_pi[4], bool pi_saved,
                              bool cart_open)
{
    bool ok = true;
    (void)cart_open;
    /* Do NOT call cart_exit(): libdragon's sc_exit() writes SC_KEY_LOCK,
     * which locks SummerCart64 extended registers, permanently breaking
     * subsequent USB logging (stderr/debugf) and AUX relaunch listeners. */
    if (pi_saved && !t64_set_pi_timing(old_pi[0], old_pi[1],
                                       old_pi[2], old_pi[3])) {
        t64_hwtelemetry_logf("ERROR,pi_timing_restore_failed\n");
        ok = false;
    }
    return ok;
}

#if T64_SD_STREAMING_PROBE_MODE == 1

enum {
    T64_PA_ISOLATED = 0,
    T64_PA_RSP = 1,
    T64_PA_PI = 2,
    T64_PA_RSP_PI = 3,
    T64_PA_CONDITIONS = 4,
    T64_PA_TOKEN_READS = 8,
    T64_PA_ROUND_SIZE = T64_PA_SAMPLE_COUNT / T64_PA_CONDITIONS,
};

typedef struct {
    uint32_t ticks;
    uint32_t pi_window_ticks;
    uint32_t rc;
    uint8_t rsp_active_start;
    uint8_t rsp_active_end;
} t64_pa_read_t;

static const char *t64_pa_condition_name(uint32_t condition)
{
    static const char *names[T64_PA_CONDITIONS] = {
        "isolated", "rsp", "pi", "rsp_pi"
    };
    return names[condition];
}

static uint32_t t64_pa_next_pi_source(const t64_pi_asset_t *asset,
                                     uint32_t *offset)
{
    if (*offset + T64_PA_PI_CHUNK_BYTES > asset->aligned_bytes)
        *offset = 0;
    uint32_t source = asset->aligned_base + *offset;
    *offset += T64_PA_PI_CHUNK_BYTES;
    return source;
}

static void t64_pa_ensure_rsp(void)
{
    if (t64_rsp_is_running())
        return;
    gemv_i4v_probe_compute(T64_RSP_MAX_REPEAT);
    rspq_flush();
    uint32_t start = TICKS_READ();
    while (!t64_rsp_is_running() &&
           (uint32_t)(TICKS_READ() - start) < 10000u) {}
}

static t64_pa_read_t t64_pa_read_sector(uint32_t lba, bool use_rsp,
                                        bool use_pi, uint8_t *sd_buffer,
                                        uint8_t *pi_buffer,
                                        const t64_pi_asset_t *pi_asset,
                                        uint32_t *pi_offset)
{
    t64_pa_read_t result = {0};
    if (use_rsp)
        t64_pa_ensure_rsp();
    result.rsp_active_start = use_rsp && t64_rsp_is_running();
    uint32_t dma_start = 0;
    if (use_pi) {
        uint32_t source = t64_pa_next_pi_source(pi_asset, pi_offset);
        dma_start = TICKS_READ();
        dma_read_async(pi_buffer, source, T64_PA_PI_CHUNK_BYTES);
    }
    uint32_t read_start = TICKS_READ();
    result.rc = (uint32_t)cart_card_rd_dram(sd_buffer, lba, 1u);
    result.ticks = TICKS_READ() - read_start;
    if (use_pi) {
        dma_wait();
        result.pi_window_ticks = TICKS_READ() - dma_start;
    }
    result.rsp_active_end = use_rsp && t64_rsp_is_running();
    return result;
}

static bool t64_run_pa_probe(bool memory_expanded)
{
    uint8_t sector0[512] __attribute__((aligned(16)));
    uint32_t old_pi[4] = {0};
    bool pi_saved = false, cart_open = false, ok = true;
    uint32_t *lbas = NULL, *token_lbas = NULL;
    t64_pa_read_t *samples = NULL, *token_samples = NULL;

    if (!t64_init_cart(true))
        return false;
    cart_open = true;
    t64_capture_pi_timing(old_pi);
    pi_saved = true;
    if (!t64_set_pi_timing(5u, 5u, 15u, 1u)) {
        t64_hwtelemetry_logf("ERROR,pi_timing_set_failed\n");
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    uint32_t required_last = T64_SD_GEOMETRY_PROBE_LBA;
    t64_sd_card_geometry_t geometry;
    if (!t64_read_sd_geometry(required_last, sector0, &geometry)) {
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    if ((uint64_t)geometry.partition_first_lba + T64_PA_RANGE_SECTORS - 1u >
        geometry.partition_last_lba) {
        t64_hwtelemetry_logf(
            "ERROR,sd_partition_under_1gib,first=%" PRIu32
            ",last=%" PRIu32 ",required_sectors=%u\n",
            geometry.partition_first_lba, geometry.partition_last_lba,
            T64_PA_RANGE_SECTORS);
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }

    lbas = malloc(sizeof(*lbas) * T64_PA_SAMPLE_COUNT);
    token_lbas = malloc(sizeof(*token_lbas) *
        T64_PA_CONDITIONS * T64_PA_TOKEN_READS);
    samples = malloc(sizeof(*samples) * T64_PA_CONDITIONS *
        T64_PA_SAMPLE_COUNT);
    token_samples = malloc(sizeof(*token_samples) *
        T64_PA_CONDITIONS * T64_PA_TOKEN_READS);
    if (!lbas || !token_lbas || !samples || !token_samples) {
        free(lbas);
        free(token_lbas);
        free(samples);
        free(token_samples);
        t64_hwtelemetry_logf("ERROR,pa_sample_allocation_failed\n");
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    memset(samples, 0, sizeof(*samples) * T64_PA_CONDITIONS *
           T64_PA_SAMPLE_COUNT);
    memset(token_samples, 0, sizeof(*token_samples) * T64_PA_CONDITIONS *
           T64_PA_TOKEN_READS);

    uint8_t *sd_buffer = malloc_uncached(512u);
    uint8_t *pi_buffer = malloc_uncached(T64_PA_PI_CHUNK_BYTES);
    if (!sd_buffer || !pi_buffer) {
        t64_hwtelemetry_logf("ERROR,pa_allocation_failed\n");
        if (sd_buffer) free_uncached(sd_buffer);
        if (pi_buffer) free_uncached(pi_buffer);
        free(lbas);
        free(token_lbas);
        free(samples);
        free(token_samples);
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    t64_pi_asset_t pi_asset;
    if (!t64_init_pi_asset(T64_PA_PI_CHUNK_BYTES + 0x10000u, &pi_asset)) {
        free_uncached(sd_buffer);
        free_uncached(pi_buffer);
        free(lbas);
        free(token_lbas);
        free(samples);
        free(token_samples);
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    t64_init_rsp_fixture();

    const uint32_t seed = 0x20261017u;
    uint32_t rng = seed;
    for (uint32_t i = 0; i < T64_PA_SAMPLE_COUNT; ++i) {
        rng = rng * 1664525u + 1013904223u;
        lbas[i] = geometry.partition_first_lba +
            (rng % T64_PA_RANGE_SECTORS);
    }
    for (uint32_t c = 0; c < T64_PA_CONDITIONS; ++c) {
        for (uint32_t i = 0; i < T64_PA_TOKEN_READS; ++i) {
            rng = rng * 1664525u + 1013904223u;
            token_lbas[c * T64_PA_TOKEN_READS + i] = geometry.partition_first_lba +
                (rng % T64_PA_RANGE_SECTORS);
        }
    }

    uint32_t pi_offset = 0;
    /* Four 500-read rounds rotate order to reduce drift between conditions. */
    for (uint32_t round = 0; round < T64_PA_CONDITIONS; ++round) {
        for (uint32_t rank = 0; rank < T64_PA_CONDITIONS; ++rank) {
            uint32_t condition = (rank + round) % T64_PA_CONDITIONS;
            bool use_rsp = condition == T64_PA_RSP ||
                           condition == T64_PA_RSP_PI;
            bool use_pi = condition == T64_PA_PI ||
                          condition == T64_PA_RSP_PI;
            for (uint32_t j = 0; j < T64_PA_ROUND_SIZE; ++j) {
                uint32_t index = round * T64_PA_ROUND_SIZE + j;
                if (use_rsp)
                    t64_pa_ensure_rsp();
                samples[condition * T64_PA_SAMPLE_COUNT + index] = t64_pa_read_sector(
                    lbas[index], use_rsp, use_pi, sd_buffer, pi_buffer,
                    &pi_asset, &pi_offset);
            }
            if (use_rsp) {
                gemv_i4v_probe_store(t64_rsp_output);
                t64_rsp_drain(5000);
            }
        }
    }

    /* One eight-sector token-start burst per condition, recorded separately. */
    for (uint32_t rank = 0; rank < T64_PA_CONDITIONS; ++rank) {
        uint32_t condition = (rank + 1u) % T64_PA_CONDITIONS;
        bool use_rsp = condition == T64_PA_RSP ||
                       condition == T64_PA_RSP_PI;
        bool use_pi = condition == T64_PA_PI ||
                      condition == T64_PA_RSP_PI;
        for (uint32_t i = 0; i < T64_PA_TOKEN_READS; ++i) {
            if (use_rsp)
                t64_pa_ensure_rsp();
            token_samples[condition * T64_PA_TOKEN_READS + i] = t64_pa_read_sector(
                token_lbas[condition * T64_PA_TOKEN_READS + i], use_rsp, use_pi,
                sd_buffer, pi_buffer, &pi_asset, &pi_offset);
        }
        if (use_rsp) {
            gemv_i4v_probe_store(t64_rsp_output);
            t64_rsp_drain(5000);
        }
    }

    for (uint32_t c = 0; c < T64_PA_CONDITIONS; ++c) {
        uint32_t errors = 0, active_start = 0, active_end = 0;
        uint64_t pi_windows = 0;
        for (uint32_t i = 0; i < T64_PA_SAMPLE_COUNT; ++i) {
            t64_pa_read_t *sample = &samples[c * T64_PA_SAMPLE_COUNT + i];
            errors += sample->rc != 0u;
            active_start += sample->rsp_active_start != 0u;
            active_end += sample->rsp_active_end != 0u;
            pi_windows += sample->pi_window_ticks;
        }
        t64_hwtelemetry_logf(
            "PA_SUMMARY,condition=%s,samples=%u,errors=%" PRIu32
            ",pi_dma_bytes=%" PRIu32 ",pi_window_ticks=%" PRIu64
            ",rsp_active_start=%" PRIu32 ",rsp_active_end=%" PRIu32 "\n",
            t64_pa_condition_name(c), T64_PA_SAMPLE_COUNT, errors,
            (c == T64_PA_PI || c == T64_PA_RSP_PI)
                ? T64_PA_SAMPLE_COUNT * T64_PA_PI_CHUNK_BYTES : 0u,
            pi_windows, active_start, active_end);
        ok &= errors == 0u;
    }
    t64_hwtelemetry_logf(
        "META,kind=sd_streaming_pa,schema=1,ticks_per_second=%u"
        ",memory_expanded=%u,rdram_bytes=%d,seed=%08" PRIx32
        ",random_reads_per_condition=%u,range_first_lba=%" PRIu32
        ",range_sectors=%u,range_bytes=%" PRIu64
        ",pi_chunk_bytes=%u,pi_timing=5_5_15_1\n",
        T64_PROBE_TICKS_PER_SECOND, memory_expanded ? 1u : 0u,
        get_memory_size(), seed, T64_PA_SAMPLE_COUNT,
        geometry.partition_first_lba, T64_PA_RANGE_SECTORS,
        (uint64_t)T64_PA_RANGE_SECTORS * 512u, T64_PA_PI_CHUNK_BYTES);

    ok &= t64_probe_cleanup(old_pi, pi_saved, cart_open);
    free_uncached(sd_buffer);
    free_uncached(pi_buffer);

    fprintf(stderr,
        "T64RAW,PA_META,seed=%08" PRIx32 ",range_first_lba=%" PRIu32
        ",range_sectors=%u,read_count=%u,pi_chunk_bytes=%u\n",
        seed, geometry.partition_first_lba, T64_PA_RANGE_SECTORS,
        T64_PA_SAMPLE_COUNT, T64_PA_PI_CHUNK_BYTES);
    for (uint32_t c = 0; c < T64_PA_CONDITIONS; ++c) {
        for (uint32_t i = 0; i < T64_PA_SAMPLE_COUNT; ++i) {
            const t64_pa_read_t *s = &samples[c * T64_PA_SAMPLE_COUNT + i];
            fprintf(stderr,
                "T64RAW,PA_SAMPLE,%s,%" PRIu32 ",%" PRIu32
                ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                ",%u,%u\n",
                t64_pa_condition_name(c), i, i / T64_PA_ROUND_SIZE,
                lbas[i], s->ticks, s->rc, s->pi_window_ticks,
                s->rsp_active_start, s->rsp_active_end);
            if ((i & 63u) == 63u) fflush(stderr);
        }
        for (uint32_t i = 0; i < T64_PA_TOKEN_READS; ++i) {
            const t64_pa_read_t *s = &token_samples[c * T64_PA_TOKEN_READS + i];
            fprintf(stderr,
                "T64RAW,PA_TOKEN,%s,%" PRIu32 ",%" PRIu32
                ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%u,%u\n",
                t64_pa_condition_name(c), i,
                token_lbas[c * T64_PA_TOKEN_READS + i],
                s->ticks, s->rc, s->pi_window_ticks,
                s->rsp_active_start, s->rsp_active_end);
        }
    }
    fflush(stderr);
    free(lbas);
    free(token_lbas);
    free(samples);
    free(token_samples);
    return ok;
}

#elif T64_SD_STREAMING_PROBE_MODE == 2

typedef struct {
    uint32_t bytes;
    uint32_t attempt;
    uint32_t ticks;
    uint32_t commands;
    uint32_t repeats;
    uint32_t rsp_active_end;
    uint32_t rsp_ticks;
    uint32_t verify_ok;
    uint32_t crc_sd;
    uint32_t crc_cart;
    uint32_t mismatch;
} t64_pb_raw_t;

static bool t64_pb_stage(uint32_t bytes, uint32_t lba,
                         uint32_t *stage_ticks, uint32_t *command_count)
{
    uint32_t completed = 0;
    uint32_t commands = 0;
    uint32_t start = TICKS_READ();
    while (completed < bytes) {
        uint32_t chunk = bytes - completed;
        if (chunk > T64_PB_STAGE_CHUNK_BYTES)
            chunk = T64_PB_STAGE_CHUNK_BYTES;
        if (chunk & 511u)
            return false;
        int rc = cart_card_rd_cart(
            T64_CART_STAGE_ADDR + completed,
            lba + completed / 512u, chunk / 512u);
        if (rc != 0) {
            *stage_ticks = TICKS_READ() - start;
            *command_count = commands;
            t64_hwtelemetry_logf(
                "ERROR,pb_sd_to_cart,offset=%" PRIu32 ",bytes=%" PRIu32
                ",lba=%" PRIu32 ",rc=%d\n", completed, chunk,
                lba + completed / 512u, rc);
            return false;
        }
        completed += chunk;
        ++commands;
    }
    *stage_ticks = TICKS_READ() - start;
    *command_count = commands;
    return true;
}

static bool t64_pb_verify(uint32_t bytes, uint32_t lba,
                          uint32_t *crc_sd, uint32_t *crc_cart,
                          uint32_t *mismatch_offset)
{
    uint8_t *sd = malloc_uncached(T64_PB_VERIFY_CHUNK_BYTES);
    uint8_t *cart = malloc_uncached(T64_PB_VERIFY_CHUNK_BYTES);
    if (!sd || !cart) {
        if (sd) free_uncached(sd);
        if (cart) free_uncached(cart);
        return false;
    }
    uint32_t crc_a = 0xFFFFFFFFu, crc_b = 0xFFFFFFFFu;
    uint32_t checked = 0;
    bool ok = true;
    *mismatch_offset = UINT32_MAX;
    while (checked < bytes) {
        uint32_t chunk = bytes - checked;
        if (chunk > T64_PB_VERIFY_CHUNK_BYTES)
            chunk = T64_PB_VERIFY_CHUNK_BYTES;
        uint32_t sectors = chunk / 512u;
        if (cart_card_rd_dram(sd, lba + checked / 512u, sectors) != 0) {
            ok = false;
            break;
        }
        dma_read(cart, T64_CART_STAGE_ADDR + checked, chunk);
        for (uint32_t i = 0; i < chunk; ++i) {
            crc_a ^= sd[i];
            crc_b ^= cart[i];
            for (uint32_t bit = 0; bit < 8; ++bit) {
                crc_a = (crc_a >> 1) ^
                    (0xEDB88320u & (uint32_t)-(int32_t)(crc_a & 1u));
                crc_b = (crc_b >> 1) ^
                    (0xEDB88320u & (uint32_t)-(int32_t)(crc_b & 1u));
            }
            if (sd[i] != cart[i] && *mismatch_offset == UINT32_MAX)
                *mismatch_offset = checked + i;
        }
        checked += chunk;
    }
    *crc_sd = ~crc_a;
    *crc_cart = ~crc_b;
    ok &= checked == bytes && *mismatch_offset == UINT32_MAX &&
          *crc_sd == *crc_cart;
    free_uncached(sd);
    free_uncached(cart);
    return ok;
}

static uint32_t t64_pb_repeats_for_ticks(uint64_t target_ticks,
                                         uint32_t ticks_per_repeat)
{
    if (!ticks_per_repeat)
        return T64_RSP_MAX_REPEAT;
    uint64_t repeats = (target_ticks * 2u + ticks_per_repeat - 1u) /
                       ticks_per_repeat;
    if (repeats < 256u)
        repeats = 256u;
    if (repeats > (uint64_t)T64_RSP_MAX_REPEAT * 16u)
        repeats = (uint64_t)T64_RSP_MAX_REPEAT * 16u;
    return (uint32_t)repeats;
}

static bool t64_run_pb_probe(bool memory_expanded)
{
    uint8_t sector0[512] __attribute__((aligned(16)));
    uint32_t old_pi[4] = {0};
    bool pi_saved = false, cart_open = false, ok = true;
    t64_pb_raw_t raw[3][3] = {{{0}}};
    bool raw_valid[3][3] = {{false}};
    const uint32_t max_stage = 16u * 1024u * 1024u;
    if (!t64_init_cart(true))
        return false;
    cart_open = true;
    t64_capture_pi_timing(old_pi);
    pi_saved = true;
    if (!t64_set_pi_timing(5u, 5u, 15u, 1u)) {
        t64_hwtelemetry_logf("ERROR,pi_timing_set_failed\n");
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    uint32_t stage_offset = T64_CART_STAGE_ADDR - T64_CART_BASE;
    if (cart_size < stage_offset + max_stage) {
        t64_hwtelemetry_logf(
            "ERROR,cart_sdram_region_too_small,cart_size=%" PRIu32
            ",stage_offset=%" PRIu32 ",required_bytes=%" PRIu32 "\n",
            cart_size, stage_offset, max_stage);
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    uint32_t last_required = T64_SD_GEOMETRY_PROBE_LBA +
        max_stage / 512u + 64u;
    t64_sd_card_geometry_t geometry;
    if (!t64_read_sd_geometry(last_required, sector0, &geometry)) {
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    uint32_t stage_lba = geometry.partition_first_lba + 8192u;
    if ((uint64_t)stage_lba + max_stage / 512u - 1u >
        geometry.partition_last_lba) {
        t64_hwtelemetry_logf(
            "ERROR,pb_sd_range_too_small,stage_lba=%" PRIu32
            ",partition_last=%" PRIu32 ",stage_sectors=%" PRIu32 "\n",
            stage_lba, geometry.partition_last_lba, max_stage / 512u);
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }

    t64_init_rsp_fixture();
    uint32_t rsp_cal_start = TICKS_READ();
    rspq_block_t *cal = t64_make_rsp_block(t64_rsp_weights,
                                           T64_RSP_CAL_REPEAT);
    if (!cal) {
        t64_hwtelemetry_logf("ERROR,pb_rsp_calibration_block_failed\n");
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    rspq_block_run(cal);
    t64_rsp_drain(2000);
    uint32_t rsp_cal_ticks = TICKS_READ() - rsp_cal_start;
    rspq_block_free(cal);
    uint32_t ticks_per_repeat = rsp_cal_ticks / T64_RSP_CAL_REPEAT;
    if (!ticks_per_repeat)
        ticks_per_repeat = 1u;

    uint32_t pilot_ticks = 0, pilot_commands = 0;
    bool pilot_ok = t64_pb_stage(T64_PB_STAGE_CHUNK_BYTES, stage_lba,
                                 &pilot_ticks, &pilot_commands);
    uint32_t pilot_crc_sd = 0, pilot_crc_cart = 0, pilot_mismatch = UINT32_MAX;
    pilot_ok &= t64_pb_verify(T64_PB_STAGE_CHUNK_BYTES, stage_lba,
                              &pilot_crc_sd, &pilot_crc_cart,
                              &pilot_mismatch);
    t64_hwtelemetry_logf(
        "PB_PILOT,bytes=%u,ticks=%" PRIu32 ",commands=%" PRIu32
        ",verify_ok=%u,crc_sd=%08" PRIx32 ",crc_cart=%08" PRIx32
        ",first_mismatch=%" PRIu32 "\n",
        T64_PB_STAGE_CHUNK_BYTES, pilot_ticks, pilot_commands,
        pilot_ok ? 1u : 0u, pilot_crc_sd, pilot_crc_cart, pilot_mismatch);
    if (!pilot_ok) {
        fprintf(stderr,
            "T64RAW,PB_PILOT,%u,%" PRIu32 ",%" PRIu32 ",%u,%08" PRIx32
            ",%08" PRIx32 ",%" PRIu32 "\n",
            T64_PB_STAGE_CHUNK_BYTES, pilot_ticks, pilot_commands,
            pilot_ok ? 1u : 0u, pilot_crc_sd, pilot_crc_cart,
            pilot_mismatch);
        fflush(stderr);
        t64_hwtelemetry_logf(
            "ERROR,pb_write_enable_or_readback_failure,cart_init_rom_write_enable=1\n");
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }

    const uint32_t sizes[] = {
        1u * 1024u * 1024u, 4u * 1024u * 1024u,
        16u * 1024u * 1024u
    };
    const uint32_t size_count = sizeof(sizes) / sizeof(sizes[0]);
    for (uint32_t s = 0; s < size_count; ++s) {
        uint32_t size = sizes[s];
        uint64_t estimated_ticks =
            ((uint64_t)pilot_ticks * size + T64_PB_STAGE_CHUNK_BYTES - 1u) /
            T64_PB_STAGE_CHUNK_BYTES;
        uint32_t repeats = t64_pb_repeats_for_ticks(
            estimated_ticks, ticks_per_repeat);
        bool accepted = false;
        for (uint32_t attempt = 0; attempt < 3u; ++attempt) {
            uint32_t stage_ticks = 0, commands = 0;
            uint32_t rsp_start = TICKS_READ();
            t64_rsp_queue_repeats(repeats);
            rspq_flush();
            bool stage_ok = t64_pb_stage(size, stage_lba,
                                         &stage_ticks, &commands);
            bool rsp_active_end = t64_rsp_is_running();
            gemv_i4v_probe_store(t64_rsp_output);
            t64_rsp_drain(10000);
            uint32_t rsp_ticks = TICKS_READ() - rsp_start;
            uint32_t crc_sd = 0, crc_cart = 0, mismatch = UINT32_MAX;
            bool verify_ok = stage_ok && t64_pb_verify(
                size, stage_lba, &crc_sd, &crc_cart, &mismatch);
            t64_hwtelemetry_logf(
                "PB_STAGE,bytes=%" PRIu32 ",attempt=%" PRIu32
                ",ticks=%" PRIu32 ",commands=%" PRIu32
                ",rsp_repeats=%" PRIu32 ",rsp_active_at_stage_end=%u"
                ",rsp_ticks=%" PRIu32 ",verify_ok=%u"
                ",crc_sd=%08" PRIx32 ",crc_cart=%08" PRIx32
                ",first_mismatch=%" PRIu32 "\n",
                size, attempt, stage_ticks, commands, repeats,
                rsp_active_end ? 1u : 0u, rsp_ticks,
                verify_ok ? 1u : 0u, crc_sd, crc_cart, mismatch);
            raw[s][attempt] = (t64_pb_raw_t){
                .bytes = size,
                .attempt = attempt,
                .ticks = stage_ticks,
                .commands = commands,
                .repeats = repeats,
                .rsp_active_end = rsp_active_end ? 1u : 0u,
                .rsp_ticks = rsp_ticks,
                .verify_ok = verify_ok ? 1u : 0u,
                .crc_sd = crc_sd,
                .crc_cart = crc_cart,
                .mismatch = mismatch,
            };
            raw_valid[s][attempt] = true;
            ok &= stage_ok && verify_ok;
            if (stage_ok && verify_ok && rsp_active_end) {
                accepted = true;
                break;
            }
            if (!stage_ok || !verify_ok)
                break;
            repeats = repeats <= (T64_RSP_MAX_REPEAT * 8u)
                ? repeats * 2u : repeats;
        }
        if (!accepted) {
            t64_hwtelemetry_logf(
                "ERROR,pb_rsp_overlap_not_sustained_or_stage_failed"
                ",bytes=%" PRIu32 "\n", size);
            ok = false;
        }
    }

    t64_hwtelemetry_logf(
        "META,kind=sd_streaming_pb,schema=1,ticks_per_second=%u"
        ",memory_expanded=%u,rdram_bytes=%d,stage_addr=%08" PRIx32
        ",stage_offset=%" PRIu32 ",stage_lba=%" PRIu32
        ",max_stage_bytes=%u,chunk_bytes=%u,verify_chunk_bytes=%u"
        ",rom_write_enable=cart_init\n",
        T64_PROBE_TICKS_PER_SECOND, memory_expanded ? 1u : 0u,
        get_memory_size(), T64_CART_STAGE_ADDR, stage_offset,
        stage_lba, max_stage, T64_PB_STAGE_CHUNK_BYTES,
        T64_PB_VERIFY_CHUNK_BYTES);
    t64_hwtelemetry_logf(
        "PB_RSP_CAL,repeats=%u,ticks=%" PRIu32
        ",ticks_per_repeat=%" PRIu32 "\n",
        T64_RSP_CAL_REPEAT, rsp_cal_ticks, ticks_per_repeat);
    ok &= t64_probe_cleanup(old_pi, pi_saved, cart_open);
    fprintf(stderr,
        "T64RAW,PB_PILOT,%u,%" PRIu32 ",%" PRIu32 ",%u,%08" PRIx32
        ",%08" PRIx32 ",%" PRIu32 "\n",
        T64_PB_STAGE_CHUNK_BYTES, pilot_ticks, pilot_commands,
        pilot_ok ? 1u : 0u, pilot_crc_sd, pilot_crc_cart, pilot_mismatch);
    for (uint32_t s = 0; s < size_count; ++s) {
        for (uint32_t attempt = 0; attempt < 3u; ++attempt) {
            if (!raw_valid[s][attempt])
                continue;
            const t64_pb_raw_t *r = &raw[s][attempt];
            fprintf(stderr,
                "T64RAW,PB_STAGE,%" PRIu32 ",%" PRIu32 ",%" PRIu32
                ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32
                ",%08" PRIx32 ",%08" PRIx32 ",%" PRIu32 "\n",
                r->bytes, r->attempt, r->ticks, r->commands, r->repeats,
                r->rsp_active_end, r->rsp_ticks, r->verify_ok,
                r->crc_sd, r->crc_cart, r->mismatch);
        }
    }
    fflush(stderr);
    return ok;
}

#elif T64_SD_STREAMING_PROBE_MODE == 3

enum { T64_PC_SIZE_COUNT = 5, T64_PC_TRIALS = 3 };

typedef struct {
    uint32_t size;
    uint32_t sample;
    uint32_t ticks;
} t64_pc_pi_raw_t;

typedef struct {
    uint32_t size;
    uint32_t sample;
    uint32_t total_ticks;
    uint32_t pi_only_ticks;
    uint32_t rsp_base_ticks;
    uint64_t rsp_overlap_ticks;
    uint32_t repeats;
    uint32_t segments;
    uint32_t verify_ok;
    uint32_t crc_source[2];
    uint32_t crc_buffer[2];
} t64_pc_sample_raw_t;

static uint32_t t64_pc_median3(uint32_t a, uint32_t b, uint32_t c)
{
    if (a > b) { uint32_t t = a; a = b; b = t; }
    if (b > c) { uint32_t t = b; b = c; c = t; }
    if (a > b) b = a;
    return b;
}

static uint32_t t64_pc_repeat_count(uint32_t pi_ticks,
                                    uint32_t ticks_per_repeat)
{
    uint64_t repeats = ticks_per_repeat
        ? ((uint64_t)pi_ticks * 4u) /
            ((uint64_t)ticks_per_repeat * 5u) : 1024u;
    if (repeats < 256u)
        repeats = 256u;
    uint64_t max = (uint64_t)T64_RSP_MAX_REPEAT * 16u;
    if (repeats > max)
        repeats = max;
    return (uint32_t)repeats;
}

static uint32_t t64_pc_measure_pi(uint8_t *buffers[2],
                                  uint32_t block_bytes,
                                  uint32_t source_base)
{
    uint32_t segments = (block_bytes + T64_PC_BUFFER_BYTES - 1u) /
                       T64_PC_BUFFER_BYTES;
    uint32_t total = 0;
    uint32_t offset = 0;
    for (uint32_t segment = 0; segment < segments; ++segment) {
        uint32_t bytes = block_bytes - offset;
        if (bytes > T64_PC_BUFFER_BYTES)
            bytes = T64_PC_BUFFER_BYTES;
        uint32_t start = TICKS_READ();
        dma_read_async(buffers[segment & 1u], source_base + offset, bytes);
        dma_wait();
        total += TICKS_READ() - start;
        offset += bytes;
    }
    return total;
}

static uint32_t t64_pc_run_rsp_logical(rspq_block_t *blocks[2],
                                       uint32_t segments,
                                       uint32_t start_buffer)
{
    uint32_t total = 0;
    uint32_t current = start_buffer;
    for (uint32_t segment = 0; segment < segments; ++segment) {
        total += t64_run_rsp_block(blocks[current]);
        current ^= 1u;
    }
    return total;
}

static bool t64_pc_verify_last_buffers(uint8_t *buffers[2],
                                      const uint32_t source_addr[2],
                                      const uint32_t bytes[2],
                                      uint32_t crc_source[2],
                                      uint32_t crc_buffer[2])
{
    enum { T64_PC_VERIFY_CHUNK_BYTES = 64u * 1024u };
    uint8_t *scratch = malloc_uncached(T64_PC_VERIFY_CHUNK_BYTES);
    if (!scratch) {
        t64_hwtelemetry_logf("ERROR,pc_verify_scratch_alloc_failed\n");
        return false;
    }
    bool ok = true;
    for (uint32_t i = 0; i < 2u; ++i) {
        if (!bytes[i]) {
            crc_source[i] = 0u;
            crc_buffer[i] = 0u;
            continue;
        }
        crc_buffer[i] = t64_crc32(buffers[i], bytes[i]);
        uint32_t crc_accum = 0xFFFFFFFFu;
        uint32_t checked = 0;
        bool buffer_match = true;
        while (checked < bytes[i]) {
            uint32_t chunk = bytes[i] - checked;
            if (chunk > T64_PC_VERIFY_CHUNK_BYTES)
                chunk = T64_PC_VERIFY_CHUNK_BYTES;
            dma_read(scratch, source_addr[i] + checked, chunk);
            crc_accum = t64_crc32_update(crc_accum, scratch, chunk);
            if (memcmp(buffers[i] + checked, scratch, chunk) != 0)
                buffer_match = false;
            checked += chunk;
        }
        crc_source[i] = ~crc_accum;
        ok &= buffer_match && (crc_source[i] == crc_buffer[i]);
    }
    free_uncached(scratch);
    return ok;
}

static bool t64_run_pc_probe(bool memory_expanded)
{
    uint32_t old_pi[4] = {0};
    bool pi_saved = false, cart_open = false, ok = true;
    t64_pc_pi_raw_t pi_raw[T64_PC_SIZE_COUNT][T64_PC_TRIALS] = {{{0}}};
    t64_pc_sample_raw_t sample_raw[T64_PC_SIZE_COUNT][T64_PC_TRIALS] = {{{0}}};
    if (!t64_init_cart(false))
        return false;
    cart_open = true;
    t64_capture_pi_timing(old_pi);
    pi_saved = true;
    if (!t64_set_pi_timing(5u, 5u, 15u, 1u)) {
        t64_hwtelemetry_logf("ERROR,pi_timing_set_failed\n");
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    t64_pi_asset_t asset;
    if (!t64_init_pi_asset(T64_PC_BUFFER_BYTES * 2u, &asset)) {
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    /* Two 2 MiB ping-pong buffers consume 4 MiB of the 7,597,480-byte cap. */
    if ((uint64_t)T64_PC_BUFFER_BYTES * 2u > T64_PC_RDRAM_CAP_BYTES) {
        t64_hwtelemetry_logf("ERROR,pc_buffers_exceed_rdram_cap\n");
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    uint8_t *buffers[2] = {
        malloc_uncached(T64_PC_BUFFER_BYTES),
        malloc_uncached(T64_PC_BUFFER_BYTES)
    };
    if (!buffers[0] || !buffers[1]) {
        t64_hwtelemetry_logf(
            "ERROR,pc_buffer_allocation_failed,buffer_bytes=%u"
            ",rdram_bytes=%d,rdram_cap=%u\n",
            T64_PC_BUFFER_BYTES, get_memory_size(),
            T64_PC_RDRAM_CAP_BYTES);
        if (buffers[0]) free_uncached(buffers[0]);
        if (buffers[1]) free_uncached(buffers[1]);
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    if (get_memory_size() < (int)(T64_PC_BUFFER_BYTES * 2u)) {
        t64_hwtelemetry_logf(
            "ERROR,pc_rdram_size_too_small,rdram_bytes=%d,required=%u\n",
            get_memory_size(), T64_PC_BUFFER_BYTES * 2u);
        free_uncached(buffers[0]);
        free_uncached(buffers[1]);
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    t64_init_rsp_fixture();
    dma_read_async(buffers[0], asset.aligned_base, T64_PC_BUFFER_BYTES);
    dma_wait();
    dma_read_async(buffers[1], asset.aligned_base + T64_PC_BUFFER_BYTES,
                   T64_PC_BUFFER_BYTES);
    dma_wait();

    rspq_block_t *cal = t64_make_rsp_block(buffers[0], T64_RSP_CAL_REPEAT);
    if (!cal) {
        t64_hwtelemetry_logf("ERROR,pc_rsp_calibration_block_failed\n");
        free_uncached(buffers[0]);
        free_uncached(buffers[1]);
        t64_probe_cleanup(old_pi, pi_saved, cart_open);
        return false;
    }
    uint32_t rsp_cal_ticks = t64_run_rsp_block(cal);
    rspq_block_free(cal);
    uint32_t ticks_per_repeat = rsp_cal_ticks / T64_RSP_CAL_REPEAT;
    if (!ticks_per_repeat)
        ticks_per_repeat = 1u;

    const uint32_t sizes[T64_PC_SIZE_COUNT] = {
        256u * 1024u, 512u * 1024u, 1024u * 1024u,
        2u * 1024u * 1024u, 4u * 1024u * 1024u
    };
    const uint32_t size_count = sizeof(sizes) / sizeof(sizes[0]);
    for (uint32_t s = 0; s < size_count; ++s) {
        uint32_t size = sizes[s];
        uint32_t segments = (size + T64_PC_BUFFER_BYTES - 1u) /
                           T64_PC_BUFFER_BYTES;
        uint32_t pi_only[3] = {0};
        for (uint32_t trial = 0; trial < 3u; ++trial) {
            uint32_t offset = (trial * size) %
                (asset.aligned_bytes - size + 1u);
            offset &= ~0xFu;
            pi_only[trial] = t64_pc_measure_pi(
                buffers, size, asset.aligned_base + offset);
            pi_raw[s][trial] = (t64_pc_pi_raw_t){
                .size = size, .sample = trial, .ticks = pi_only[trial]
            };
        }
        uint32_t pi_median = t64_pc_median3(pi_only[0],
                                            pi_only[1], pi_only[2]);
        uint32_t repeats = t64_pc_repeat_count(
            pi_median / segments, ticks_per_repeat);
        rspq_block_t *blocks[2] = {
            t64_make_rsp_block(buffers[0], repeats),
            t64_make_rsp_block(buffers[1], repeats)
        };
        if (!blocks[0] || !blocks[1]) {
            if (blocks[0]) rspq_block_free(blocks[0]);
            if (blocks[1]) rspq_block_free(blocks[1]);
            t64_hwtelemetry_logf(
                "ERROR,pc_rsp_block_failed,block_bytes=%" PRIu32 "\n",
                size);
            ok = false;
            continue;
        }

        fprintf(stderr,
            "T64RAW,PC_PI_BASE,%" PRIu32 ",0,%" PRIu32 "\n",
            size, pi_only[0]);
        fprintf(stderr,
            "T64RAW,PC_PI_BASE,%" PRIu32 ",1,%" PRIu32 "\n",
            size, pi_only[1]);
        fprintf(stderr,
            "T64RAW,PC_PI_BASE,%" PRIu32 ",2,%" PRIu32 "\n",
            size, pi_only[2]);

        for (uint32_t trial = 0; trial < 3u; ++trial) {
            uint32_t source_offset = (trial * size) %
                (asset.aligned_bytes - size + 1u);
            source_offset &= ~0xFu;
            uint32_t rsp_base_ticks = t64_pc_run_rsp_logical(
                blocks, segments, 0u);
            uint32_t last_source[2] = {0u, 0u};
            uint32_t last_bytes[2] = {0u, 0u};
            uint32_t current = 0u;
            uint32_t offset = 0u;
            uint64_t rsp_overlap_ticks = 0;
            uint32_t start = TICKS_READ();
            for (uint32_t segment = 0; segment < segments; ++segment) {
                uint32_t bytes = size - offset;
                if (bytes > T64_PC_BUFFER_BYTES)
                    bytes = T64_PC_BUFFER_BYTES;
                uint32_t dest = current ^ 1u;
                uint32_t source = asset.aligned_base + source_offset + offset;
                dma_read_async(buffers[dest], source, bytes);
                uint32_t rsp_start = TICKS_READ();
                rspq_block_run(blocks[current]);
                t64_rsp_drain(2000);
                uint32_t rsp_end = TICKS_READ();
                rsp_overlap_ticks += rsp_end - rsp_start;
                dma_wait();
                current = dest;
                last_source[dest] = source;
                last_bytes[dest] = bytes;
                offset += bytes;
            }
            uint32_t total_ticks = TICKS_READ() - start;
            uint32_t crc_src[2] = {0u, 0u}, crc_dst[2] = {0u, 0u};
            bool verify_ok = t64_pc_verify_last_buffers(
                buffers, last_source, last_bytes, crc_src, crc_dst);
            sample_raw[s][trial] = (t64_pc_sample_raw_t){
                .size = size,
                .sample = trial,
                .total_ticks = total_ticks,
                .pi_only_ticks = pi_only[trial],
                .rsp_base_ticks = rsp_base_ticks,
                .rsp_overlap_ticks = rsp_overlap_ticks,
                .repeats = repeats,
                .segments = segments,
                .verify_ok = verify_ok ? 1u : 0u,
                .crc_source = {crc_src[0], crc_src[1]},
                .crc_buffer = {crc_dst[0], crc_dst[1]},
            };
            t64_hwtelemetry_logf(
                "PC_SAMPLE,block_bytes=%" PRIu32 ",sample=%" PRIu32
                ",total_ticks=%" PRIu32 ",pi_only_ticks=%" PRIu32
                ",rsp_base_ticks=%" PRIu32 ",rsp_overlap_ticks=%" PRIu64
                ",repeats_per_segment=%" PRIu32 ",segments=%" PRIu32
                ",verify_ok=%u\n",
                size, trial, total_ticks, pi_only[trial], rsp_base_ticks,
                rsp_overlap_ticks, repeats, segments,
                verify_ok ? 1u : 0u);
            ok &= verify_ok;
        }
        rspq_block_free(blocks[0]);
        rspq_block_free(blocks[1]);
    }

    t64_hwtelemetry_logf(
        "META,kind=sd_streaming_pc,schema=1,ticks_per_second=%u"
        ",memory_expanded=%u,rdram_bytes=%d,rdram_cap_bytes=%u"
        ",buffer_bytes=%u,logical_sizes=262144_524288_1048576_2097152_4194304"
        ",max_transfer_segment_bytes=%u,rsp_cal_repeats=%u"
        ",rsp_cal_ticks=%" PRIu32 ",rsp_ticks_per_repeat=%" PRIu32 "\n",
        T64_PROBE_TICKS_PER_SECOND, memory_expanded ? 1u : 0u,
        get_memory_size(), T64_PC_RDRAM_CAP_BYTES, T64_PC_BUFFER_BYTES,
        T64_PC_BUFFER_BYTES, T64_RSP_CAL_REPEAT, rsp_cal_ticks,
        ticks_per_repeat);
    fflush(stderr);
    free_uncached(buffers[0]);
    free_uncached(buffers[1]);
    ok &= t64_probe_cleanup(old_pi, pi_saved, cart_open);
    fprintf(stderr,
        "T64RAW,PC_META,rdram_bytes=%d,rdram_cap=%u,buffer_bytes=%u"
        ",asset_aligned_base=%08" PRIx32 ",asset_aligned_alias=%08" PRIx32
        ",asset_aligned_bytes=%" PRIu32
        ",rsp_cal_repeats=%u,rsp_cal_ticks=%" PRIu32 "\n",
        get_memory_size(), T64_PC_RDRAM_CAP_BYTES, T64_PC_BUFFER_BYTES,
        asset.aligned_base, asset.aligned_alias, asset.aligned_bytes,
        T64_RSP_CAL_REPEAT, rsp_cal_ticks);
    for (uint32_t s = 0; s < T64_PC_SIZE_COUNT; ++s) {
        for (uint32_t trial = 0; trial < T64_PC_TRIALS; ++trial) {
            const t64_pc_pi_raw_t *pi = &pi_raw[s][trial];
            const t64_pc_sample_raw_t *sample = &sample_raw[s][trial];
            fprintf(stderr,
                "T64RAW,PC_PI_BASE,%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                pi->size, pi->sample, pi->ticks);
            fprintf(stderr,
                "T64RAW,PC_SAMPLE,%" PRIu32 ",%" PRIu32
                ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu64
                ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%08" PRIx32
                ",%08" PRIx32 ",%08" PRIx32 ",%08" PRIx32 "\n",
                sample->size, sample->sample, sample->total_ticks,
                sample->pi_only_ticks, sample->rsp_base_ticks,
                sample->rsp_overlap_ticks, sample->repeats,
                sample->segments, sample->verify_ok,
                sample->crc_source[0], sample->crc_buffer[0],
                sample->crc_source[1], sample->crc_buffer[1]);
        }
    }
    fflush(stderr);
    return ok;
}

#else
#error "T64_SD_STREAMING_PROBE_MODE must be 1 (P-A), 2 (P-B), or 3 (P-C)"
#endif

bool t64_sd_streaming_probe_run(bool memory_expanded)
{
    t64_hwtelemetry_logf(
        "META,sd_streaming_probe_mode=%u,ticks_per_second=%u"
        ",memory_expanded=%u,rdram_bytes=%d,pi_profile=5_5_15_1\n",
        T64_SD_STREAMING_PROBE_MODE, T64_PROBE_TICKS_PER_SECOND,
        memory_expanded ? 1u : 0u, get_memory_size());
#if T64_SD_STREAMING_PROBE_MODE == 1
    return t64_run_pa_probe(memory_expanded);
#elif T64_SD_STREAMING_PROBE_MODE == 2
    return t64_run_pb_probe(memory_expanded);
#elif T64_SD_STREAMING_PROBE_MODE == 3
    return t64_run_pc_probe(memory_expanded);
#endif
}
