#include <libdragon.h>
#include "../common/t64_pwd0.h"

#include <inttypes.h>
#include <malloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../crash_recovery.h"
#include "../hardware_telemetry.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"

#define SP_DMA_CASES 32u
#define CACHE_CASES 10u
#define GEMV_CASES 32u
#define CASE_COUNT (SP_DMA_CASES + CACHE_CASES + GEMV_CASES)
#define REPETITIONS 5u
#define RUN_COUNT (CASE_COUNT * REPETITIONS)
#define PI_BYTES (1024u * 1024u)
#define PI_ASSET_BYTES (PI_BYTES + 65536u)
#define MAX_SP_BYTES 4096u
#define CACHE_MAX_BYTES 65536u
#define GEMV_MAX_ROWS 128u
#define GEMV_COLS 512u
#define CACHE_LINE_BYTES 16u
#define GUARD_BYTES 16u
#define GUARD_PATTERN 0xA5u
#ifndef PI_EXPECTED_CRC
/* The native build script replaces this bootstrap value after its layout pass. */
#define PI_EXPECTED_CRC 0x9A65002Cu
#endif
#define PI_DRAM_REG (*(volatile uint32_t *)0xA4600000u)
#define PI_CART_REG (*(volatile uint32_t *)0xA4600004u)
#define PI_WR_LEN_REG (*(volatile uint32_t *)0xA460000Cu)
#define PI_STATUS_REG (*(volatile uint32_t *)0xA4600010u)
/* DOM1 timing is four separate registers (LAT, PWD, PGS, RLS). v1-v4 wrote the
 * ROM-header packed word into LAT alone, so "pi_pwd5" ran at LAT=5 with the
 * boot PWD/PGS/RLS (~5.3 MB/s measured) instead of pwd=5 (~14.8 MB/s). */
#define PI_BSD_DOM1_LAT_REG (*(volatile uint32_t *)0xA4600014u)
#define PI_BSD_DOM1_PWD_REG (*(volatile uint32_t *)0xA4600018u)
#define PI_BSD_DOM1_PGS_REG (*(volatile uint32_t *)0xA460001Cu)
#define PI_BSD_DOM1_RLS_REG (*(volatile uint32_t *)0xA4600020u)
#define PI_DOM1_PACK() ((PI_BSD_DOM1_LAT_REG & 0xFFu) | \
    ((PI_BSD_DOM1_PWD_REG & 0xFFu) << 8) | ((PI_BSD_DOM1_PGS_REG & 0xFu) << 16) | \
    ((PI_BSD_DOM1_RLS_REG & 0x3u) << 20))

static bool pi_dom1_set_packed(uint32_t packed)
{
    if (((packed >> 8) & 0xFFu) == 0u && !t64_pwd0_enable_or_boot()) return false;
    PI_BSD_DOM1_LAT_REG = packed & 0xFFu;
    PI_BSD_DOM1_PWD_REG = (packed >> 8) & 0xFFu;
    PI_BSD_DOM1_PGS_REG = (packed >> 16) & 0xFu;
    PI_BSD_DOM1_RLS_REG = (packed >> 20) & 0x3u;
    return true;
}

#define PI_DOM1_TIMINGS ((40u << 0) | (0u << 8) | (15u << 16) | (0u << 20)) /* PWD0 */
#define ROM2_AUX_REBOOT 0x54365242u

typedef enum {
    FAMILY_SP_DMA = 0,
    FAMILY_CACHE = 1,
    FAMILY_CPU_GEMV = 2,
} case_family_t;

typedef enum {
    MODE_SOLO = 0,
    MODE_PI = 1,
} run_mode_t;

typedef struct {
    uint16_t id;
    uint8_t family;
    uint8_t mode;
    uint16_t rows;
    uint16_t columns;
    uint32_t bytes;
    uint16_t rdram_mod16;
    uint16_t activation_kind;
    uint16_t weight_kind;
    uint16_t cache_mode;
    uint16_t read_passes;
    char label[48];
} probe_case_t;

typedef struct {
    uint8_t family;
    uint8_t sample;
    uint16_t case_id;
    uint32_t start;
    uint32_t issue;
    uint32_t work_start;
    uint32_t work_end;
    uint32_t pi_end;
    uint32_t result_crc;
    uint32_t pi_crc;
    uint8_t valid;
    uint8_t overlap;
} probe_record_t;

typedef struct {
    uint32_t start;
    uint32_t issue;
    uint32_t work_start;
    uint32_t work_end;
    uint32_t pi_end;
    uint32_t result_crc;
    uint32_t pi_crc;
    uint32_t valid;
    uint32_t overlap;
} work_result_t;

static probe_case_t g_cases[CASE_COUNT];
static probe_record_t g_records[RUN_COUNT];
static uint32_t g_record_count;
static uint32_t g_crc_table[256];
static volatile uint32_t g_sink;

static uint8_t *g_sp_source_storage;
static uint8_t *g_sp_source;
static uint8_t *g_sp_verify_storage;
static uint8_t *g_sp_verify;
static uint8_t *g_sp_dmem_seed;
static uint8_t *g_cache_data;
static uint8_t *g_weights_i8;
static uint8_t *g_weights_i4;
static int8_t *g_activation_i8;
static int16_t *g_activation_i16;
static int32_t *g_gemv_output;
static int64_t *g_gemv_oracle;
static uint8_t *g_pi_storage;
static uint8_t *g_pi_buffer;
static uint8_t *g_pi_expected;
static uint32_t g_pi_asset_base;
static uint32_t g_pi_source;
static uint32_t g_pi_crc;

static uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void crc32_init(void)
{
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (uint32_t bit = 0; bit < 8u; ++bit)
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(c & 1u));
        g_crc_table[i] = c;
    }
}

static uint32_t crc32_bytes(const uint8_t *data, uint32_t bytes)
{
    uint32_t crc = UINT32_MAX;
    for (uint32_t i = 0; i < bytes; ++i)
        crc = (crc >> 8) ^ g_crc_table[(crc ^ data[i]) & 0xFFu];
    return ~crc;
}

static uint32_t physical_address(const void *p)
{
    return (uint32_t)(uintptr_t)p & 0x1FFFFFFFu;
}

static bool ranges_overlap(const void *a, uint32_t a_bytes,
                           const void *b, uint32_t b_bytes)
{
    uint32_t a0 = physical_address(a), b0 = physical_address(b);
    uint32_t a1 = a0 + a_bytes, b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

static void case_add(uint8_t family, uint8_t mode, const char *label,
                     uint32_t bytes, uint16_t mod16, uint16_t rows,
                     uint16_t activation_kind, uint16_t weight_kind,
                     uint16_t cache_mode, uint16_t read_passes)
{
    probe_case_t *c = &g_cases[g_record_count++];
    c->id = g_record_count - 1u;
    c->family = family;
    c->mode = mode;
    c->rows = rows;
    c->columns = GEMV_COLS;
    c->bytes = bytes;
    c->rdram_mod16 = mod16;
    c->activation_kind = activation_kind;
    c->weight_kind = weight_kind;
    c->cache_mode = cache_mode;
    c->read_passes = read_passes;
    snprintf(c->label, sizeof(c->label), "%s", label);
}

static bool build_cases(void)
{
    static const uint16_t sizes[] = {32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u};
    static const uint32_t working_sets[] = {4096u, 8192u, 16384u, 32768u, 65536u};
    for (uint32_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        for (uint32_t oi = 0; oi < 2u; ++oi) {
            uint16_t offset = (uint16_t)(oi * 8u);
            for (uint32_t mode = 0; mode < 2u; ++mode) {
                char label[48];
                snprintf(label, sizeof(label), "sp_%u_mod16_%u_%s", sizes[si], offset,
                    mode ? "pi_pwd5" : "solo");
                case_add(FAMILY_SP_DMA, (uint8_t)mode, label, sizes[si], offset,
                    0u, 0u, 0u, 0u, 0u);
            }
        }
    }
    for (uint32_t si = 0; si < sizeof(working_sets) / sizeof(working_sets[0]); ++si) {
        uint32_t size = working_sets[si];
        uint16_t cache_mode = size == 4096u ? 0u : 1u;
        uint16_t passes = size == 4096u ? 64u : 1u;
        for (uint32_t mode = 0; mode < 2u; ++mode) {
            char label[48];
            snprintf(label, sizeof(label), "cache_%u_%s_%s", (unsigned)size,
                cache_mode ? "cold_stream" : "warm_4k", mode ? "pi_pwd5" : "solo");
            case_add(FAMILY_CACHE, (uint8_t)mode, label, size, 0u, 0u,
                0u, 0u, cache_mode, passes);
        }
    }
    for (uint32_t weight = 0; weight < 2u; ++weight) {
        for (uint32_t activation = 0; activation < 2u; ++activation) {
            for (uint32_t rows = 64u; rows <= 128u; rows += 64u) {
                for (uint32_t cache = 0; cache < 2u; ++cache) {
                    for (uint32_t mode = 0; mode < 2u; ++mode) {
                        char label[48];
                        const char *w = weight ? "i4" : "i8";
                        const char *a = activation ? "i16" : "i8";
                        snprintf(label, sizeof(label), "gemv_%s_%s_%u_%s_%s", w, a,
                            (unsigned)rows, cache ? "cold_weights" : "warm_replay",
                            mode ? "pi_pwd5" : "solo");
                        uint16_t weight_bytes = (uint16_t)(rows * GEMV_COLS / (weight ? 2u : 1u));
                        case_add(FAMILY_CPU_GEMV, (uint8_t)mode, label,
                            weight_bytes, 0u, (uint16_t)rows,
                            (uint16_t)activation, (uint16_t)weight,
                            (uint16_t)cache, 0u);
                    }
                }
            }
        }
    }
    bool count_ok = g_record_count == CASE_COUNT;
    g_record_count = 0;
    return count_ok;
}

static bool alloc_and_initialize(void)
{
    g_sp_source_storage = memalign(16u, MAX_SP_BYTES + 8u + 2u * GUARD_BYTES);
    g_sp_verify_storage = memalign(16u, MAX_SP_BYTES + 2u * GUARD_BYTES);
    g_sp_dmem_seed = memalign(16u, MAX_SP_BYTES);
    g_cache_data = memalign(32u, CACHE_MAX_BYTES);
    g_weights_i8 = memalign(16u, GEMV_MAX_ROWS * GEMV_COLS);
    g_weights_i4 = memalign(16u, GEMV_MAX_ROWS * GEMV_COLS / 2u);
    g_activation_i8 = memalign(16u, GEMV_COLS);
    g_activation_i16 = memalign(16u, GEMV_COLS * sizeof(*g_activation_i16));
    g_gemv_output = memalign(16u, GEMV_MAX_ROWS * sizeof(*g_gemv_output));
    g_gemv_oracle = memalign(16u, GEMV_MAX_ROWS * sizeof(*g_gemv_oracle));
    g_pi_storage = malloc_uncached(PI_BYTES + 2u * GUARD_BYTES);
    g_pi_expected = malloc_uncached(PI_BYTES);
    if (!g_sp_source_storage || !g_sp_verify_storage || !g_sp_dmem_seed ||
        !g_cache_data || !g_weights_i8 || !g_weights_i4 || !g_activation_i8 ||
        !g_activation_i16 || !g_gemv_output || !g_gemv_oracle ||
        !g_pi_storage || !g_pi_expected)
        return false;

    g_sp_source = g_sp_source_storage + GUARD_BYTES;
    g_sp_verify = g_sp_verify_storage + GUARD_BYTES;
    g_pi_buffer = g_pi_storage + GUARD_BYTES;
    memset(g_sp_source_storage, GUARD_PATTERN, MAX_SP_BYTES + 8u + 2u * GUARD_BYTES);
    memset(g_sp_verify_storage, GUARD_PATTERN, MAX_SP_BYTES + 2u * GUARD_BYTES);
    memset(g_pi_storage, GUARD_PATTERN, PI_BYTES + 2u * GUARD_BYTES);
    for (uint32_t i = 0; i < MAX_SP_BYTES + 8u; ++i)
        g_sp_source[i] = (uint8_t)(i * 37u + (i >> 3) + 0xA5u);
    for (uint32_t i = 0; i < MAX_SP_BYTES; ++i)
        g_sp_dmem_seed[i] = (uint8_t)(0x6Cu ^ (i * 13u));
    for (uint32_t i = 0; i < CACHE_MAX_BYTES / sizeof(uint32_t); ++i) {
        static uint32_t cache_rng = 0x13579BDFu;
        ((uint32_t *)g_cache_data)[i] = xorshift32(&cache_rng);
    }

    uint32_t state = 0x243F6A88u;
    for (uint32_t i = 0; i < GEMV_MAX_ROWS * GEMV_COLS; ++i) {
        state = xorshift32(&state);
        g_weights_i8[i] = (int8_t)((int32_t)((state >> 8) % 255u) - 127);
    }
    state = 0x243F6A88u ^ 0x10000u;
    memset(g_weights_i4, 0, GEMV_MAX_ROWS * GEMV_COLS / 2u);
    for (uint32_t i = 0; i < GEMV_MAX_ROWS * GEMV_COLS; ++i) {
        state = xorshift32(&state);
        int32_t w = (int32_t)((state >> 8) % 16u) - 8;
        uint8_t nibble = (uint8_t)w & 0x0Fu;
        if ((i & 1u) == 0u)
            g_weights_i4[i >> 1] = (uint8_t)(nibble << 4);
        else
            g_weights_i4[i >> 1] |= nibble;
    }
    state = 0x85EBCA6Bu;
    for (uint32_t i = 0; i < GEMV_COLS; ++i) {
        state = xorshift32(&state);
        g_activation_i8[i] = (int8_t)((int32_t)((state >> 8) % 31u) - 15);
    }
    state = 0x85EBCA6Bu ^ 0x1000u;
    for (uint32_t i = 0; i < GEMV_COLS; ++i) {
        state = xorshift32(&state);
        g_activation_i16[i] = (int16_t)((int32_t)((state >> 8) % 2047u) - 1023);
    }
    data_cache_hit_writeback(g_sp_source, MAX_SP_BYTES + 8u);
    data_cache_hit_writeback(g_cache_data, CACHE_MAX_BYTES);
    data_cache_hit_writeback(g_weights_i8, GEMV_MAX_ROWS * GEMV_COLS);
    data_cache_hit_writeback(g_weights_i4, GEMV_MAX_ROWS * GEMV_COLS / 2u);
    data_cache_hit_writeback(g_activation_i8, GEMV_COLS);
    data_cache_hit_writeback(g_activation_i16, GEMV_COLS * sizeof(*g_activation_i16));
    return true;
}

static bool setup_pi_source(void)
{
    debugf("T64BENCH,PROBE_ROM2,INIT,DFS_BEGIN\n");
    if (dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS) {
        debugf("T64BENCH,PROBE_ROM2,INIT,DFS_FAILED\n");
        return false;
    }
    debugf("T64BENCH,PROBE_ROM2,INIT,DFS_DONE\n");
    g_pi_asset_base = dfs_rom_addr("probe_rom2_pi.bin");
    int asset_bytes = dfs_rom_size("probe_rom2_pi.bin");
    debugf("T64BENCH,PROBE_ROM2,INIT,PI_ASSET,base=%08" PRIx32 ",bytes=%d\n",
        g_pi_asset_base, asset_bytes);
    if (!g_pi_asset_base || asset_bytes < (int)PI_ASSET_BYTES)
        return false;
    uint32_t source_offset = (0x10000u - (g_pi_asset_base & 0xFFFFu)) & 0xFFFFu;
    if (source_offset + PI_BYTES > (uint32_t)asset_bytes)
        return false;
    g_pi_source = g_pi_asset_base + source_offset;
    debugf("T64BENCH,PROBE_ROM2,INIT,PI_REFERENCE_DMA_BEGIN,source=%08" PRIx32
        ",bytes=%u\n", g_pi_source, PI_BYTES);
    dma_read(g_pi_expected, g_pi_source, PI_BYTES);
    debugf("T64BENCH,PROBE_ROM2,INIT,PI_REFERENCE_DMA_DONE\n");
    g_pi_crc = crc32_bytes(g_pi_expected, PI_BYTES);
    debugf("T64BENCH,PROBE_ROM2,INIT,PI_REFERENCE_CRC=%08" PRIx32 "\n", g_pi_crc);
    return g_pi_crc == PI_EXPECTED_CRC;
}

static int32_t int4_weight(const uint8_t *weights, uint32_t index)
{
    uint8_t packed = weights[index >> 1];
    uint8_t nibble = (index & 1u) ? (packed & 0x0Fu) : (packed >> 4);
    return nibble >= 8u ? (int32_t)nibble - 16 : (int32_t)nibble;
}

static void gemv_fast(const probe_case_t *c)
{
    const int8_t *w8 = (const int8_t *)g_weights_i8;
    const int8_t *a8 = g_activation_i8;
    const int16_t *a16 = g_activation_i16;
    for (uint32_t row = 0; row < c->rows; ++row) {
        int32_t acc = 0;
        uint32_t base = row * GEMV_COLS;
        for (uint32_t k = 0; k < GEMV_COLS; ++k) {
            int32_t w = c->weight_kind ? int4_weight(g_weights_i4, base + k) : w8[base + k];
            int32_t a = c->activation_kind ? a16[k] : a8[k];
            acc += w * a;
        }
        g_gemv_output[row] = acc;
    }
}

static bool gemv_oracle_and_crc(const probe_case_t *c, uint32_t *out_crc)
{
    const int8_t *w8 = (const int8_t *)g_weights_i8;
    for (uint32_t row = 0; row < c->rows; ++row) {
        int64_t acc = 0;
        uint32_t base = row * GEMV_COLS;
        for (uint32_t k = 0; k < GEMV_COLS; ++k) {
            int32_t w = c->weight_kind ? int4_weight(g_weights_i4, base + k) : w8[base + k];
            int32_t a = c->activation_kind ? g_activation_i16[k] : g_activation_i8[k];
            acc += (int64_t)w * a;
        }
        g_gemv_oracle[row] = acc;
        if (acc != g_gemv_output[row] || acc < INT32_MIN || acc > INT32_MAX)
            return false;
    }
    *out_crc = crc32_bytes((const uint8_t *)g_gemv_output,
        c->rows * sizeof(*g_gemv_output));
    return true;
}

static uint32_t cache_read(const probe_case_t *c)
{
    volatile const uint32_t *data = (volatile const uint32_t *)g_cache_data;
    uint32_t words = c->bytes / sizeof(uint32_t);
    uint32_t checksum = 0x9E3779B9u;
    for (uint32_t pass = 0; pass < c->read_passes; ++pass) {
        uint32_t stride = c->bytes == 4096u ? 1u : CACHE_LINE_BYTES / sizeof(uint32_t);
        for (uint32_t i = 0; i < words; i += stride)
            checksum = (checksum << 5) ^ (checksum >> 27) ^ data[i];
    }
    g_sink ^= checksum;
    return checksum;
}

static bool guards_ok(const uint8_t *storage, uint32_t before,
                      uint32_t payload, uint32_t after)
{
    for (uint32_t i = 0; i < before; ++i)
        if (storage[i] != GUARD_PATTERN) return false;
    for (uint32_t i = 0; i < after; ++i)
        if (storage[before + payload + i] != GUARD_PATTERN) return false;
    return true;
}

static bool prepare_sp_dmem(const probe_case_t *c)
{
    rsp_load_data(g_sp_dmem_seed, MAX_SP_BYTES, 0u);
    data_cache_hit_writeback(g_sp_source + c->rdram_mod16, c->bytes);
    return true;
}

static void run_sp_dma_timed(const probe_case_t *c, work_result_t *r)
{
    r->work_start = TICKS_READ();
    /* libdragon rsp_load_data is synchronous; API entry is the issue boundary. */
    rsp_load_data(g_sp_source + c->rdram_mod16, c->bytes, 0u);
    r->work_end = TICKS_READ();
}

static uint32_t validate_sp_dma(const probe_case_t *c, bool *valid)
{
    rsp_read_data(g_sp_verify, MAX_SP_BYTES, 0u);
    data_cache_hit_invalidate(g_sp_verify, MAX_SP_BYTES);
    bool exact = memcmp(g_sp_verify, g_sp_source + c->rdram_mod16, c->bytes) == 0 &&
        memcmp(g_sp_verify + c->bytes, g_sp_dmem_seed + c->bytes,
               MAX_SP_BYTES - c->bytes) == 0;
    *valid = exact && guards_ok(g_sp_source_storage, GUARD_BYTES,
        MAX_SP_BYTES + 8u, GUARD_BYTES) &&
        guards_ok(g_sp_verify_storage, GUARD_BYTES, MAX_SP_BYTES, GUARD_BYTES);
    return *valid ? crc32_bytes(g_sp_verify, c->bytes) : 0u;
}

static void prepare_cache(const probe_case_t *c)
{
    if (c->cache_mode)
        data_cache_hit_invalidate(g_cache_data, c->bytes);
    else
        (void)cache_read(c); /* warm 4 KiB set before the timer */
}

static uint32_t validate_cache(const probe_case_t *c, bool *valid)
{
    uint32_t crc = crc32_bytes(g_cache_data, c->bytes);
    *valid = guards_ok(g_sp_source_storage, GUARD_BYTES,
        MAX_SP_BYTES + 8u, GUARD_BYTES);
    return *valid ? crc : 0u;
}

static void prepare_gemv(const probe_case_t *c)
{
    uint32_t weight_bytes = c->bytes;
    const void *weights = c->weight_kind ? (const void *)g_weights_i4 : (const void *)g_weights_i8;
    if (c->cache_mode)
        data_cache_hit_writeback_invalidate((void *)weights, weight_bytes);
    else
        gemv_fast(c); /* warm replay; full matrix exceeds the 8 KiB D-cache */
    data_cache_hit_writeback_invalidate(g_gemv_output,
        c->rows * sizeof(*g_gemv_output));
}

static void run_gemv_timed(const probe_case_t *c, work_result_t *r)
{
    r->work_start = TICKS_READ();
    gemv_fast(c);
    r->work_end = TICKS_READ();
}

static uint32_t validate_gemv(const probe_case_t *c, bool *valid)
{
    uint32_t crc = 0;
    *valid = gemv_oracle_and_crc(c, &crc);
    return *valid ? crc : 0u;
}

static void prepare_work(const probe_case_t *c)
{
    if (c->family == FAMILY_SP_DMA) {
        (void)prepare_sp_dmem(c);
    } else if (c->family == FAMILY_CACHE) {
        prepare_cache(c);
    } else {
        prepare_gemv(c);
    }
}

static void perform_work_timed(const probe_case_t *c, work_result_t *r)
{
    if (c->family == FAMILY_SP_DMA)
        run_sp_dma_timed(c, r);
    else if (c->family == FAMILY_CACHE) {
        r->work_start = TICKS_READ();
        (void)cache_read(c);
        r->work_end = TICKS_READ();
    } else
        run_gemv_timed(c, r);
}

static bool validate_work(const probe_case_t *c, work_result_t *r)
{
    bool valid = false;
    if (c->family == FAMILY_SP_DMA)
        r->result_crc = validate_sp_dma(c, &valid);
    else if (c->family == FAMILY_CACHE)
        r->result_crc = validate_cache(c, &valid);
    else
        r->result_crc = validate_gemv(c, &valid);
    r->valid = valid;
    return valid;
}

static bool validate_pi_buffer(uint32_t *observed_crc)
{
    uint32_t crc = crc32_bytes(g_pi_buffer, PI_BYTES);
    bool exact = memcmp(g_pi_buffer, g_pi_expected, PI_BYTES) == 0;
    bool guards = guards_ok(g_pi_storage, GUARD_BYTES, PI_BYTES, GUARD_BYTES);
    *observed_crc = crc;
    return exact && guards && crc == g_pi_crc;
}

static uint32_t pi_raw_progress(void)
{
    uint32_t base = physical_address(g_pi_buffer);
    uint32_t current = PI_DRAM_REG & 0x1FFFFFFFu;
    if (current >= base)
        return current - base > PI_BYTES ? PI_BYTES : current - base;
    return (PI_STATUS_REG & 3u) == 0u ? PI_BYTES : 0u;
}

static bool pi_raw_start(work_result_t *r, uint32_t *dom1_saved)
{
    uint32_t idle_start = TICKS_READ();
    while (PI_STATUS_REG & 3u) {
        if ((uint32_t)(TICKS_READ() - idle_start) > TICKS_PER_SECOND)
            return false;
    }
    *dom1_saved = PI_DOM1_PACK();
    if (!pi_dom1_set_packed(PI_DOM1_TIMINGS)) return false;
    PI_STATUS_REG = 2u;
    r->start = TICKS_READ();
    PI_DRAM_REG = physical_address(g_pi_buffer);
    PI_CART_REG = g_pi_source & 0x1FFFFFFFu;
    r->issue = TICKS_READ();
    PI_WR_LEN_REG = PI_BYTES - 1u;
    return true;
}

static bool pi_raw_wait(void)
{
    uint32_t wait_start = TICKS_READ();
    while (PI_STATUS_REG & 3u) {
        if ((uint32_t)(TICKS_READ() - wait_start) > TICKS_PER_SECOND) {
            PI_STATUS_REG = 3u;
            return false;
        }
    }
    PI_STATUS_REG = 2u;
    return true;
}

static bool run_case(const probe_case_t *c, uint8_t sample, bool record)
{
    work_result_t r = {0};
    prepare_work(c);
    if (c->mode == MODE_PI) {
        uint32_t dom1_saved = 0u;
        if (!pi_raw_start(&r, &dom1_saved))
            return false;
        unsigned long progress_before = 0ul;
        uint32_t progress_wait_start = TICKS_READ();
        while (progress_before == 0ul &&
               (PI_STATUS_REG & 3u) != 0u &&
               (uint32_t)(TICKS_READ() - progress_wait_start) < TICKS_PER_SECOND)
            progress_before = pi_raw_progress();
        perform_work_timed(c, &r);
        unsigned long progress_after = pi_raw_progress();
        bool still_busy = (PI_STATUS_REG & 3u) != 0u;
        r.overlap = progress_before > 0ul && progress_before < PI_BYTES &&
            progress_after < PI_BYTES && still_busy;
        bool pi_done = pi_raw_wait();
        pi_dom1_set_packed(dom1_saved);
        r.pi_end = TICKS_READ();
        bool pi_ok = validate_pi_buffer(&r.pi_crc);
        r.valid = pi_done && validate_work(c, &r) && pi_ok;
    } else {
        /* Solo runs retain raw CP0 API-entry and completion boundaries. */
        perform_work_timed(c, &r);
        r.start = r.work_start;
        r.issue = r.work_start;
        r.pi_end = 0u;
        r.pi_crc = 0u;
        r.overlap = 0u;
        r.valid = validate_work(c, &r);
    }

    if (!r.valid)
        return false;
    if (record) {
        if (g_record_count >= RUN_COUNT)
            return false;
        probe_record_t *out = &g_records[g_record_count++];
        out->family = c->family;
        out->case_id = c->id;
        out->sample = sample;
        out->start = r.start;
        out->issue = r.issue;
        out->work_start = r.work_start;
        out->work_end = r.work_end;
        out->pi_end = r.pi_end;
        out->result_crc = r.result_crc;
        out->pi_crc = r.pi_crc;
        out->valid = r.valid;
        out->overlap = r.overlap;
    }
    return true;
}

static uint32_t next_rng(uint32_t *state)
{
    return xorshift32(state);
}

static bool execute_schedule(void)
{
    /* One unrecorded warmup per exact case/condition. */
    debugf("T64BENCH,PROBE_ROM2,WARMUPS_BEGIN,cases=%u\n", CASE_COUNT);
    for (uint32_t i = 0; i < CASE_COUNT; ++i)
        if (!run_case(&g_cases[i], 0xFFu, false))
            return false;
    debugf("T64BENCH,PROBE_ROM2,WARMUPS_DONE\n");

    uint32_t rng = 0x20261019u;
    for (uint32_t sample = 0; sample < REPETITIONS; ++sample) {
        debugf("T64BENCH,PROBE_ROM2,SAMPLE_BEGIN,index=%" PRIu32 ",total=%u\n",
            sample + 1u, REPETITIONS);
        uint16_t order[CASE_COUNT];
        for (uint32_t i = 0; i < CASE_COUNT; ++i)
            order[i] = (uint16_t)i;
        for (uint32_t i = CASE_COUNT - 1u; i > 0u; --i) {
            uint32_t j = next_rng(&rng) % (i + 1u);
            uint16_t tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }
        for (uint32_t n = 0; n < CASE_COUNT; ++n)
            if (!run_case(&g_cases[order[n]], (uint8_t)sample, true))
                return false;
        debugf("T64BENCH,PROBE_ROM2,SAMPLE_DONE,index=%" PRIu32 ",total=%u\n",
            sample + 1u, REPETITIONS);
    }
    return g_record_count == RUN_COUNT;
}

static const char *family_tag(uint8_t family)
{
    return family == FAMILY_SP_DMA ? "SP_DMA" :
        (family == FAMILY_CACHE ? "CACHE" : "CPU");
}

static void emit_capture(bool passed, uint32_t dom1_before)
{
    const char *meta =
        "META,kind=probe_rom2,schema=1,ticks_per_second=46875000,"
        "count_clock_domain=cp0_count,pi_timing=5/5/15/1,"
        "record_fields=case_id|sample|start|issue|work_start|work_end|pi_end|result_crc32|pi_crc32|valid|overlap";
    t64_hwtelemetry_logf("%s\n", meta);
    debugf("%s\n", meta);
    t64_hwtelemetry_logf(
        "T64BENCH,PROBE_ROM2_SETUP,pi_bytes=%u,pi_source=%08" PRIx32
        ",pi_source_offset=%" PRIu32 ",pi_crc=%08" PRIx32
        ",dom1_before=%08" PRIx32 ",dom1_after=%08" PRIx32
        ",case_count=%u,repetitions=%u,records=%" PRIu32 "\n",
        PI_BYTES, g_pi_source, g_pi_source - g_pi_asset_base, g_pi_crc,
        dom1_before, PI_DOM1_PACK(), CASE_COUNT, REPETITIONS, g_record_count);
    debugf("T64BENCH,PROBE_ROM2_SETUP,pi_bytes=%u,pi_source=%08" PRIx32
        ",pi_source_offset=%" PRIu32 ",pi_crc=%08" PRIx32
        ",dom1_before=%08" PRIx32 ",dom1_after=%08" PRIx32
        ",case_count=%u,repetitions=%u,records=%" PRIu32 "\n",
        PI_BYTES, g_pi_source, g_pi_source - g_pi_asset_base, g_pi_crc,
        dom1_before, PI_DOM1_PACK(), CASE_COUNT, REPETITIONS, g_record_count);
    for (uint32_t i = 0; i < g_record_count; ++i) {
        const probe_record_t *r = &g_records[i];
        char row[160];
        snprintf(row, sizeof(row), "%s,%u,%u,%08" PRIx32 ",%08" PRIx32
            ",%08" PRIx32 ",%08" PRIx32 ",%08" PRIx32
            ",%08" PRIx32 ",%08" PRIx32 ",%u,%u",
            family_tag(r->family), r->case_id, r->sample, r->start,
            r->issue, r->work_start, r->work_end, r->pi_end,
            r->result_crc, r->pi_crc, r->valid, r->overlap);
        t64_hwtelemetry_logf("%s\n", row);
        debugf("%s\n", row);
    }
    t64_hwtelemetry_logf("STATUS,probe_rom2,%s\n", passed ? "passed" : "failed");
    debugf("STATUS,probe_rom2,%s\n", passed ? "passed" : "failed");
    if (passed) {
        t64_hwtelemetry_logf("T64BENCH,PROBE_ROM2_DONE,1\n");
        debugf("T64BENCH,PROBE_ROM2_DONE,1\n");
    } else {
        t64_hwtelemetry_logf("T64BENCH,PROBE_ROM2_DONE,0\n");
        debugf("T64BENCH,PROBE_ROM2_DONE,0\n");
    }
    t64_hwtelemetry_flush(passed);
}

static void wait_for_aux_reboot(void)
{
    for (;;) {
        uint32_t message = sc64aux_poll();
        if (message == ROM2_AUX_REBOOT || message == SC64_AUX_REBOOT)
            sc64aux_reboot();
        wait_ms(10u);
    }
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("probe_rom2", T64_BUILD_SHA);

    bool usb_log = debug_init_usblog();
    bool emu_log = debug_init_emulog();
    debugf("T64BENCH,PROBE_ROM2,INIT,DEBUG_READY,usb=%u,emu=%u\n",
        usb_log ? 1u : 0u, emu_log ? 1u : 0u);
    t64_hwtelemetry_init();
    debugf("T64BENCH,PROBE_ROM2,INIT,TELEMETRY_READY\n");
    sc64aux_init(NULL);
    debugf("T64BENCH,PROBE_ROM2,INIT,AUX_READY\n");
    rsp_init();
    debugf("T64BENCH,PROBE_ROM2,INIT,RSP_READY\n");
    crc32_init();
    debugf("T64BENCH,PROBE_ROM2,INIT,CRC_READY\n");

    uint32_t dom1_before = PI_DOM1_PACK();
    debugf("T64BENCH,PROBE_ROM2,INIT,BUILD_CASES_BEGIN\n");
    debugf("T64BENCH,PROBE_ROM2,INIT,PI_TIMING_DEFERRED_UNTIL_MEASUREMENT\n");
    if (!build_cases() || g_record_count != 0u || !alloc_and_initialize() ||
        !setup_pi_source()) {
        t64_hwtelemetry_logf("META,kind=probe_rom2,schema=1,ticks_per_second=46875000\n");
        t64_hwtelemetry_logf("ERROR,probe_rom2_initialization_failed,usb_log=%u,emu_log=%u\n",
            usb_log ? 1u : 0u, emu_log ? 1u : 0u);
        debugf("T64BENCH,PROBE_ROM2,ERROR,INITIALIZATION_FAILED\n");
        t64_hwtelemetry_flush(false);
        wait_for_aux_reboot();
    }
    debugf("T64BENCH,PROBE_ROM2,INIT,COMPLETE,dom1_before=%08" PRIx32
        ",dom1_now=%08" PRIx32 "\n", dom1_before, PI_DOM1_PACK());

    bool disjoint = !ranges_overlap(g_pi_buffer, PI_BYTES, g_sp_source, MAX_SP_BYTES + 8u) &&
        !ranges_overlap(g_pi_buffer, PI_BYTES, g_cache_data, CACHE_MAX_BYTES) &&
        !ranges_overlap(g_pi_buffer, PI_BYTES, g_weights_i8, GEMV_MAX_ROWS * GEMV_COLS) &&
        !ranges_overlap(g_pi_buffer, PI_BYTES, g_weights_i4, GEMV_MAX_ROWS * GEMV_COLS / 2u);
    bool passed = disjoint && execute_schedule();
    emit_capture(passed, dom1_before);
    wait_for_aux_reboot();
    return 0;
}
