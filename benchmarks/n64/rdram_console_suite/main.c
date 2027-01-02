/*
 * Tensor64 RDRAM console suite v1 - stock RI/RDRAM with profiled PI windows.
 *
 * One ROM, one cold boot, stock RI/RDRAM timing.  The recovery island is
 * physical chip 0 (domain 0, 0x000000-0x1FFFFF): text, data, bss, heap and the
 * relocated stack live below 0x200000 and the runtime layout check enforces it
 * before any test region is touched.  Timed targets are the onboard selector-2
 * window (0x200000) and the coupled Expansion Pak selector-4 and selector-6
 * windows (0x400000, 0x600000).
 *
 * Address-to-device mapping, aliasing, row hit/conflict, bank and selector
 * crossings, sequential and strided cached/uncached traffic, PI cart DMA at
 * three lengths, SP DMA in both directions, concurrent PI+SP, a T64 weight/KV
 * staging trace, bit patterns, CRCs and 1/10/60 s retention are recorded as
 * T64RDSUITE rows.  Only PI Domain 1 is changed and restored per repetition.
 */
#include <libdragon.h>
#include "../common/t64_pwd0.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "cases_gen.h"
#include "../common/t64_status.h"

#ifndef T64_RDSUITE_BUILD_ID
#define T64_RDSUITE_BUILD_ID "unbuilt"
#endif

#define ROM_ID "t64_rdram_console_suite_v1"
#define TOKEN "T64RDSUITE,"
#define COUNT_HZ 46875000u
#define MIB (1024u * 1024u)
#define DOMAIN_BYTES (2u * MIB)
#define ISLAND_BYTES (2u * MIB)
#define ISLAND_HEAP_LIMIT 0x00080000u
#define ISLAND_STACK_FLOOR 0x00080000u
#define ISLAND_STACK_LIMIT 0x00200000u
#define CPU_BYTES (64u * 1024u)
#define SP_BYTES (64u * 1024u)
#define SP_XFER_BYTES 1024u
#define PI_ASSET "suite_pi.bin"
#define PI_ASSET_BYTES (512u * 1024u)
#define PI_4K_BYTES (4u * 1024u)
#define PI_64K_BYTES (64u * 1024u)
#define PI_256K_BYTES (256u * 1024u)
#define STAGING_BYTES (8u * 1024u)
#define GATHER_WORDS 256u
#define PATTERN_BYTES 2048u
#define RETENTION_BYTES 4096u
#define ISLAND_CANARY_WORDS 64u
#define PI_BUSY_MASK 3u
#define SP_BUSY_MASK 0xCu

#define V32(a) (*(volatile uint32_t *)(uintptr_t)(a))
#define KSEG1(phys) ((uintptr_t)(0xA0000000u | (uint32_t)(phys)))
#define KSEG0(phys) ((uintptr_t)(0x80000000u | (uint32_t)(phys)))

#define SP_MEM_ADDR_REG V32(0xA4040000u)
#define SP_DRAM_ADDR_REG V32(0xA4040004u)
#define SP_RD_LEN_REG V32(0xA4040008u)
#define SP_WR_LEN_REG V32(0xA404000Cu)
#define SP_STATUS_REG V32(0xA4040010u)
#define MI_MODE_REG V32(0xA4300000u)
#define MI_VERSION_REG V32(0xA4300004u)
#define VI_CONTROL_REG V32(0xA4400000u)
#define PI_DRAM_REG V32(0xA4600000u)
#define PI_CART_REG V32(0xA4600004u)
#define PI_WR_LEN_REG V32(0xA460000Cu)
#define PI_STATUS_REG V32(0xA4600010u)
#define PI_LAT_REG V32(0xA4600014u)
#define PI_PWD_REG V32(0xA4600018u)
#define PI_PGS_REG V32(0xA460001Cu)
#define PI_RLS_REG V32(0xA4600020u)

#define RI_MODE_REG V32(0xA4700000u)
#define RI_CONFIG_REG V32(0xA4700004u)
#define RI_CURRENT_LOAD_REG V32(0xA4700008u)
#define RI_SELECT_REG V32(0xA470000Cu)
#define RI_REFRESH_REG V32(0xA4700010u)
#define RI_LATENCY_REG V32(0xA4700014u)
#define RI_RERROR_REG V32(0xA4700018u)
#define RI_WERROR_REG V32(0xA470001Cu)

#if T64_SUITE_PWD != 0 && T64_SUITE_PWD != 3 && T64_SUITE_PWD != 4
#error "Build with PWD0 (0, default) or E3fix (3) or stock (4) PI profile"
#endif

extern char *__heap_top;

enum { REG_COUNT = 7, DOMAIN_COUNT = 4 };
static const unsigned g_domain_chip[DOMAIN_COUNT] = { 0, 2, 4, 6 };
static const unsigned g_expected_ids[DOMAIN_COUNT] = { 0, 2, 4, 4 };
static const unsigned g_rdram_regs[REG_COUNT] = { 2, 3, 4, 5, 6, 8, 9 };
static const char *const g_rdram_names[REG_COUNT] = {
    "delay", "mode", "ref_interval", "ref_row", "ras_interval", "addr_select", "manuf"
};
static const char *const g_pattern_names[] = {
    "aa55", "address", "inverse_address", "walking_one", "walking_zero", "zero", "one", "prng"
};
static const unsigned g_retention_dwells[] = { 1u, 10u, 60u };

typedef struct {
    uint32_t mode, config, current_load, select, refresh, latency, rerror, werror;
} ri_snapshot_t;

static uint32_t g_ticks[SUITE_CASE_COUNT][SUITE_CASE_REPS];
static uint32_t g_start[SUITE_CASE_COUNT][SUITE_CASE_REPS];
static uint32_t g_end[SUITE_CASE_COUNT][SUITE_CASE_REPS];
static uint32_t g_digest[SUITE_CASE_COUNT][SUITE_CASE_REPS];
static uint8_t g_status[SUITE_CASE_COUNT][SUITE_CASE_REPS];
static uint32_t g_stage[SUITE_CASE_COUNT][SUITE_CASE_REPS][4];
static uint32_t g_stage_crc[SUITE_CASE_COUNT][SUITE_CASE_REPS];
static uint32_t g_regs_boot[DOMAIN_COUNT][REG_COUNT];
static uint32_t g_regs_end[DOMAIN_COUNT][REG_COUNT];
static uint32_t g_domain_ids[DOMAIN_COUNT];
static uint32_t g_crc_table[256];
static uint32_t g_output_crc;
static volatile uint32_t g_sink;
static uint32_t g_pi_source;
static uint32_t g_pi_asset_base;
static uint32_t g_pi_ref_crc_4k;
static uint32_t g_pi_ref_crc_8k;
static uint32_t g_pi_ref_crc_64k;
static uint32_t g_pi_ref_crc_256k;
static uint32_t g_dom1_boot[4];
static uint32_t g_phase_tuple[SUITE_CASE_COUNT][SUITE_CASE_REPS];
static uint32_t g_restore_tuple[SUITE_CASE_COUNT][SUITE_CASE_REPS];
static ri_snapshot_t g_ri_boot;
static ri_snapshot_t g_ri_end;
static unsigned g_output_cases;
static unsigned g_pattern_rows;
static unsigned g_retention_rows;
static bool g_failed;
static uint8_t g_hot[128] __attribute__((aligned(64)));
static uint32_t g_island_canary[ISLAND_CANARY_WORDS] __attribute__((aligned(64)));

static uint32_t count_read(void)
{
    return C0_COUNT();
}

static uint32_t bswap32(uint32_t value)
{
    return (value >> 24) | ((value >> 8) & 0x0000FF00u) |
           ((value << 8) & 0x00FF0000u) | (value << 24);
}

static uint32_t decode_device_id(uint32_t swapped)
{
    return ((swapped >> 2) & 0x3Fu) | (((swapped >> 15) & 0x1FFu) << 6) |
           (((swapped >> 31) & 1u) << 15);
}

static uint32_t rdram_reg_raw(unsigned chip, unsigned reg)
{
    uintptr_t addr = (uintptr_t)(0xA3F00000u + (chip << 10) + (reg << 2));
    if (reg & 1u)
        MI_MODE_REG = 0x2000u;
    uint32_t value = V32(addr);
    if (reg & 1u)
        MI_MODE_REG = 0x1000u;
    return value;
}

static uint32_t crc_update(uint32_t crc, const uint8_t *data, size_t size)
{
    crc = ~crc;
    for (size_t i = 0; i < size; ++i)
        crc = (crc >> 8) ^ (g_crc_table[(crc ^ data[i]) & 0xFFu]);
    return ~crc;
}

static uint32_t crc_word_be(uint32_t crc, uint32_t value)
{
    const uint8_t bytes[4] = {
        (uint8_t)(value >> 24), (uint8_t)(value >> 16),
        (uint8_t)(value >> 8), (uint8_t)value,
    };
    return crc_update(crc, bytes, sizeof(bytes));
}

static uint32_t crc_region(uintptr_t uncached, uint32_t size)
{
    return crc_update(0, (const uint8_t *)uncached, size);
}

static void crc_init(void)
{
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (unsigned b = 0; b < 8; ++b)
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(c & 1u));
        g_crc_table[i] = c;
    }
}

static void emit(const char *kind, const char *fields, bool checksummed)
{
    char line[1400];
    int n = snprintf(line, sizeof(line), "%s%s%s%s\n", TOKEN, kind,
                     fields && *fields ? "," : "", fields && *fields ? fields : "");
    if (n < 0 || (size_t)n >= sizeof(line)) {
        debugf("%sERROR,record_overflow,kind=%s\n", TOKEN, kind);
        g_failed = true;
        return;
    }
    debugf("%s", line);
    if (checksummed)
        g_output_crc = crc_update(g_output_crc, (const uint8_t *)line, (size_t)n);
}

static bool pi_wait_idle(uint32_t timeout_ticks)
{
    uint32_t start = count_read();
    while (PI_STATUS_REG & PI_BUSY_MASK)
        if ((uint32_t)(count_read() - start) > timeout_ticks)
            return false;
    return true;
}

static bool sp_wait_idle(uint32_t timeout_ticks)
{
    uint32_t start = count_read();
    while (SP_STATUS_REG & SP_BUSY_MASK)
        if ((uint32_t)(count_read() - start) > timeout_ticks)
            return false;
    return true;
}

static ri_snapshot_t ri_snapshot(void)
{
    ri_snapshot_t out = {
        .mode = RI_MODE_REG,
        .config = RI_CONFIG_REG,
        .current_load = RI_CURRENT_LOAD_REG,
        .select = RI_SELECT_REG,
        .refresh = RI_REFRESH_REG,
        .latency = RI_LATENCY_REG,
        .rerror = RI_RERROR_REG,
        .werror = RI_WERROR_REG,
    };
    return out;
}

static void read_rdram_snapshot(uint32_t out[DOMAIN_COUNT][REG_COUNT])
{
    for (unsigned d = 0; d < DOMAIN_COUNT; ++d)
        for (unsigned r = 0; r < REG_COUNT; ++r)
            out[d][r] = rdram_reg_raw(g_domain_chip[d], g_rdram_regs[r]);
}

static bool rdram_static_regs_same(void)
{
    /* MODE bits 6/7/14/15/22/23 are the 6-bit current-control (CC) field.
       SCO-164 saw those bits move with zero stores; they are auto-calibration,
       not configuration. REF_ROW (reg 5) is the moving next-refresh cursor. */
    for (unsigned d = 0; d < DOMAIN_COUNT; ++d) {
        for (unsigned r = 0; r < REG_COUNT; ++r) {
            if (g_rdram_regs[r] == 5u)
                continue;
            if (g_rdram_regs[r] == 3u) {
                if ((g_regs_boot[d][r] & ~0x00C0C0C0u) !=
                    (g_regs_end[d][r] & ~0x00C0C0C0u))
                    return false;
                continue;
            }
            if (g_regs_boot[d][r] != g_regs_end[d][r])
                return false;
        }
    }
    return true;
}

static bool discover_domains(void)
{
    for (unsigned d = 0; d < DOMAIN_COUNT; ++d) {
        unsigned chip = g_domain_chip[d];
        uint32_t type = rdram_reg_raw(chip, 0);
        if ((type & 0xF0FF0000u) != 0xB0190000u)
            return false;
        uint32_t raw_id = rdram_reg_raw(chip, 1);
        g_domain_ids[d] = decode_device_id(bswap32(raw_id));
        if (g_domain_ids[d] != g_expected_ids[d])
            return false;
    }
    return true;
}

static uint32_t word_pattern(unsigned domain, uint32_t word)
{
    return 0x13570000u ^ (domain * 0x01010101u) ^ (word * 0x9E3779B9u);
}

static uint32_t store_pattern(unsigned domain, uint32_t word)
{
    return 0xA5000000u ^ (domain * 0x00010001u) ^ word;
}

static uint32_t sp_dmem_pattern(uint32_t word)
{
    return 0xC64A5000u ^ (word * 0x01010101u);
}

static uint32_t sp_write_region_crc(void)
{
    uint32_t crc = 0;
    uint8_t chunk[SP_XFER_BYTES];
    for (unsigned i = 0; i < SP_XFER_BYTES / 4u; ++i) {
        uint32_t value = sp_dmem_pattern(i % (SP_XFER_BYTES / 4u));
        chunk[i * 4u + 0u] = (uint8_t)(value >> 24);
        chunk[i * 4u + 1u] = (uint8_t)(value >> 16);
        chunk[i * 4u + 2u] = (uint8_t)(value >> 8);
        chunk[i * 4u + 3u] = (uint8_t)value;
    }
    for (unsigned i = 0; i < SP_BYTES / SP_XFER_BYTES; ++i)
        crc = crc_update(crc, chunk, sizeof(chunk));
    return crc;
}

static uint32_t retention_pattern(unsigned domain, uint32_t word)
{
    return 0x5EED0000u ^ (domain * 0x01010101u) ^ (word * 0x85EBCA6Bu);
}

static uint32_t pattern_word(unsigned pattern, uint32_t index)
{
    switch (pattern) {
    case 0: return 0xAAAAAAAAu;          /* aa55: alternating word */
    case 1: return index;                /* address */
    case 2: return ~index;               /* inverse address */
    case 3: return 1u << (index & 31u);  /* walking one */
    case 4: return ~(1u << (index & 31u)); /* walking zero */
    case 5: return 0;                    /* zero */
    case 6: return 0xFFFFFFFFu;          /* one */
    default: {
        uint32_t s = 0x12345678u ^ (index * 2654435761u) ^ (word_pattern(0, index));
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    }
}

static void prep_sp_region(uint32_t base, unsigned domain)
{
    volatile uint32_t *sp = (volatile uint32_t *)KSEG1(base);
    for (uint32_t i = 0; i < SP_BYTES / 4u; ++i)
        sp[i] = word_pattern(domain + 11u, i);
    __asm__ volatile("sync" ::: "memory");
}

static void prep_store_region(uint32_t base, unsigned domain)
{
    volatile uint32_t *store = (volatile uint32_t *)KSEG1(base);
    for (uint32_t i = 0; i < 2048u; ++i)
        store[i] = store_pattern(domain, i);
    __asm__ volatile("sync" ::: "memory");
}

static void prepare_regions(void)
{
    for (unsigned d = 1; d < DOMAIN_COUNT; ++d) {
        uint32_t base = d * DOMAIN_BYTES;
        volatile uint32_t *cpu = (volatile uint32_t *)KSEG1(base + 0x000000u);
        volatile uint32_t *write = (volatile uint32_t *)KSEG1(base + 0x020000u);
        volatile uint32_t *row = (volatile uint32_t *)KSEG1(base + 0x040000u);
        volatile uint32_t *store = (volatile uint32_t *)KSEG1(base + 0x050000u);
        volatile uint32_t *staging = (volatile uint32_t *)KSEG1(base + 0x060000u);
        volatile uint32_t *bank_a = (volatile uint32_t *)KSEG1(base + 0x080000u);
        volatile uint32_t *bank_b = (volatile uint32_t *)KSEG1(base + 0x100000u);
        volatile uint32_t *sel_a = (volatile uint32_t *)KSEG1(base + 0x120000u);
        volatile uint32_t *cache = (volatile uint32_t *)KSEG1(base + 0x140000u);
        volatile uint32_t *unc = (volatile uint32_t *)KSEG1(base + 0x160000u);
        volatile uint32_t *sp = (volatile uint32_t *)KSEG1(base + 0x180000u);
        for (uint32_t i = 0; i < CPU_BYTES / 4u; ++i) {
            cpu[i] = word_pattern(d, i);
            write[i] = word_pattern(d + 5u, i);
        }
        for (uint32_t i = 0; i < CPU_BYTES / 4u; ++i)
            unc[i] = word_pattern(d + 9u, i);
        for (uint32_t i = 0; i < 4096u / 4u; ++i)
            row[i] = word_pattern(d, i);
        for (uint32_t i = 0; i < 8192u / 4u; ++i)
            store[i] = store_pattern(d, i);
        for (uint32_t i = 0; i < STAGING_BYTES / 4u; ++i) {
            staging[i] = word_pattern(d + 3u, i);
            staging[STAGING_BYTES / 4u + i] = word_pattern(d + 11u, i);
        }
        for (uint32_t i = 0; i < 2048u / 4u; ++i) {
            bank_a[i] = word_pattern(d + 7u, i);
            bank_b[i] = word_pattern(d + 8u, i);
            sel_a[i] = word_pattern(d + ((d == 3u) ? 4u : 12u), i);
        }
        for (uint32_t i = 0; i < 128u * 1024u / 4u; ++i)
            cache[i] = word_pattern(d + 21u, i);
        for (uint32_t i = 0; i < SP_BYTES / 4u; ++i)
            sp[i] = word_pattern(d + 11u, i);
    }
    for (uint32_t i = 0; i < sizeof(g_hot) / sizeof(uint32_t); ++i)
        ((uint32_t *)g_hot)[i] = 0x10203040u ^ (i * 0x01010101u);
    __asm__ volatile("sync" ::: "memory");
    data_cache_writeback_invalidate_all();
}

/* ---- timed kernels ---- */
static void k_alt_load(uintptr_t p0, uintptr_t p1, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i)
        (void)V32((i & 1u) ? p1 : p0);
}

static void k_alt_store(uintptr_t p0, uintptr_t p1, uint32_t count, unsigned domain)
{
    for (uint32_t i = 0; i < count; ++i) {
        uintptr_t p = (i & 1u) ? p1 : p0;
        V32(p) = store_pattern(domain, i);
    }
    __asm__ volatile("sync" ::: "memory");
}

static uint32_t crc_alt_load(uintptr_t p0, uintptr_t p1, uint32_t count)
{
    uint32_t crc = 0;
    for (uint32_t i = 0; i < count; ++i)
        crc = crc_word_be(crc, V32((i & 1u) ? p1 : p0));
    return crc;
}

static void k_seq_load(uintptr_t base, uint32_t words)
{
    volatile uint32_t *p = (volatile uint32_t *)base;
    for (uint32_t i = 0; i < words; ++i)
        (void)p[i];
}

static uint32_t crc_seq_load(uintptr_t base, uint32_t words)
{
    return crc_update(0, (const uint8_t *)base, words * 4u);
}

static void k_seq_store(uintptr_t base, unsigned domain, uint32_t words)
{
    volatile uint32_t *p = (volatile uint32_t *)base;
    for (uint32_t i = 0; i < words; ++i)
        p[i] = word_pattern(domain + 5u, i);
    __asm__ volatile("sync" ::: "memory");
}

static void k_stride_read(uintptr_t base, uint32_t count, uint32_t stride)
{
    for (uint32_t i = 0; i < count; ++i)
        (void)V32(base + i * stride);
}

static uint32_t crc_stride_read(uintptr_t base, uint32_t count, uint32_t stride)
{
    uint32_t crc = 0;
    for (uint32_t i = 0; i < count; ++i)
        crc = crc_word_be(crc, V32(base + i * stride));
    return crc;
}

static void k_cache_fill(uintptr_t cached, uint32_t lines, uint32_t stride)
{
    for (uint32_t i = 0; i < lines; ++i)
        (void)V32(cached + i * stride);
}

static void invalidate_lines(uintptr_t cached, uint32_t lines, uint32_t stride)
{
    for (uint32_t i = 0; i < lines; ++i)
        data_cache_hit_invalidate((void *)(cached + i * stride), 16);
}

static bool set_vi_off(void)
{
    if (VI_CONTROL_REG != 0) {
        VI_CONTROL_REG = 0;
        wait_ms(50);
    }
    return VI_CONTROL_REG == 0;
}

static bool run_pi(uint32_t dest, uint32_t bytes, uint32_t *start, uint32_t *end)
{
    uintptr_t cached = KSEG0(dest);
    if (!pi_wait_idle(COUNT_HZ))
        return false;
    data_cache_hit_writeback_invalidate((void *)cached, bytes);
    disable_interrupts();
    *start = count_read();
    PI_STATUS_REG = 2u;
    PI_DRAM_REG = dest;
    PI_CART_REG = g_pi_source & 0x1FFFFFFFu;
    PI_WR_LEN_REG = bytes - 1u;
    bool ok = pi_wait_idle(COUNT_HZ * 8u);
    *end = count_read();
    enable_interrupts();
    data_cache_hit_invalidate((void *)cached, bytes);
    return ok;
}

static bool run_sp_loop(unsigned direction, uint32_t dram, uint32_t bytes, uint32_t xfer,
                        uint32_t *start, uint32_t *end)
{
    disable_interrupts();
    *start = count_read();
    for (uint32_t off = 0; off < bytes; off += xfer) {
        SP_MEM_ADDR_REG = 0;
        SP_DRAM_ADDR_REG = dram + off;
        if (direction == SUITE_SP_RDRAM_TO_DMEM)
            SP_RD_LEN_REG = xfer - 1u;
        else
            SP_WR_LEN_REG = xfer - 1u;
        if (!sp_wait_idle(COUNT_HZ * 2u)) {
            *end = count_read();
            enable_interrupts();
            return false;
        }
    }
    *end = count_read();
    enable_interrupts();
    return true;
}

static bool fill_dmem_for_write(void)
{
    volatile uint32_t *dmem = (volatile uint32_t *)KSEG1(0x04000000u);
    for (uint32_t w = 0; w < SP_XFER_BYTES / 4u; ++w)
        dmem[w] = sp_dmem_pattern(w);
    return true;
}

static uint32_t check_sp_read(uint32_t dram, unsigned domain, uint32_t bytes, bool *ok)
{
    volatile uint32_t *dmem = (volatile uint32_t *)KSEG1(0x04000000u);
    uint32_t crc = 0;
    *ok = true;
    for (uint32_t off = 0; off < bytes; off += SP_XFER_BYTES) {
        SP_MEM_ADDR_REG = 0;
        SP_DRAM_ADDR_REG = dram + off;
        SP_RD_LEN_REG = SP_XFER_BYTES - 1u;
        if (!sp_wait_idle(COUNT_HZ * 2u)) {
            *ok = false;
            return 0;
        }
        for (uint32_t w = 0; w < SP_XFER_BYTES / 4u; ++w) {
            uint32_t expected = word_pattern(domain + 11u, off / 4u + w);
            if (dmem[w] != expected) {
                *ok = false;
                return 0;
            }
        }
        crc = crc_update(crc, (const uint8_t *)dmem, SP_XFER_BYTES);
    }
    return crc;
}

static uint32_t check_sp_write(uint32_t dram, bool *ok)
{
    uint32_t expected = sp_write_region_crc();
    uint32_t actual = crc_region(KSEG1(dram), SP_BYTES);
    *ok = actual == expected;
    return actual;
}

static bool pi_prepare_reference(uint32_t dest, uint32_t bytes, uint32_t *crc_out)
{
    uint32_t start, end;
    if (!run_pi(dest, bytes, &start, &end))
        return false;
    *crc_out = crc_region(KSEG1(dest), bytes);
    return true;
}

static uint32_t pi_tuple_read(uint32_t out[4])
{
    out[0] = PI_LAT_REG & 0xFFu;
    out[1] = PI_PWD_REG & 0xFFu;
    out[2] = PI_PGS_REG & 0xFu;
    out[3] = PI_RLS_REG & 0x3u;
    return out[0] | (out[1] << 8) | (out[2] << 16) | (out[3] << 24);
}

static bool pi_tuple_set(const uint32_t tuple[4], uint32_t *actual)
{
    uint32_t readback[4];
    if (!pi_wait_idle(COUNT_HZ)) return false;
    PI_LAT_REG = tuple[0]; PI_PWD_REG = tuple[1];
    PI_PGS_REG = tuple[2]; PI_RLS_REG = tuple[3];
    __asm__ volatile("sync" ::: "memory");
    *actual = pi_tuple_read(readback);
    return memcmp(tuple, readback, sizeof(readback)) == 0;
}

static void island_canary_init(void)
{
    for (unsigned i = 0; i < ISLAND_CANARY_WORDS; ++i)
        g_island_canary[i] = UINT32_C(0xC64A0000) ^ (i * UINT32_C(0x01010101));
    data_cache_hit_writeback_invalidate(g_island_canary, sizeof(g_island_canary));
}

static bool island_canary_check(void)
{
    data_cache_hit_invalidate(g_island_canary, sizeof(g_island_canary));
    for (unsigned i = 0; i < ISLAND_CANARY_WORDS; ++i)
        if (g_island_canary[i] != (UINT32_C(0xC64A0000) ^ (i * UINT32_C(0x01010101))))
            return false;
    return true;
}

static bool runtime_is_on_island(uintptr_t heap_end, uintptr_t stack)
{
    uintptr_t heap = heap_end & 0x1FFFFFFFu;
    uintptr_t sp = stack & 0x1FFFFFFFu;
    return heap < ISLAND_HEAP_LIMIT && sp >= ISLAND_STACK_FLOOR && sp < ISLAND_STACK_LIMIT;
}

static bool alias_check(void)
{
    bool ok = true;
    uint32_t sig[DOMAIN_COUNT][16];
    for (unsigned d = 1; d < DOMAIN_COUNT; ++d) {
        uint32_t base = d * DOMAIN_BYTES + 0x1F0000u;
        for (unsigned w = 0; w < 16u; ++w) {
            sig[d][w] = 0xA11A5000u ^ (d * 0x01010101u) ^ (w * 0x9E3779B9u);
            V32(KSEG1(base + w * 4u)) = sig[d][w];
            V32(KSEG1(base + 0x800u + w * 4u)) = ~sig[d][w];
        }
    }
    __asm__ volatile("sync" ::: "memory");
    data_cache_writeback_invalidate_all();
    for (unsigned d = 1; d < DOMAIN_COUNT; ++d) {
        uint32_t base = d * DOMAIN_BYTES + 0x1F0000u;
        bool own = true;
        for (unsigned w = 0; w < 16u; ++w)
            if (V32(KSEG1(base + w * 4u)) != sig[d][w])
                own = false;
        uint32_t mirror = crc_region(KSEG1(base + 0x800u), 64u);
        bool mirror_ok = true;
        for (unsigned w = 0; w < 16u; ++w)
            if (V32(KSEG1(base + 0x800u + w * 4u)) != ~sig[d][w])
                mirror_ok = false;
        for (unsigned e = 1; e < DOMAIN_COUNT; ++e) {
            if (e == d)
                continue;
            bool distinct = true;
            uint32_t other = e * DOMAIN_BYTES + 0x1F0000u;
            for (unsigned w = 0; w < 16u; ++w) {
                if (V32(KSEG1(other + w * 4u)) == sig[d][w])
                    distinct = false;
            }
            char fields[220];
            snprintf(fields, sizeof(fields),
                     "pair=%u-%u,addr_a=%08" PRIx32 ",addr_b=%08" PRIx32 ",own_ok=%u,distinct=%u",
                     d, e, base, other, own ? 1u : 0u, distinct ? 1u : 0u);
            emit("ALIAS", fields, true);
            if (!own || !distinct)
                ok = false;
        }
        char fields[220];
        snprintf(fields, sizeof(fields),
                 "pair=%u-mirror800,addr_a=%08" PRIx32 ",addr_b=%08" PRIx32
                 ",own_ok=1,mirror_ok=%u,mirror_crc=%08" PRIx32,
                 d, base, base + 0x800u, mirror_ok ? 1u : 0u, mirror);
        emit("ALIAS", fields, true);
        if (!mirror_ok)
            ok = false;
    }
    return ok;
}

static void run_patterns(void)
{
    for (unsigned d = 1; d < DOMAIN_COUNT; ++d) {
        uint32_t base = d * DOMAIN_BYTES + 0x1E8000u;
        for (unsigned p = 0; p < sizeof(g_pattern_names) / sizeof(g_pattern_names[0]); ++p) {
            for (uint32_t i = 0; i < PATTERN_BYTES / 4u; ++i)
                V32(KSEG1(base + i * 4u)) = pattern_word(p, i + (p == 7u ? d * 4096u : 0u));
            __asm__ volatile("sync" ::: "memory");
            data_cache_writeback_invalidate_all();
            uint32_t mismatches = 0;
            uint32_t crc = 0;
            for (uint32_t i = 0; i < PATTERN_BYTES / 4u; ++i) {
                uint32_t expected = pattern_word(p, i + (p == 7u ? d * 4096u : 0u));
                uint32_t got = V32(KSEG1(base + i * 4u));
                if (got != expected)
                    ++mismatches;
                crc = crc_word_be(crc, got);
            }
            char fields[240];
            snprintf(fields, sizeof(fields),
                     "domain=%u,selector=%u,pattern=%s,address=%08" PRIx32
                     ",words=%u,mismatches=%" PRIu32 ",data_crc32=%08" PRIx32,
                     d, 2u * d, g_pattern_names[p], base, PATTERN_BYTES / 4u, mismatches, crc);
            emit("PATTERN", fields, true);
            ++g_pattern_rows;
            if (mismatches)
                g_failed = true;
        }
    }
}

static void run_retention(void)
{
    for (unsigned dwell_i = 0; dwell_i < sizeof(g_retention_dwells) / sizeof(g_retention_dwells[0]);
         ++dwell_i) {
        unsigned dwell_s = g_retention_dwells[dwell_i];
        uint32_t crc_before[DOMAIN_COUNT] = { 0 };
        for (unsigned d = 1; d < DOMAIN_COUNT; ++d) {
            uint32_t base = d * DOMAIN_BYTES + 0x1E0000u;
            for (uint32_t i = 0; i < RETENTION_BYTES / 4u; ++i)
                V32(KSEG1(base + i * 4u)) = retention_pattern(d, i + dwell_i * 4096u);
            __asm__ volatile("sync" ::: "memory");
            data_cache_writeback_invalidate_all();
            crc_before[d] = crc_region(KSEG1(base), RETENTION_BYTES);
        }
        uint32_t start = count_read();
        wait_ms(dwell_s * 1000u);
        uint32_t ticks = count_read() - start;
        for (unsigned d = 1; d < DOMAIN_COUNT; ++d) {
            uint32_t base = d * DOMAIN_BYTES + 0x1E0000u;
            data_cache_writeback_invalidate_all();
            uint32_t crc_after = crc_region(KSEG1(base), RETENTION_BYTES);
            uint32_t mismatches = 0;
            for (uint32_t i = 0; i < RETENTION_BYTES / 4u; ++i)
                if (V32(KSEG1(base + i * 4u)) != retention_pattern(d, i + dwell_i * 4096u))
                    ++mismatches;
            char fields[260];
            snprintf(fields, sizeof(fields),
                     "dwell_s=%u,domain=%u,selector=%u,address=%08" PRIx32 ",bytes=%u"
                     ",dwell_ticks=%" PRIu32 ",crc_before=%08" PRIx32 ",crc_after=%08" PRIx32
                     ",mismatches=%" PRIu32,
                     dwell_s, d, 2u * d, base, RETENTION_BYTES, ticks,
                     crc_before[d], crc_after, mismatches);
            emit("RETENTION", fields, true);
            ++g_retention_rows;
            if (mismatches)
                g_failed = true;
        }
    }
}

static void stage_reset(unsigned index, unsigned rep)
{
    for (unsigned s = 0; s < 4u; ++s)
        g_stage[index][rep][s] = 0;
    g_stage_crc[index][rep] = 0;
}

static void emit_stages(unsigned index)
{
    const suite_case_t *c = &g_cases[index];
    for (unsigned rep = 0; rep < SUITE_CASE_REPS && rep < 2u; ++rep) {
        char fields[260];
        snprintf(fields, sizeof(fields),
                 "case=%s,family=%u,domain=%u,rep=%u,pi_ticks=%" PRIu32 ",sp_ticks=%" PRIu32
                 ",gather_ticks=%" PRIu32 ",total_ticks=%" PRIu32 ",sp_crc32=%08" PRIx32,
                 c->name, c->family, c->domain, rep, g_stage[index][rep][0], g_stage[index][rep][1],
                 g_stage[index][rep][2], g_stage[index][rep][3], g_stage_crc[index][rep]);
        emit("STAGE", fields, true);
    }
}

static bool run_one_case(unsigned index)
{
    const suite_case_t *c = &g_cases[index];
    if (!set_vi_off())
        return false;
    char fields[260];
    snprintf(fields, sizeof(fields), "case=%s,control=%08" PRIx32, c->name, (uint32_t)VI_CONTROL_REG);
    emit("VICHECK", fields, true);

    unsigned domain = c->domain;
    uint32_t phys = c->address;
    for (unsigned rep = 0; rep < SUITE_CASE_REPS; ++rep) {
        uint32_t start = 0, end = 0, digest = 0;
        bool ok = true;
        stage_reset(index, rep);
        const uint32_t fast[4] = { T64_SUITE_PWD == 0 ? 40u : 5u, (uint32_t)T64_SUITE_PWD, 15, 0 };
        if (T64_SUITE_PWD == 0 && !t64_pwd0_enable_or_boot()) { debugf("T64PI,pwd0_arm_failed,boot_timing\n"); pi_tuple_set(g_dom1_boot, &g_restore_tuple[index][rep]); return false; }
        if (!pi_tuple_set(fast, &g_phase_tuple[index][rep])) {
            pi_tuple_set(g_dom1_boot, &g_restore_tuple[index][rep]);
            return false;
        }
        if (c->family == SUITE_LOOP_CONTROL) {
            uintptr_t p0 = KSEG0((uintptr_t)g_hot);
            uintptr_t p1 = p0 + 64u;
            g_sink ^= V32(p0) + V32(p1);
            disable_interrupts();
            start = count_read();
            k_alt_load(p0, p1, c->operations);
            end = count_read();
            enable_interrupts();
            digest = crc_alt_load(p0, p1, c->operations);
        } else if (c->family == SUITE_ROW_HIT || c->family == SUITE_ROW_CONFLICT ||
                   c->family == SUITE_BANK_CROSS || c->family == SUITE_SELECTOR_CROSS) {
            uintptr_t p0 = KSEG1(phys);
            uintptr_t p1 = KSEG1(c->aux);
            disable_interrupts();
            start = count_read();
            k_alt_load(p0, p1, c->operations);
            end = count_read();
            enable_interrupts();
            digest = crc_alt_load(p0, p1, c->operations);
        } else if (c->family == SUITE_ROW_HIT_STORE || c->family == SUITE_ROW_CONFLICT_STORE) {
            uintptr_t p0 = KSEG1(phys);
            uintptr_t p1 = KSEG1(c->aux);
            prep_store_region(phys, domain);
            data_cache_writeback_invalidate_all();
            disable_interrupts();
            start = count_read();
            k_alt_store(p0, p1, c->operations, domain);
            end = count_read();
            enable_interrupts();
            digest = crc_region(KSEG1(phys), 8192u);
        } else if (c->family == SUITE_CACHED_FILL_SEQ || c->family == SUITE_CACHED_STRIDE256 ||
                   c->family == SUITE_CACHED_STRIDE2048) {
            uintptr_t cached = KSEG0(phys);
            uint32_t stride = c->aux;
            data_cache_writeback_invalidate_all();
            invalidate_lines(cached, c->operations, stride);
            disable_interrupts();
            start = count_read();
            k_cache_fill(cached, c->operations, stride);
            end = count_read();
            enable_interrupts();
            digest = crc_stride_read(cached, c->operations, stride);
        } else if (c->family == SUITE_UNCACHED_SEQ_READ) {
            disable_interrupts();
            start = count_read();
            k_seq_load(KSEG1(phys), c->operations);
            end = count_read();
            enable_interrupts();
            digest = crc_seq_load(KSEG1(phys), c->operations);
        } else if (c->family == SUITE_UNCACHED_SEQ_WRITE) {
            data_cache_writeback_invalidate_all();
            disable_interrupts();
            start = count_read();
            k_seq_store(KSEG1(phys), domain, c->operations);
            end = count_read();
            enable_interrupts();
            digest = crc_region(KSEG1(phys), c->operations * 4u);
        } else if (c->family == SUITE_UNCACHED_STRIDE256) {
            disable_interrupts();
            start = count_read();
            k_stride_read(KSEG1(phys), c->operations, c->aux);
            end = count_read();
            enable_interrupts();
            digest = crc_stride_read(KSEG1(phys), c->operations, c->aux);
        } else if (c->family == SUITE_PI_4K || c->family == SUITE_PI_64K || c->family == SUITE_PI_256K) {
            uint32_t bytes = c->family == SUITE_PI_4K ? PI_4K_BYTES :
                             c->family == SUITE_PI_64K ? PI_64K_BYTES : PI_256K_BYTES;
            uint32_t expected = c->family == SUITE_PI_4K ? g_pi_ref_crc_4k :
                                c->family == SUITE_PI_64K ? g_pi_ref_crc_64k : g_pi_ref_crc_256k;
            ok = run_pi(phys, bytes, &start, &end);
            digest = ok ? crc_region(KSEG1(phys), bytes) : 0;
            ok = ok && digest == expected;
        } else if (c->family == SUITE_SP_RDRAM_TO_DMEM) {
            prep_sp_region(phys, domain);
            ok = run_sp_loop(SUITE_SP_RDRAM_TO_DMEM, phys, SP_BYTES, SP_XFER_BYTES, &start, &end);
            if (ok)
                digest = check_sp_read(phys, domain, SP_BYTES, &ok);
        } else if (c->family == SUITE_SP_DMEM_TO_RDRAM) {
            fill_dmem_for_write();
            data_cache_writeback_invalidate_all();
            ok = run_sp_loop(SUITE_SP_DMEM_TO_RDRAM, phys, SP_BYTES, SP_XFER_BYTES, &start, &end);
            if (ok)
                digest = check_sp_write(phys, &ok);
        } else if (c->family == SUITE_SP_SINGLE_1K) {
            prep_sp_region(phys, domain);
            ok = run_sp_loop(SUITE_SP_RDRAM_TO_DMEM, phys, SP_XFER_BYTES, SP_XFER_BYTES, &start, &end);
            if (ok) {
                volatile uint32_t *dmem = (volatile uint32_t *)KSEG1(0x04000000u);
                digest = crc_update(0, (const uint8_t *)dmem, SP_XFER_BYTES);
                for (uint32_t w = 0; w < SP_XFER_BYTES / 4u; ++w)
                    if (dmem[w] != word_pattern(domain + 11u, w))
                        ok = false;
            }
        } else if (c->family == SUITE_PI_SP_CONCURRENT) {
            fill_dmem_for_write();
            data_cache_writeback_invalidate_all();
            disable_interrupts();
            start = count_read();
            PI_STATUS_REG = 2u;
            PI_DRAM_REG = phys;
            PI_CART_REG = g_pi_source & 0x1FFFFFFFu;
            PI_WR_LEN_REG = PI_64K_BYTES - 1u;
            for (uint32_t off = 0; off < SP_BYTES; off += SP_XFER_BYTES) {
                SP_MEM_ADDR_REG = 0;
                SP_DRAM_ADDR_REG = c->aux + off;
                SP_WR_LEN_REG = SP_XFER_BYTES - 1u;
                if (!sp_wait_idle(COUNT_HZ * 2u)) {
                    ok = false;
                    break;
                }
            }
            uint32_t sp_end = count_read();
            bool pi_ok = pi_wait_idle(COUNT_HZ * 8u);
            end = count_read();
            enable_interrupts();
            uint32_t pi_crc = crc_region(KSEG1(phys), PI_64K_BYTES);
            bool sp_ok = true;
            uint32_t sp_crc = check_sp_write(c->aux, &sp_ok);
            ok = ok && pi_ok && sp_ok && pi_crc == g_pi_ref_crc_64k;
            digest = pi_crc ^ sp_crc;
            g_stage[index][rep][0] = pi_ok ? end - start : 0;
            g_stage[index][rep][1] = sp_end - start;
            g_stage[index][rep][3] = end - start;
            g_stage_crc[index][rep] = sp_crc;
        } else if (c->family == SUITE_STAGING_TRACE) {
            uint32_t pi_start = 0, pi_end = 0, sp_start = 0, sp_end = 0;
            ok = run_pi(phys, STAGING_BYTES, &pi_start, &pi_end);
            uint32_t pi_crc = ok ? crc_region(KSEG1(phys), STAGING_BYTES) : 0;
            ok = ok && pi_crc == g_pi_ref_crc_8k;
            fill_dmem_for_write();
            if (ok)
                ok = run_sp_loop(SUITE_SP_RDRAM_TO_DMEM, c->aux, STAGING_BYTES, SP_XFER_BYTES,
                                 &sp_start, &sp_end);
            if (ok) {
                bool sp_ok = true;
                uint32_t sp_crc = check_sp_read(c->aux, domain, STAGING_BYTES, &sp_ok);
                uint32_t gather = 0;
                uint32_t g_start = count_read();
                for (uint32_t i = 0; i < GATHER_WORDS; ++i)
                    gather ^= V32(KSEG1(phys + i * 16u));
                uint32_t g_end = count_read();
                ok = sp_ok;
                digest = pi_crc ^ sp_crc ^ gather;
                g_stage[index][rep][0] = pi_end - pi_start;
                g_stage[index][rep][1] = sp_end - sp_start;
                g_stage[index][rep][2] = g_end - g_start;
                g_stage[index][rep][3] = (pi_end - pi_start) + (sp_end - sp_start) + (g_end - g_start);
                g_stage_crc[index][rep] = sp_crc;
            }
            start = pi_start;
            end = sp_end;
        } else if (c->family == SUITE_STAGING_OVERLAP) {
            uint32_t pi_start = 0, pi_end = 0, sp_start = 0, sp_end = 0;
            fill_dmem_for_write();
            data_cache_writeback_invalidate_all();
            disable_interrupts();
            start = count_read();
            PI_STATUS_REG = 2u;
            PI_DRAM_REG = phys;
            PI_CART_REG = g_pi_source & 0x1FFFFFFFu;
            PI_WR_LEN_REG = STAGING_BYTES - 1u;
            sp_start = count_read();
            for (uint32_t off = 0; off < STAGING_BYTES; off += SP_XFER_BYTES) {
                SP_MEM_ADDR_REG = 0;
                SP_DRAM_ADDR_REG = c->aux + off;
                SP_RD_LEN_REG = SP_XFER_BYTES - 1u;
                if (!sp_wait_idle(COUNT_HZ * 2u)) {
                    ok = false;
                    break;
                }
            }
            sp_end = count_read();
            bool pi_ok = pi_wait_idle(COUNT_HZ * 8u);
            end = count_read();
            enable_interrupts();
            bool sp_ok = true;
            uint32_t sp_crc = check_sp_read(c->aux, domain, STAGING_BYTES, &sp_ok);
            uint32_t pi_crc = crc_region(KSEG1(phys), STAGING_BYTES);
            ok = ok && pi_ok && sp_ok && pi_crc == g_pi_ref_crc_8k;
            digest = pi_crc ^ sp_crc;
            pi_start = start;
            pi_end = end;
            g_stage[index][rep][0] = pi_end - pi_start;
            g_stage[index][rep][1] = sp_end - sp_start;
            g_stage[index][rep][3] = end - start;
            g_stage_crc[index][rep] = sp_crc;
        } else {
            ok = false;
        }
        if (!pi_tuple_set(g_dom1_boot, &g_restore_tuple[index][rep])) return false;
        g_start[index][rep] = start;
        g_end[index][rep] = end;
        g_ticks[index][rep] = end - start;
        g_digest[index][rep] = digest;
        g_status[index][rep] = ok ? 1u : 0u;
        g_sink ^= digest;
        if (!ok)
            return false;
    }
    if (c->family == SUITE_STAGING_TRACE || c->family == SUITE_STAGING_OVERLAP)
        emit_stages(index);
    ++g_output_cases;
    return true;
}

static void emit_reg_snapshot(const char *which, const uint32_t regs[DOMAIN_COUNT][REG_COUNT])
{
    char fields[360];
    for (unsigned d = 0; d < DOMAIN_COUNT; ++d) {
        int n = snprintf(fields, sizeof(fields), "snapshot=%s,domain=%u,selector=%u,chip=%u,id=%" PRIu32,
                         which, d, 2u * d, g_domain_chip[d], g_domain_ids[d]);
        for (unsigned r = 0; r < REG_COUNT; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, ",r%u_%s=%08" PRIx32,
                          g_rdram_regs[r], g_rdram_names[r], regs[d][r]);
        emit("REG", fields, true);
    }
}

static void emit_ri(const char *which, const ri_snapshot_t *s)
{
    char fields[260];
    snprintf(fields, sizeof(fields),
             "snapshot=%s,mode=%08" PRIx32 ",config=%08" PRIx32 ",current_load=%08" PRIx32
             ",select=%08" PRIx32 ",refresh=%08" PRIx32 ",latency=%08" PRIx32
             ",rerror=%08" PRIx32 ",werror=%08" PRIx32,
             which, s->mode, s->config, s->current_load, s->select, s->refresh, s->latency,
             s->rerror, s->werror);
    emit("RI", fields, true);
}

static void emit_pi_tuple(const char *which, const uint32_t tuple[4])
{
    char fields[160];
    snprintf(fields, sizeof(fields), "snapshot=%s,lat=%" PRIu32 ",pwd=%" PRIu32 ",pgs=%" PRIu32 ",rls=%" PRIu32,
             which, tuple[0], tuple[1], tuple[2], tuple[3]);
    emit("DOM1", fields, true);
}

static void emit_order(void)
{
    for (unsigned i = 0; i < SUITE_CASE_COUNT; i += 4) {
        char fields[640];
        int n = snprintf(fields, sizeof(fields), "start=%u,names=", i);
        for (unsigned j = i; j < SUITE_CASE_COUNT && j < i + 4; ++j)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%s", j == i ? "" : ":",
                          g_cases[j].name);
        emit("ORDER", fields, true);
    }
}

static void emit_cases(void)
{
    for (unsigned i = 0; i < SUITE_CASE_COUNT; ++i) {
        const suite_case_t *c = &g_cases[i];
        char fields[1400];
        for (unsigned r = 0; r < SUITE_CASE_REPS; ++r) {
            snprintf(fields, sizeof(fields), "case=%s,rep=%u,phase=%08" PRIx32 ",restore=%08" PRIx32,
                     c->name, r, g_phase_tuple[i][r], g_restore_tuple[i][r]);
            emit("PIWINDOW", fields, true);
        }
        int n = snprintf(fields, sizeof(fields),
                         "name=%s,family=%u,domain=%u,selector=%u,address=%08" PRIx32
                         ",aux=%08" PRIx32 ",operations=%" PRIu32 ",bytes=%" PRIu32
                         ",transfer_bytes=%" PRIu32 ",start=",
                         c->name, c->family, c->domain, c->selector, c->address, c->aux,
                         c->operations, c->bytes, c->transfer_bytes);
        for (unsigned r = 0; r < SUITE_CASE_REPS; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%" PRIu32, r ? ":" : "",
                          g_start[i][r]);
        n += snprintf(fields + n, sizeof(fields) - (size_t)n, ",end=");
        for (unsigned r = 0; r < SUITE_CASE_REPS; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%" PRIu32, r ? ":" : "",
                          g_end[i][r]);
        n += snprintf(fields + n, sizeof(fields) - (size_t)n, ",ticks=");
        for (unsigned r = 0; r < SUITE_CASE_REPS; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%" PRIu32, r ? ":" : "",
                          g_ticks[i][r]);
        n += snprintf(fields + n, sizeof(fields) - (size_t)n, ",data_crc32=");
        for (unsigned r = 0; r < SUITE_CASE_REPS; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%08" PRIx32, r ? ":" : "",
                          g_digest[i][r]);
        n += snprintf(fields + n, sizeof(fields) - (size_t)n, ",status=");
        for (unsigned r = 0; r < SUITE_CASE_REPS; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%u", r ? ":" : "",
                          g_status[i][r]);
        if (n < 0 || (size_t)n >= sizeof(fields)) {
            g_failed = true;
            return;
        }
        emit("CASE", fields, true);
    }
}

int main(void);

static void emit_addresses(uintptr_t heap_end, uintptr_t stack)
{
    char fields[260];
    snprintf(fields, sizeof(fields), "name=heap_end,phys=%08" PRIx32 ",bytes=0,note=runtime_boundary",
             (uint32_t)(heap_end & 0x1FFFFFFFu));
    emit("ADDR", fields, true);
    snprintf(fields, sizeof(fields), "name=main,phys=%08" PRIx32 ",bytes=1,note=live_code",
             (uint32_t)((uintptr_t)&main & 0x1FFFFFFFu));
    emit("ADDR", fields, true);
    snprintf(fields, sizeof(fields), "name=canary,phys=%08" PRIx32 ",bytes=%u,note=live_buffer",
             (uint32_t)((uintptr_t)g_island_canary & 0x1FFFFFFFu), (unsigned)sizeof(g_island_canary));
    emit("ADDR", fields, true);
    snprintf(fields, sizeof(fields), "name=stack,phys=%08" PRIx32 ",bytes=0,note=runtime_boundary",
             (uint32_t)(stack & 0x1FFFFFFFu));
    emit("ADDR", fields, true);
    for (unsigned d = 0; d < DOMAIN_COUNT; ++d) {
        uint32_t base = d * DOMAIN_BYTES;
        snprintf(fields, sizeof(fields), "name=domain%u,phys=%08" PRIx32 ",bytes=%u,role=%s",
                 d, base, DOMAIN_BYTES, d == 0 ? "island" : "test");
        emit("ADDR", fields, true);
    }
    snprintf(fields, sizeof(fields), "name=pi_source,phys=%08" PRIx32 ",bytes=%u,asset_base=%08" PRIx32,
             g_pi_source & 0x1FFFFFFFu, PI_256K_BYTES, g_pi_asset_base & 0x1FFFFFFFu);
    emit("ADDR", fields, true);
}

static void print_orderly_failure(const char *reason)
{
    char fields[200];
    snprintf(fields, sizeof(fields), "reason=%s", reason);
    emit("ERROR", fields, true);
    snprintf(fields, sizeof(fields), "status=failed,cases=%u,crc32=%08" PRIx32, g_output_cases, g_output_crc);
    emit("DONE", fields, false);
    for (;;) {
        uint32_t msg = sc64aux_poll();
        if (msg == T64_AUX_REBOOT_ALT || msg == SC64_AUX_REBOOT) {
            wait_ms(200);
            sc64aux_reboot();
        }
        wait_ms(5);
    }
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("rdram_console_suite", T64_BUILD_SHA);
    bool usb = debug_init_usblog();
    sc64aux_init(NULL);
    wait_ms(3000);
    crc_init();

    uint32_t memory = (uint32_t)get_memory_size();
    bool expanded = is_memory_expanded();
    uint32_t vi_before = VI_CONTROL_REG;
    if (!set_vi_off())
        print_orderly_failure("vi_disable_failed");
    uint32_t sp_boot = SP_STATUS_REG;
    if (!(sp_boot & 1u))
        SP_STATUS_REG = 2u;
    if (!sp_wait_idle(COUNT_HZ))
        print_orderly_failure("sp_not_idle_at_start");
    if (!pi_wait_idle(COUNT_HZ))
        print_orderly_failure("pi_not_idle_at_start");

    uint32_t mi_version = MI_VERSION_REG;
    uint32_t dom1_boot[4];
    pi_tuple_read(g_dom1_boot);
    g_ri_boot = ri_snapshot();
    if (memory != 8u * MIB || !expanded)
        print_orderly_failure("expansion_pak_required");
    if ((mi_version & 0xFFu) == 1u)
        print_orderly_failure("mi_version_1_unsupported");
    if (!discover_domains())
        print_orderly_failure("domain_map_unexpected");

    uintptr_t heap_end = (uintptr_t)sbrk(0);
    uintptr_t stack = 0;
    __asm__ volatile("move %0, $sp" : "=r"(stack));
    if (!runtime_is_on_island(heap_end, stack))
        print_orderly_failure("runtime_not_on_island");
    __heap_top = (char *)KSEG0(ISLAND_HEAP_LIMIT);
    if (((uintptr_t)__heap_top & 0x1FFFFFFFu) != ISLAND_HEAP_LIMIT)
        print_orderly_failure("heap_cap_failed");
    island_canary_init();

    char fields[520];
    emit("START", "rom=" ROM_ID, false);
    snprintf(fields, sizeof(fields),
             "schema=t64_rdram_console_suite_v1,build_id=%s,seed=0x%08x,count_hz=%u"
             ",memory_size=%" PRIu32 ",expanded=%u,reps=%u,cases=%u,patterns=%u,retention=%u"
             ",usb_log=%u,vi_before=%08" PRIx32 ",mi_version=%08" PRIx32,
             T64_RDSUITE_BUILD_ID, SUITE_CASE_SEED, COUNT_HZ, memory, expanded ? 1u : 0u,
             SUITE_CASE_REPS, SUITE_CASE_COUNT, SUITE_PATTERN_COUNT, SUITE_RETENTION_COUNT,
             usb ? 1u : 0u, vi_before, mi_version);
    emit("META", fields, false);
    if (!usb)
        print_orderly_failure("usb_log_init_failed");

    for (unsigned d = 0; d < DOMAIN_COUNT; ++d) {
        snprintf(fields, sizeof(fields),
                 "domain=%u,base=%08" PRIx32 ",bytes=%u,selector=%u,chip=%u,id=%" PRIu32,
                 d, (uint32_t)(d * DOMAIN_BYTES), DOMAIN_BYTES, 2u * d, g_domain_chip[d],
                 g_domain_ids[d]);
        emit("MAP", fields, true);
    }
    read_rdram_snapshot(g_regs_boot);
    emit_reg_snapshot("boot", g_regs_boot);
    emit_ri("boot", &g_ri_boot);
    emit_pi_tuple("boot", g_dom1_boot);
    snprintf(fields, sizeof(fields), "snapshot=boot,control=%08" PRIx32, (uint32_t)VI_CONTROL_REG);
    emit("VI", fields, true);
    if (VI_CONTROL_REG != 0)
        print_orderly_failure("vi_readback_not_zero");

    if (dfs_init(DFS_DEFAULT_LOCATION) != DFS_ESUCCESS)
        print_orderly_failure("dfs_init_failed");
    int asset = dfs_open(PI_ASSET);
    if (asset < 0)
        print_orderly_failure("pi_asset_missing");
    heap_end = (uintptr_t)sbrk(0);
    if ((heap_end & 0x1FFFFFFFu) >= ISLAND_HEAP_LIMIT)
        print_orderly_failure("dfs_heap_overlapped_probe_regions");
    g_pi_asset_base = dfs_rom_addr(PI_ASSET);
    uint32_t asset_size = (uint32_t)dfs_size((uint32_t)asset);
    if (!g_pi_asset_base || asset_size != PI_ASSET_BYTES)
        print_orderly_failure("pi_asset_size_or_address_invalid");
    uint32_t asset_phys = g_pi_asset_base & 0x1FFFFFFFu;
    uint32_t source_offset = (0x10000u - (asset_phys & 0xFFFFu)) & 0xFFFFu;
    if (source_offset + PI_256K_BYTES > asset_size)
        print_orderly_failure("pi_asset_alignment_window_invalid");
    g_pi_source = g_pi_asset_base + source_offset;
    if (!pi_prepare_reference(0x00100000u, PI_256K_BYTES, &g_pi_ref_crc_256k) ||
        !pi_prepare_reference(0x00140000u, PI_64K_BYTES, &g_pi_ref_crc_64k) ||
        !pi_prepare_reference(0x00150000u, STAGING_BYTES, &g_pi_ref_crc_8k) ||
        !pi_prepare_reference(0x00152000u, PI_4K_BYTES, &g_pi_ref_crc_4k))
        print_orderly_failure("pi_reference_dma_failed");
    heap_end = (uintptr_t)sbrk(0);
    emit_addresses(heap_end, stack);
    snprintf(fields, sizeof(fields),
             "bytes=%u,transfer_bytes=%u,asset_size=%" PRIu32 ",source_phys=%08" PRIx32
             ",asset_phys=%08" PRIx32 ",offset=%" PRIu32 ",ref_crc32=%08" PRIx32,
             PI_256K_BYTES, PI_256K_BYTES, asset_size, g_pi_source & 0x1FFFFFFFu, asset_phys,
             source_offset, g_pi_ref_crc_256k);
    emit("PI_ASSET", fields, true);

    prepare_regions();
    snprintf(fields, sizeof(fields), "phase=regions,ok=%u", island_canary_check() ? 1u : 0u);
    emit("ISLAND", fields, true);
    if (!alias_check())
        print_orderly_failure("alias_mismatch");
    emit_order();
    for (unsigned i = 0; i < SUITE_CASE_COUNT; ++i)
        if (!run_one_case(i))
            print_orderly_failure("case_timeout_or_checksum_failed");

    run_patterns();
    snprintf(fields, sizeof(fields), "phase=patterns,ok=%u", island_canary_check() ? 1u : 0u);
    emit("ISLAND", fields, true);
    run_retention();
    snprintf(fields, sizeof(fields), "phase=retention,ok=%u", island_canary_check() ? 1u : 0u);
    emit("ISLAND", fields, true);

    read_rdram_snapshot(g_regs_end);
    emit_reg_snapshot("end", g_regs_end);
    g_ri_end = ri_snapshot();
    emit_ri("end", &g_ri_end);
    pi_tuple_read(dom1_boot);
    emit_pi_tuple("end", dom1_boot);
    snprintf(fields, sizeof(fields), "snapshot=end,control=%08" PRIx32, (uint32_t)VI_CONTROL_REG);
    emit("VI", fields, true);
    emit_cases();

    bool regs_same = rdram_static_regs_same();
    /* RI refresh upper bits are the moving next-refresh row cursor; the low
       16 bits (0x3634 here) are the clean/dirty interval configuration. */
    bool ri_same = g_ri_boot.mode == g_ri_end.mode && g_ri_boot.config == g_ri_end.config &&
                   g_ri_boot.select == g_ri_end.select &&
                   (g_ri_boot.refresh & 0xFFFFu) == (g_ri_end.refresh & 0xFFFFu) &&
                   g_ri_boot.latency == g_ri_end.latency;
    bool ri_errors_same = g_ri_boot.rerror == g_ri_end.rerror;
    bool dom1_same = memcmp(g_dom1_boot, dom1_boot, sizeof(g_dom1_boot)) == 0;
    bool all_cases = g_output_cases == SUITE_CASE_COUNT;
    bool patterns_ok = g_pattern_rows == SUITE_PATTERN_COUNT;
    bool retention_ok = g_retention_rows == SUITE_RETENTION_COUNT;
    bool vi_off = VI_CONTROL_REG == 0;
    bool island_ok = island_canary_check();
    bool passed = regs_same && ri_same && ri_errors_same && dom1_same && all_cases &&
                  patterns_ok && retention_ok && vi_off && island_ok && !g_failed;
    snprintf(fields, sizeof(fields),
             "status=%s,cases=%u,crc32=%08" PRIx32 ",rdram_regs_same=%u,ri_timing_same=%u"
             ",ri_errors_same=%u,dom1_same=%u,vi_off=%u,island_ok=%u,pattern_sink=%08" PRIx32,
             passed ? "passed" : "failed", SUITE_CASE_COUNT, g_output_crc, regs_same ? 1u : 0u,
             ri_same ? 1u : 0u, ri_errors_same ? 1u : 0u, dom1_same ? 1u : 0u, vi_off ? 1u : 0u,
             island_ok ? 1u : 0u, g_sink);
    emit("DONE", fields, false);
    for (;;) {
        uint32_t msg = sc64aux_poll();
        if (msg == T64_AUX_REBOOT_ALT || msg == SC64_AUX_REBOOT) {
            wait_ms(200);
            sc64aux_reboot();
        }
        wait_ms(5);
    }
}
