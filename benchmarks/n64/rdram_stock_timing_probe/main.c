/* Read-only stock-timing probe for the four 2 MiB RDRAM slices. */
#include <libdragon.h>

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

#ifndef T64_RDSTOCK_BUILD_ID
#define T64_RDSTOCK_BUILD_ID "unbuilt"
#endif

#define ROM_ID "t64_rdram_stock_probe_v2"
#define COUNT_HZ 46875000u
#define MIB (1024u * 1024u)
#define SLICE_BYTES (2u * MIB)
#define CPU_BYTES (64u * 1024u)
#define SP_BYTES (256u * 1024u)
#define PI_BYTES (256u * 1024u)
#define SP_XFER_BYTES 1024u
#define PI_ASSET "stock_pi.bin"
#define PI_ASSET_BYTES 327680u
#define PI_BUSY_MASK 3u
#define SP_BUSY_MASK 0xCu
#define HEAP_LIMIT 0x00080000u
#define STACK_FLOOR 0x007E0000u
#define STACK_CEILING 0x00800000u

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

extern char *__heap_top;

enum { REG_COUNT = 7, SLICE_COUNT = 4 };
static const unsigned g_slice_chip[SLICE_COUNT] = { 0, 2, 4, 6 };
static const unsigned g_expected_ids[SLICE_COUNT] = { 0, 2, 4, 4 };
static const unsigned g_rdram_regs[REG_COUNT] = { 2, 3, 4, 5, 6, 8, 9 };
static const char *const g_rdram_names[REG_COUNT] = {
    "delay", "mode", "ref_interval", "ref_row", "ras_interval", "addr_select", "manuf"
};

typedef struct {
    uint32_t mode, config, current_load, select, refresh, latency, rerror, werror;
} ri_snapshot_t;

static uint32_t g_ticks[STOCK_CASE_COUNT][STOCK_CASE_REPS];
static uint32_t g_start[STOCK_CASE_COUNT][STOCK_CASE_REPS];
static uint32_t g_end[STOCK_CASE_COUNT][STOCK_CASE_REPS];
static uint32_t g_digest[STOCK_CASE_COUNT][STOCK_CASE_REPS];
static uint8_t g_status[STOCK_CASE_COUNT][STOCK_CASE_REPS];
static uint32_t g_regs_boot[SLICE_COUNT][REG_COUNT];
static uint32_t g_regs_end[SLICE_COUNT][REG_COUNT];
static uint32_t g_device_ids[SLICE_COUNT];
static uint32_t g_crc_table[256];
static uint32_t g_output_crc;
static volatile uint32_t g_sink;
static uint32_t g_pi_source;
static uint32_t g_pi_asset_base;
static uint32_t g_pi_reference_crc;
static uint32_t g_dom1_boot[4];
static ri_snapshot_t g_ri_boot;
static ri_snapshot_t g_ri_end;
static unsigned g_output_cases;
static bool g_failed;
static uint8_t g_hot[128] __attribute__((aligned(64)));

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
    int n = snprintf(line, sizeof(line), "T64RDRAMSTOCK,%s%s%s\n", kind,
                     fields && *fields ? "," : "", fields && *fields ? fields : "");
    if (n < 0 || (size_t)n >= sizeof(line)) {
        debugf("T64RDRAMSTOCK,ERROR,record_overflow,kind=%s\n", kind);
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
    /* RI_WERROR is documented write-only; retain its readback as raw diagnostics only. */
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

static void read_rdram_snapshot(uint32_t out[SLICE_COUNT][REG_COUNT])
{
    for (unsigned s = 0; s < SLICE_COUNT; ++s)
        for (unsigned r = 0; r < REG_COUNT; ++r)
            out[s][r] = rdram_reg_raw(g_slice_chip[s], g_rdram_regs[r]);
}

static bool rdram_static_regs_same(void)
{
    for (unsigned s = 0; s < SLICE_COUNT; ++s) {
        for (unsigned r = 0; r < REG_COUNT; ++r) {
            /* REF_ROW is the moving next-refresh cursor, not a static config value. */
            if (g_rdram_regs[r] == 5u)
                continue;
            if (g_regs_boot[s][r] != g_regs_end[s][r])
                return false;
        }
    }
    return true;
}

static bool discover_slices(void)
{
    for (unsigned s = 0; s < SLICE_COUNT; ++s) {
        unsigned chip = g_slice_chip[s];
        uint32_t type = rdram_reg_raw(chip, 0);
        if ((type & 0xF0FF0000u) != 0xB0190000u)
            return false;
        uint32_t raw_id = rdram_reg_raw(chip, 1);
        g_device_ids[s] = decode_device_id(bswap32(raw_id));
        if (g_device_ids[s] != g_expected_ids[s])
            return false;
    }
    return true;
}

static uint32_t word_pattern(unsigned slice, uint32_t word)
{
    return 0x13570000u ^ (slice * 0x01010101u) ^ (word * 0x9E3779B9u);
}

static uint32_t write_pattern(unsigned slice, uint32_t word)
{
    return 0xA5000000u ^ (slice * 0x00010001u) ^ word;
}

static uint32_t sp_dmem_pattern(uint32_t word)
{
    return 0xC64A5000u ^ (word * 0x01010101u);
}

static void prepare_regions(void)
{
    for (unsigned s = 0; s < SLICE_COUNT; ++s) {
        uint32_t base = s * SLICE_BYTES;
        volatile uint32_t *cpu = (volatile uint32_t *)KSEG1(base + 0x80000u);
        volatile uint32_t *sp = (volatile uint32_t *)KSEG1(base + 0xA0000u);
        for (uint32_t i = 0; i < CPU_BYTES / 4u; ++i)
            cpu[i] = word_pattern(s, i);
        for (uint32_t i = 0; i < SP_BYTES / 4u; ++i)
            sp[i] = word_pattern(s + 11u, i);
        for (uint32_t i = 0; i < 32; ++i)
            ((volatile uint32_t *)KSEG1(base + 0x80000u))[i] = word_pattern(s, i);
    }
    for (unsigned i = 0; i < sizeof(g_hot) / sizeof(uint32_t); ++i)
        ((uint32_t *)g_hot)[i] = 0x10203040u ^ (i * 0x01010101u);
    data_cache_writeback_invalidate_all();
}

/* Volatile loads keep the timed window to the access loop; CRC runs afterwards. */
static void k_alternate(uintptr_t p0, uintptr_t p1, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i)
        (void)V32((i & 1u) ? p1 : p0);
}

static uint32_t crc_alternate(uintptr_t p0, uintptr_t p1, uint32_t count)
{
    uint32_t crc = 0;
    for (uint32_t i = 0; i < count; ++i)
        crc = crc_word_be(crc, V32((i & 1u) ? p1 : p0));
    return crc;
}

static void k_read_sequential(uintptr_t base, uint32_t words)
{
    volatile uint32_t *p = (volatile uint32_t *)base;
    for (uint32_t i = 0; i < words; ++i)
        (void)p[i];
}

static uint32_t crc_read_strided(uintptr_t base, uint32_t count, uint32_t stride_bytes)
{
    uint32_t crc = 0;
    for (uint32_t i = 0; i < count; ++i)
        crc = crc_word_be(crc, V32(base + i * stride_bytes));
    return crc;
}

static void k_read_lines(uintptr_t base, uint32_t lines)
{
    for (uint32_t i = 0; i < lines; ++i)
        (void)V32(base + i * 16u);
}

static void k_write_sequential(uintptr_t base, unsigned slice, uint32_t words)
{
    volatile uint32_t *p = (volatile uint32_t *)base;
    for (uint32_t i = 0; i < words; ++i)
        p[i] = write_pattern(slice, i);
    __asm__ volatile("sync" ::: "memory");
}

static void invalidate_lines(uintptr_t cached, uint32_t lines)
{
    for (uint32_t i = 0; i < lines; ++i)
        data_cache_hit_invalidate((void *)(cached + i * 16u), 16);
}

static bool set_vi_off(void)
{
    if (VI_CONTROL_REG != 0) {
        VI_CONTROL_REG = 0;
        wait_ms(50);
    }
    return VI_CONTROL_REG == 0;
}

static bool run_pi(uint32_t dest, uint32_t *start, uint32_t *end)
{
    uintptr_t cached = KSEG0(dest);
    if (!pi_wait_idle(COUNT_HZ))
        return false;
    data_cache_hit_writeback_invalidate((void *)cached, PI_BYTES);
    disable_interrupts();
    *start = count_read();
    PI_STATUS_REG = 2u;
    PI_DRAM_REG = dest;
    PI_CART_REG = g_pi_source & 0x1FFFFFFFu;
    PI_WR_LEN_REG = PI_BYTES - 1u;
    bool ok = pi_wait_idle(COUNT_HZ * 2u);
    *end = count_read();
    enable_interrupts();
    data_cache_hit_invalidate((void *)cached, PI_BYTES);
    return ok;
}

static bool run_sp(unsigned direction, uint32_t source_dest, uint32_t *start, uint32_t *end)
{
    disable_interrupts();
    *start = count_read();
    for (uint32_t i = 0; i < SP_BYTES / SP_XFER_BYTES; ++i) {
        SP_MEM_ADDR_REG = 0;
        SP_DRAM_ADDR_REG = source_dest + i * SP_XFER_BYTES;
        if (direction == STOCK_SP_RDRAM_TO_DMEM)
            SP_RD_LEN_REG = SP_XFER_BYTES - 1u;
        else
            SP_WR_LEN_REG = SP_XFER_BYTES - 1u;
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

static uint32_t verify_sp_read(uint32_t phys, unsigned slice, bool *ok)
{
    volatile uint8_t *dmem = (volatile uint8_t *)KSEG1(0x04000000u);
    *ok = true;
    uint32_t crc = 0;
    uint32_t expected[SP_XFER_BYTES / 4u];
    for (uint32_t transfer = 0; transfer < SP_BYTES / SP_XFER_BYTES; ++transfer) {
        SP_MEM_ADDR_REG = 0;
        SP_DRAM_ADDR_REG = phys + transfer * SP_XFER_BYTES;
        SP_RD_LEN_REG = SP_XFER_BYTES - 1u;
        if (!sp_wait_idle(COUNT_HZ * 2u)) {
            *ok = false;
            return 0;
        }
        for (uint32_t w = 0; w < SP_XFER_BYTES / 4u; ++w) {
            expected[w] = word_pattern(slice + 11u, transfer * (SP_XFER_BYTES / 4u) + w);
            if (((volatile uint32_t *)dmem)[w] != expected[w]) {
                *ok = false;
                return 0;
            }
        }
        crc = crc_update(crc, (const uint8_t *)dmem, SP_XFER_BYTES);
    }
    return crc;
}

static void prepare_sp_write_dmem(void)
{
    volatile uint32_t *dmem = (volatile uint32_t *)KSEG1(0x04000000u);
    for (uint32_t w = 0; w < SP_XFER_BYTES / 4u; ++w)
        dmem[w] = sp_dmem_pattern(w);
}

static uint32_t sp_write_crc(void)
{
    uint32_t crc = 0;
    uint8_t chunk[SP_XFER_BYTES];
    for (uint32_t i = 0; i < SP_XFER_BYTES / 4u; ++i) {
        uint32_t value = sp_dmem_pattern(i % (SP_XFER_BYTES / 4u));
        chunk[i * 4u + 0u] = (uint8_t)(value >> 24);
        chunk[i * 4u + 1u] = (uint8_t)(value >> 16);
        chunk[i * 4u + 2u] = (uint8_t)(value >> 8);
        chunk[i * 4u + 3u] = (uint8_t)value;
    }
    for (uint32_t i = 0; i < SP_BYTES / SP_XFER_BYTES; ++i)
        crc = crc_update(crc, chunk, sizeof(chunk));
    return crc;
}

static uint32_t sp_write_check(uint32_t phys, bool *ok)
{
    uint32_t expected = sp_write_crc();
    uint32_t actual = crc_region(KSEG1(phys), SP_BYTES);
    *ok = actual == expected;
    return actual;
}

static uint32_t pi_tuple_read(uint32_t out[4])
{
    out[0] = PI_LAT_REG & 0xFFu;
    out[1] = PI_PWD_REG & 0xFFu;
    out[2] = PI_PGS_REG & 0xFu;
    out[3] = PI_RLS_REG & 0x3u;
    return out[0] | (out[1] << 8) | (out[2] << 16) | (out[3] << 24);
}

static bool pi_prepare_reference(uint32_t dest, uint32_t *crc_out)
{
    uint32_t start, end;
    if (!run_pi(dest, &start, &end))
        return false;
    *crc_out = crc_region(KSEG1(dest), PI_BYTES);
    return true;
}

static bool run_one_case(unsigned index)
{
    const stock_case_t *c = &g_cases[index];
    if (!set_vi_off())
        return false;
    char fields[300];
    snprintf(fields, sizeof(fields), "case=%s,control=%08" PRIx32, c->name, (uint32_t)VI_CONTROL_REG);
    emit("VICHECK", fields, true);

    unsigned slice = c->slice;
    uint32_t phys = c->address;
    for (unsigned rep = 0; rep < STOCK_CASE_REPS; ++rep) {
        uint32_t start = 0, end = 0, digest = 0;
        bool ok = true;
        if (c->family == STOCK_LOOP_CONTROL) {
            uintptr_t p0 = KSEG0((uintptr_t)g_hot);
            uintptr_t p1 = p0 + 64u;
            uint32_t warm = V32(p0) + V32(p1);
            g_sink ^= warm;
            disable_interrupts();
            start = count_read();
            k_alternate(p0, p1, c->operations);
            end = count_read();
            enable_interrupts();
            digest = crc_alternate(p0, p1, c->operations);
        } else if (c->family == STOCK_ROW_HIT || c->family == STOCK_ROW_MISS) {
            uintptr_t p0 = KSEG1(phys);
            uintptr_t p1 = KSEG1(c->aux);
            disable_interrupts();
            start = count_read();
            k_alternate(p0, p1, c->operations);
            end = count_read();
            enable_interrupts();
            digest = crc_alternate(p0, p1, c->operations);
        } else if (c->family == STOCK_CACHED_FILL) {
            uintptr_t cached = KSEG0(phys);
            data_cache_writeback_invalidate_all();
            invalidate_lines(cached, c->operations);
            disable_interrupts();
            start = count_read();
            k_read_lines(cached, c->operations);
            end = count_read();
            enable_interrupts();
            digest = crc_read_strided(cached, c->operations, 16u);
        } else if (c->family == STOCK_UNCACHED_SEQ_READ) {
            disable_interrupts();
            start = count_read();
            k_read_sequential(KSEG1(phys), c->operations);
            end = count_read();
            enable_interrupts();
            digest = crc_read_strided(KSEG1(phys), c->operations, 4u);
        } else if (c->family == STOCK_UNCACHED_SEQ_WRITE) {
            data_cache_writeback_invalidate_all();
            disable_interrupts();
            start = count_read();
            k_write_sequential(KSEG1(phys), slice, c->operations);
            end = count_read();
            enable_interrupts();
            digest = crc_region(KSEG1(phys), CPU_BYTES);
        } else if (c->family == STOCK_PI_TO_RDRAM) {
            ok = run_pi(phys, &start, &end);
            digest = crc_region(KSEG1(phys), PI_BYTES);
        } else if (c->family == STOCK_SP_RDRAM_TO_DMEM) {
            ok = run_sp(STOCK_SP_RDRAM_TO_DMEM, phys, &start, &end);
            if (ok)
                digest = verify_sp_read(phys, slice, &ok);
        } else if (c->family == STOCK_SP_DMEM_TO_RDRAM) {
            prepare_sp_write_dmem();
            data_cache_writeback_invalidate_all();
            ok = run_sp(STOCK_SP_DMEM_TO_RDRAM, phys, &start, &end);
            if (ok)
                digest = sp_write_check(phys, &ok);
        }
        g_start[index][rep] = start;
        g_end[index][rep] = end;
        g_ticks[index][rep] = end - start;
        g_digest[index][rep] = digest;
        g_status[index][rep] = ok ? 1u : 0u;
        g_sink ^= digest;
        if (!ok)
            return false;
    }
    ++g_output_cases;
    return true;
}

static void emit_reg_snapshot(const char *which, const uint32_t regs[SLICE_COUNT][REG_COUNT])
{
    char fields[360];
    for (unsigned s = 0; s < SLICE_COUNT; ++s) {
        int n = snprintf(fields, sizeof(fields), "snapshot=%s,slice=%u,selector=%u,chip=%u,id=%" PRIu32,
                         which, s, 2u * s, g_slice_chip[s], g_device_ids[s]);
        for (unsigned r = 0; r < REG_COUNT; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, ",r%u_%s=%08" PRIx32,
                          g_rdram_regs[r], g_rdram_names[r], regs[s][r]);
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
    char fields[640];
    for (unsigned i = 0; i < STOCK_CASE_COUNT; i += 5) {
        int n = snprintf(fields, sizeof(fields), "start=%u,names=", i);
        for (unsigned j = i; j < STOCK_CASE_COUNT && j < i + 5; ++j)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%s", j == i ? "" : ":", g_cases[j].name);
        emit("ORDER", fields, true);
    }
}

static void emit_cases(void)
{
    char fields[1360];
    for (unsigned i = 0; i < STOCK_CASE_COUNT; ++i) {
        const stock_case_t *c = &g_cases[i];
        int n = snprintf(fields, sizeof(fields), "name=%s,family=%u,slice=%u,selector=%u,address=%08" PRIx32
                         ",aux=%08" PRIx32 ",operations=%" PRIu32 ",bytes=%" PRIu32 ",transfer_bytes=%" PRIu32
                         ",start=", c->name, c->family, c->slice, c->selector, c->address, c->aux,
                         c->operations, c->bytes, c->transfer_bytes);
        for (unsigned r = 0; r < STOCK_CASE_REPS; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%" PRIu32, r ? ":" : "", g_start[i][r]);
        n += snprintf(fields + n, sizeof(fields) - (size_t)n, ",end=");
        for (unsigned r = 0; r < STOCK_CASE_REPS; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%" PRIu32, r ? ":" : "", g_end[i][r]);
        n += snprintf(fields + n, sizeof(fields) - (size_t)n, ",ticks=");
        for (unsigned r = 0; r < STOCK_CASE_REPS; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%" PRIu32, r ? ":" : "", g_ticks[i][r]);
        n += snprintf(fields + n, sizeof(fields) - (size_t)n, ",data_crc32=");
        for (unsigned r = 0; r < STOCK_CASE_REPS; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%08" PRIx32, r ? ":" : "", g_digest[i][r]);
        n += snprintf(fields + n, sizeof(fields) - (size_t)n, ",status=");
        for (unsigned r = 0; r < STOCK_CASE_REPS; ++r)
            n += snprintf(fields + n, sizeof(fields) - (size_t)n, "%s%u", r ? ":" : "", g_status[i][r]);
        if (n < 0 || (size_t)n >= sizeof(fields)) {
            g_failed = true;
            return;
        }
        emit("CASE", fields, true);
    }
}

static void emit_addresses(uintptr_t heap_end, uintptr_t stack)
{
    char fields[240];
    snprintf(fields, sizeof(fields), "name=heap_end,phys=%08" PRIx32 ",bytes=0,note=runtime_boundary", (uint32_t)(heap_end & 0x1FFFFFFFu));
    emit("ADDR", fields, true);
    snprintf(fields, sizeof(fields), "name=stack,phys=%08" PRIx32 ",bytes=0,note=runtime_boundary", (uint32_t)(stack & 0x1FFFFFFFu));
    emit("ADDR", fields, true);
    for (unsigned s = 0; s < SLICE_COUNT; ++s) {
        uint32_t base = s * SLICE_BYTES;
        snprintf(fields, sizeof(fields), "name=cpu_s%u,phys=%08" PRIx32 ",bytes=%u", s, base + 0x80000u, CPU_BYTES);
        emit("ADDR", fields, true);
        snprintf(fields, sizeof(fields), "name=write_s%u,phys=%08" PRIx32 ",bytes=%u", s, base + 0x90000u, CPU_BYTES);
        emit("ADDR", fields, true);
        snprintf(fields, sizeof(fields), "name=sp_s%u,phys=%08" PRIx32 ",bytes=%u", s, base + 0xA0000u, SP_BYTES);
        emit("ADDR", fields, true);
        snprintf(fields, sizeof(fields), "name=pi_s%u,phys=%08" PRIx32 ",bytes=%u", s, base + 0x100000u, PI_BYTES);
        emit("ADDR", fields, true);
    }
    snprintf(fields, sizeof(fields), "name=pi_source,phys=%08" PRIx32 ",bytes=%u,asset_base=%08" PRIx32,
             g_pi_source & 0x1FFFFFFFu, PI_BYTES, g_pi_asset_base & 0x1FFFFFFFu);
    emit("ADDR", fields, true);
}

static void print_orderly_failure(const char *reason)
{
    char fields[200];
    snprintf(fields, sizeof(fields), "reason=%s", reason);
    emit("ERROR", fields, true);
    snprintf(fields, sizeof(fields), "status=failed,cases=%u,crc32=%08" PRIx32, g_output_cases, g_output_crc);
    emit("DONE", fields, false);
    fflush(stderr);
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
    t64_status_init("rdram_stock_timing_probe", T64_BUILD_SHA);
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
    if (!(sp_boot & 1u)) SP_STATUS_REG = 2u;
    if (!sp_wait_idle(COUNT_HZ))
        print_orderly_failure("sp_not_idle_at_start");
    if (!pi_wait_idle(COUNT_HZ))
        print_orderly_failure("pi_not_idle_at_start");

    uint32_t mi_version = MI_VERSION_REG;
    g_dom1_boot[0] = PI_LAT_REG & 0xFFu;
    g_dom1_boot[1] = PI_PWD_REG & 0xFFu;
    g_dom1_boot[2] = PI_PGS_REG & 0xFu;
    g_dom1_boot[3] = PI_RLS_REG & 0x3u;
    g_ri_boot = ri_snapshot();
    if (memory != 8u * MIB || !expanded)
        print_orderly_failure("expansion_pak_required");
    if ((mi_version & 0xFFu) == 1u)
        print_orderly_failure("mi_version_1_unsupported");
    if (!discover_slices())
        print_orderly_failure("slice_map_unexpected");

    uintptr_t heap_end = (uintptr_t)sbrk(0);
    uintptr_t stack = 0;
    __asm__ volatile("move %0, $sp" : "=r"(stack));
    uint32_t heap_phys = (uint32_t)(heap_end & 0x1FFFFFFFu);
    uint32_t stack_phys = (uint32_t)(stack & 0x1FFFFFFFu);
    if (heap_phys >= HEAP_LIMIT || stack_phys < STACK_FLOOR || stack_phys >= STACK_CEILING)
        print_orderly_failure("runtime_overlaps_probe_regions");
    __heap_top = (char *)KSEG0(HEAP_LIMIT);
    if (((uintptr_t)__heap_top & 0x1FFFFFFFu) != HEAP_LIMIT)
        print_orderly_failure("heap_cap_failed");

    char fields[500];
    emit("START", "rom=" ROM_ID, false);
    snprintf(fields, sizeof(fields), "schema=t64_rdram_stock_timing_v2,build_id=%s,seed=0x%08x,count_hz=%u"
             ",memory_size=%" PRIu32 ",expanded=%u,reps=%u,cases=%u,usb_log=%u,vi_before=%08" PRIx32
             ",mi_version=%08" PRIx32,
             T64_RDSTOCK_BUILD_ID, STOCK_CASE_SEED, COUNT_HZ, memory, expanded ? 1u : 0u,
             STOCK_CASE_REPS, STOCK_CASE_COUNT, usb ? 1u : 0u, vi_before, mi_version);
    emit("META", fields, false);
    if (!usb)
        print_orderly_failure("usb_log_init_failed");

    for (unsigned s = 0; s < SLICE_COUNT; ++s) {
        snprintf(fields, sizeof(fields), "slice=%u,base=%08" PRIx32 ",bytes=%u,selector=%u,chip=%u,id=%" PRIu32,
                 s, (uint32_t)(s * SLICE_BYTES), SLICE_BYTES, 2u * s, g_slice_chip[s], g_device_ids[s]);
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
    if ((heap_end & 0x1FFFFFFFu) >= HEAP_LIMIT)
        print_orderly_failure("dfs_heap_overlapped_probe_regions");
    g_pi_asset_base = dfs_rom_addr(PI_ASSET);
    uint32_t asset_size = (uint32_t)dfs_size((uint32_t)asset);
    if (!g_pi_asset_base || asset_size != PI_ASSET_BYTES)
        print_orderly_failure("pi_asset_size_or_address_invalid");
    uint32_t asset_phys = g_pi_asset_base & 0x1FFFFFFFu;
    uint32_t source_offset = (0x10000u - (asset_phys & 0xFFFFu)) & 0xFFFFu;
    if (source_offset + PI_BYTES > asset_size)
        print_orderly_failure("pi_asset_alignment_window_invalid");
    g_pi_source = g_pi_asset_base + source_offset;
    if (!pi_prepare_reference(0x00100000u, &g_pi_reference_crc))
        print_orderly_failure("pi_reference_dma_failed");
    heap_end = (uintptr_t)sbrk(0);
    emit_addresses(heap_end, stack);
    snprintf(fields, sizeof(fields), "bytes=%u,transfer_bytes=%u,asset_size=%" PRIu32
             ",source_phys=%08" PRIx32 ",asset_phys=%08" PRIx32 ",offset=%" PRIu32 ",ref_crc32=%08" PRIx32,
             PI_BYTES, PI_BYTES, asset_size, g_pi_source & 0x1FFFFFFFu, asset_phys, source_offset, g_pi_reference_crc);
    emit("PI_ASSET", fields, true);

    prepare_regions();
    emit_order();
    for (unsigned i = 0; i < STOCK_CASE_COUNT; ++i)
        if (!run_one_case(i))
            print_orderly_failure("case_timeout_or_checksum_failed");

    read_rdram_snapshot(g_regs_end);
    emit_reg_snapshot("end", g_regs_end);
    g_ri_end = ri_snapshot();
    emit_ri("end", &g_ri_end);
    uint32_t dom1_end[4];
    pi_tuple_read(dom1_end);
    emit_pi_tuple("end", dom1_end);
    snprintf(fields, sizeof(fields), "snapshot=end,control=%08" PRIx32, (uint32_t)VI_CONTROL_REG);
    emit("VI", fields, true);
    emit_cases();

    bool regs_same = rdram_static_regs_same();
    bool ri_same = g_ri_boot.mode == g_ri_end.mode && g_ri_boot.config == g_ri_end.config &&
                   g_ri_boot.select == g_ri_end.select && g_ri_boot.refresh == g_ri_end.refresh &&
                   g_ri_boot.latency == g_ri_end.latency;
    /* Historical DONE field name; this now means documented-readable RERROR equality only. */
    bool ri_errors_same = g_ri_boot.rerror == g_ri_end.rerror;
    bool dom1_same = memcmp(g_dom1_boot, dom1_end, sizeof(g_dom1_boot)) == 0;
    bool all_cases = g_output_cases == STOCK_CASE_COUNT;
    bool vi_off = VI_CONTROL_REG == 0;
    bool passed = regs_same && ri_same && ri_errors_same && dom1_same && all_cases && vi_off && !g_failed;
    snprintf(fields, sizeof(fields), "status=%s,cases=%u,crc32=%08" PRIx32
             ",rdram_regs_same=%u,ri_timing_same=%u,ri_errors_same=%u,dom1_same=%u,vi_off=%u,pattern_sink=%08" PRIx32,
             passed ? "passed" : "failed", STOCK_CASE_COUNT, g_output_crc, regs_same ? 1u : 0u,
             ri_same ? 1u : 0u, ri_errors_same ? 1u : 0u, dom1_same ? 1u : 0u, vi_off ? 1u : 0u, g_sink);
    emit("DONE", fields, false);
    fflush(stderr);
    for (;;) {
        uint32_t msg = sc64aux_poll();
        if (msg == T64_AUX_REBOOT_ALT || msg == SC64_AUX_REBOOT) {
            wait_ms(200);
            sc64aux_reboot();
        }
        wait_ms(5);
    }
}
