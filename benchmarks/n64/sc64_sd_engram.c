/*
 * sc64_sd_engram.c - SummerCart64 MicroSD Engram Retrieval & Prefetch Harness
 *
 * Part of Tensor64 (T64-Engram-SD Architecture).
 *
 * Implements non-blocking, zero-stall SDIO streaming from MicroSD into
 * Cartridge SDRAM staging arenas and N64 RDRAM, hiding factual knowledge
 * retrieval latency behind early neural layer compute.
 */

#include "sc64_sd_engram.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#if defined(__GNUC__) && (defined(__mips__) || defined(MIPS))
#include <libdragon.h>
#define HAS_LIBDRAGON 1
#else
#define HAS_LIBDRAGON 0
#endif

/* SC64 Hardware MMIO Registers (Physical 0x1FFF0000, KSEG1 Uncached 0xBFFF0000) */
#define SC64_REG_BASE_PHYS      0x1FFF0000u
#define SC64_REG_BASE_KSEG1     0xBFFF0000u

#define SC64_REG_SR_CMD         0x1FFF0000u
#define SC64_REG_DATA_0         0x1FFF0004u
#define SC64_REG_DATA_1         0x1FFF0008u
#define SC64_REG_VERSION        0x1FFF000Cu
#define SC64_REG_KEY            0x1FFF0010u

#define SC64_SR_CMD_BUSY        (1u << 31)
#define SC64_SR_CMD_ERROR       (1u << 30)

#define SC64_KEY_RESET          0x00000000u
#define SC64_KEY_UNLOCK_1       0x5F554E4Cu
#define SC64_KEY_UNLOCK_2       0x4F434B5Fu

#define SC64_CMD_CONFIG_SET     'C'
#define SC64_CMD_SD_CARD_OP     'i'
#define SC64_CMD_SD_SECTOR_SET  'I'
#define SC64_CMD_SD_READ        's'
#define SC64_CMD_SD_WRITE       'S'

#define SC64_SD_OP_INIT         1u

/* PI DMA safety limit: <= 4 KiB bursts prevent starving the 8 KiB SD RX FIFO */
#define MAX_SAFE_PI_DMA_BURST   4096u

/* Fast direct I/O read/write helpers */
#if HAS_LIBDRAGON
static inline uint32_t sc64_io_read(uint32_t addr)
{
    return io_read(addr);
}

static inline void sc64_io_write(uint32_t addr, uint32_t val)
{
    io_write(addr, val);
}

static inline uint32_t sc64_read_timer(void)
{
    return TICKS_READ();
}
#elif defined(__mips__) || defined(MIPS)
static inline uint32_t sc64_io_read(uint32_t addr)
{
    uintptr_t kseg1_addr = (uintptr_t)((addr & 0x1FFFFFFFu) | 0xA0000000u);
    return *(volatile uint32_t *)kseg1_addr;
}

static inline void sc64_io_write(uint32_t addr, uint32_t val)
{
    uintptr_t kseg1_addr = (uintptr_t)((addr & 0x1FFFFFFFu) | 0xA0000000u);
    *(volatile uint32_t *)kseg1_addr = val;
}

static inline uint32_t sc64_read_timer(void)
{
    uint32_t count;
    __asm__ volatile("mfc0 %0, $9" : "=r"(count));
    return count;
}
#else
/* Host simulated mock MMIO for verification and simulation */
static uint32_t g_host_mock_mmio[256];
static uint32_t g_host_mock_timer = 0;

static inline uint32_t sc64_io_read(uint32_t addr)
{
    size_t idx = (addr & 0x3FCu) >> 2;
    return g_host_mock_mmio[idx];
}

static inline void sc64_io_write(uint32_t addr, uint32_t val)
{
    size_t idx = (addr & 0x3FCu) >> 2;
    g_host_mock_mmio[idx] = val;

    /* If writing a command, automatically clear busy bit in simulated mock */
    if (addr == SC64_REG_SR_CMD) {
        g_host_mock_mmio[0] = 0; /* Busy = 0, Error = 0 */
    }
}

static inline uint32_t sc64_read_timer(void)
{
    g_host_mock_timer += 100;
    return g_host_mock_timer;
}
#endif

/* Global driver state */
static t64_sd_engram_config_t g_config;
static t64_sd_engram_stats_t  g_stats;
static bool                   g_initialized = false;
static bool                   g_prefetch_active = false;
static uint32_t               g_dispatch_time = 0;

/* MurmurHash2 32-bit helper for C runtime */
static uint32_t murmur_hash2_c(const uint8_t *key, size_t len, uint32_t seed)
{
    const uint32_t m = 0x5BD1E995u;
    const int r = 24;
    uint32_t h = (seed ^ (uint32_t)len);

    while (len >= 4) {
        uint32_t k = (uint32_t)key[0] |
                     ((uint32_t)key[1] << 8) |
                     ((uint32_t)key[2] << 16) |
                     ((uint32_t)key[3] << 24);

        k *= m;
        k ^= k >> r;
        k *= m;

        h *= m;
        h ^= k;

        key += 4;
        len -= 4;
    }

    switch (len) {
        case 3: h ^= (uint32_t)key[2] << 16; /* fallthrough */
        case 2: h ^= (uint32_t)key[1] << 8;  /* fallthrough */
        case 1: h ^= (uint32_t)key[0];
                h *= m;
                break;
        default: break;
    }

    h ^= h >> 13;
    h *= m;
    h ^= h >> 15;

    return h;
}

/* FNV-1a 32-bit helper for C runtime */
static uint32_t fnv1a_32_c(const uint8_t *data, size_t len, uint32_t seed)
{
    uint32_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h = (h ^ data[i]) * 0x01000193u;
    }
    return h;
}

int sc64_sd_engram_init(const t64_sd_engram_config_t *config)
{
    if (config) {
        g_config = *config;
    } else {
        /* Default configuration: 512 MB bank, LBA 0, 128B entries */
        g_config.start_lba = 0;
        g_config.total_sectors = 1048576u; /* 512 MB */
        g_config.entry_size = SC64_SD_ENTRY_SIZE_128;
        g_config.d_engram = 64;
        g_config.sdram_staging_addr = SC64_SD_ENGRAM_SDRAM_STAGING;
        g_config.use_direct_mmio = true;
    }

    if (g_config.entry_size != SC64_SD_ENTRY_SIZE_128 &&
        g_config.entry_size != SC64_SD_ENTRY_SIZE_512) {
        return -1;
    }

    /* Unlock SC64 control registers */
    sc64_io_write(SC64_REG_KEY, SC64_KEY_RESET);
    sc64_io_write(SC64_REG_KEY, SC64_KEY_UNLOCK_1);
    sc64_io_write(SC64_REG_KEY, SC64_KEY_UNLOCK_2);

    /* Initialize SD controller on cart if needed */
    sc64_io_write(SC64_REG_DATA_0, 0);
    sc64_io_write(SC64_REG_DATA_1, SC64_SD_OP_INIT);
    sc64_io_write(SC64_REG_SR_CMD, SC64_CMD_SD_CARD_OP);

    /* Wait briefly for SD initialization acknowledge */
    uint32_t timeout = 100000u;
    while ((sc64_io_read(SC64_REG_SR_CMD) & SC64_SR_CMD_BUSY) && --timeout) {}
    if (timeout == 0 || (sc64_io_read(SC64_REG_SR_CMD) & SC64_SR_CMD_ERROR)) {
        g_stats.hardware_errors++;
        return -2;
    }

    memset(&g_stats, 0, sizeof(g_stats));
    g_initialized = true;
    g_prefetch_active = false;

    return 0;
}

void sc64_sd_engram_deinit(void)
{
    g_initialized = false;
    g_prefetch_active = false;
}

uint32_t sc64_sd_engram_calc_lba(uint32_t token_prev, uint32_t token_curr, uint32_t *out_entry_in_sector)
{
    uint8_t key_bytes[4];
    key_bytes[0] = (uint8_t)((token_prev >> 8) & 0xFF);
    key_bytes[1] = (uint8_t)(token_prev & 0xFF);
    key_bytes[2] = (uint8_t)((token_curr >> 8) & 0xFF);
    key_bytes[3] = (uint8_t)(token_curr & 0xFF);

    uint32_t primary_hash = murmur_hash2_c(key_bytes, 4, 0x9747B28Cu);

    uint32_t entries_per_sec = SC64_SD_SECTOR_SIZE / g_config.entry_size;
    uint32_t total_slots = g_config.total_sectors * entries_per_sec;

    uint32_t slot_idx = primary_hash % total_slots;
    uint32_t lba = g_config.start_lba + (slot_idx / entries_per_sec);

    if (out_entry_in_sector) {
        *out_entry_in_sector = slot_idx % entries_per_sec;
    }

    return lba;
}

uint16_t sc64_sd_engram_calc_fingerprint(uint32_t token_prev, uint32_t token_curr)
{
    uint8_t key_bytes[4];
    key_bytes[0] = (uint8_t)((token_prev >> 8) & 0xFF);
    key_bytes[1] = (uint8_t)(token_prev & 0xFF);
    key_bytes[2] = (uint8_t)((token_curr >> 8) & 0xFF);
    key_bytes[3] = (uint8_t)(token_curr & 0xFF);

    uint32_t h = fnv1a_32_c(key_bytes, 4, 0x5436u);
    return (uint16_t)(((h >> 16) ^ (h & 0xFFFFu)) & 0xFFFFu);
}

int sc64_sd_engram_prefetch(uint32_t lba, uint32_t sdram_target_addr)
{
    if (!g_initialized) {
        int err = sc64_sd_engram_init(NULL);
        if (err != 0) return err;
    }

    /* Check if previous transfer is still busy */
    if (sc64_io_read(SC64_REG_SR_CMD) & SC64_SR_CMD_BUSY) {
        /* Rare case: previous command not finished */
        uint32_t t = 10000u;
        while ((sc64_io_read(SC64_REG_SR_CMD) & SC64_SR_CMD_BUSY) && --t) {}
        if (t == 0) {
            g_stats.hardware_errors++;
            return -1;
        }
    }

    g_dispatch_time = sc64_read_timer();
    g_stats.total_prefetches++;
    g_stats.last_dispatch_lba = lba;

    /* 1. Set SD starting sector LBA */
    sc64_io_write(SC64_REG_DATA_0, lba);
    sc64_io_write(SC64_REG_DATA_1, 0);
    sc64_io_write(SC64_REG_SR_CMD, SC64_CMD_SD_SECTOR_SET);

    /* 2. Dispatch non-blocking SD read (1 sector = 512 bytes) */
    sc64_io_write(SC64_REG_DATA_0, sdram_target_addr);
    sc64_io_write(SC64_REG_DATA_1, 1);
    sc64_io_write(SC64_REG_SR_CMD, SC64_CMD_SD_READ);

    /* CRITICAL: Do NOT wait for completion here!
     * The hardware SD controller and FPGA DMA engine stream the sector into
     * Cartridge SDRAM in the background while the CPU/RSP compute Layer 0-2.
     */
    g_prefetch_active = true;
    return 0;
}

int sc64_sd_engram_poll_ready(void)
{
    g_stats.poll_ready_checks++;
    uint32_t sr = sc64_io_read(SC64_REG_SR_CMD);

    if (sr & SC64_SR_CMD_BUSY) {
        return 0; /* Busy */
    }

    if (sr & SC64_SR_CMD_ERROR) {
        g_stats.hardware_errors++;
        g_prefetch_active = false;
        return -1; /* Hardware error */
    }

    g_prefetch_active = false;
    return 1; /* Ready */
}

int sc64_sd_engram_wait_ready(uint32_t timeout_cycles)
{
    if (timeout_cycles == 0) {
        timeout_cycles = SC64_SD_ENGRAM_DEFAULT_TIMEOUT_CYCLES;
    }
    uint32_t t0 = sc64_read_timer();
    uint32_t spins = 0;

    while (1) {
        int status = sc64_sd_engram_poll_ready();
        if (status == 1) {
            uint32_t t1 = sc64_read_timer();
            uint32_t duration = t1 - g_dispatch_time;
            g_stats.last_retrieval_cycles = duration;

            if (spins == 0) {
                g_stats.immediate_ready_count++;
            } else {
                g_stats.total_wait_cycles += (t1 - t0);
            }
            return 0;
        }
        if (status < 0) {
            return -2; /* Hardware error */
        }

        spins++;
        if (sc64_read_timer() - t0 > timeout_cycles) {
            g_stats.hardware_errors++;
            return -1; /* Timeout */
        }
    }
}

int sc64_sd_engram_dma_to_rdram(void *rdram_dst, uint32_t sdram_src_addr, size_t bytes)
{
    if (!rdram_dst || bytes == 0) {
        return -1;
    }

    /* Enforce 8-byte alignment for PI DMA */
    if (((uintptr_t)rdram_dst & 7u) != 0 || (sdram_src_addr & 7u) != 0) {
        return -2;
    }

#if HAS_LIBDRAGON
    /* Chunk large transfers to avoid bus preemption hazard with SD RX FIFO */
    uint8_t *dst = (uint8_t *)rdram_dst;
    uint32_t src = sdram_src_addr;
    size_t remaining = bytes;

    while (remaining > 0) {
        size_t chunk = (remaining > MAX_SAFE_PI_DMA_BURST) ? MAX_SAFE_PI_DMA_BURST : remaining;
        data_cache_hit_writeback_invalidate(dst, chunk);
        dma_read(dst, src, chunk);

        dst += chunk;
        src += chunk;
        remaining -= chunk;
    }
    return 0;
#else
    /* Non-Libdragon stub / simulator fallback */
    uintptr_t kseg1_src = (uintptr_t)((sdram_src_addr & 0x1FFFFFFFu) | 0xA0000000u);
    memcpy(rdram_dst, (const void *)kseg1_src, bytes);
    return 0;
#endif
}

static inline uint16_t sc64_from_be16(uint16_t val)
{
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    return (uint16_t)(((val & 0xFFu) << 8) | ((val >> 8) & 0xFFu));
#else
    return val;
#endif
}

static inline uint32_t sc64_from_be32(uint32_t val)
{
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    return __builtin_bswap32(val);
#else
    return val;
#endif
}

bool sc64_sd_engram_verify_fingerprint(const t64_engram_entry_128_t *entry, uint32_t token_prev, uint32_t token_curr)
{
    if (!entry) return false;

    uint16_t flags = sc64_from_be16(entry->flags);

    /* Check validity bit */
    if (!(flags & SC64_SD_FLAG_VALID)) {
        g_stats.empty_slot_misses++;
        return false;
    }

    uint16_t expected_fp = sc64_sd_engram_calc_fingerprint(token_prev, token_curr);
    uint32_t expected_key = ((token_prev & 0xFFFFu) << 16) | (token_curr & 0xFFFFu);

    uint16_t entry_fp = sc64_from_be16(entry->fingerprint);
    uint32_t entry_key = sc64_from_be32(entry->token_key);

    if (entry_fp != expected_fp || entry_key != expected_key) {
        g_stats.collision_rejections++;
        return false;
    }

    g_stats.valid_retrievals++;
    return true;
}

float sc64_sd_engram_scale_to_float(uint16_t fp16_val)
{
    /* Software IEEE-754 half-precision to single-precision float conversion */
    uint32_t sign = (fp16_val & 0x8000u) << 16;
    uint32_t exp = (fp16_val & 0x7C00u) >> 10;
    uint32_t mant = (fp16_val & 0x03FFu);

    if (exp == 0) {
        if (mant == 0) {
            union { uint32_t u; float f; } zero;
            zero.u = sign;
            return zero.f;
        }
        /* Subnormal */
        while (!(mant & 0x0400u)) {
            mant <<= 1;
            exp--;
        }
        exp++;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        /* Inf / NaN */
        union { uint32_t u; float f; } inf;
        inf.u = sign | 0x7F800000u | (mant << 13);
        return inf.f;
    }

    exp = exp + (127 - 15);
    mant = mant << 13;

    union { uint32_t u; float f; } result;
    result.u = sign | (exp << 23) | mant;
    return result.f;
}

void sc64_sd_engram_get_stats(t64_sd_engram_stats_t *out_stats)
{
    if (out_stats) {
        *out_stats = g_stats;
    }
}

void sc64_sd_engram_reset_stats(void)
{
    memset(&g_stats, 0, sizeof(g_stats));
}
