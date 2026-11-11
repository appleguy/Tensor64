/*
 * PI DOM1 soak probe ROM (generalizes pi_timing_sweep_probe set E).
 *
 * Streams a 24 MiB PRNG payload (DFS, cart SDRAM) with raw PI DMA at the control
 * timing (5,5,15,1) and the candidate (5,4,15,0), for several DMA sizes and
 * cart-address alignments, word-comparing every DMA against the regenerated stream.
 * Each config moves 32 MiB, walking the whole payload (wrapping once).
 *
 * CONTRACT: same as pi_timing_sweep_probe: t64_crash_recovery_install() first,
 * IRQs off around each DMA, DOM1 restored to (5,5,15,1) and read back after each config,
 * no USB/debugf while non-control timing is active.
 * Lines: PI_SWEEP_META, PI_SWEEP (extra fields dma_bytes, start_off), PI_SWEEP_DONE.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <libdragon.h>
#include <malloc.h>

#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"

#define TPS 46875000u
#define TIMEOUT_TICKS (2u * TPS)

#define PI_REG_DRAM   (*(volatile uint32_t *)0xA4600000u)
#define PI_REG_CART   (*(volatile uint32_t *)0xA4600004u)
#define PI_REG_RD_LEN (*(volatile uint32_t *)0xA4600008u)
#define PI_REG_WR_LEN (*(volatile uint32_t *)0xA460000Cu)
#define PI_REG_STATUS (*(volatile uint32_t *)0xA4600010u)
#define PIR_LAT       (*(volatile uint32_t *)0xA4600014u)
#define PIR_PWD       (*(volatile uint32_t *)0xA4600018u)
#define PIR_PGS       (*(volatile uint32_t *)0xA460001Cu)
#define PIR_RLS       (*(volatile uint32_t *)0xA4600020u)

#define SP_REG_MEM_ADDR  (*(volatile uint32_t *)0xA4040000u)
#define SP_REG_DRAM_ADDR (*(volatile uint32_t *)0xA4040004u)
#define SP_REG_RD_LEN    (*(volatile uint32_t *)0xA4040008u)
#define SP_REG_WR_LEN    (*(volatile uint32_t *)0xA404000Cu)
#define SP_REG_DMA_BUSY  (*(volatile uint32_t *)0xA4040018u)
#define SP_LOAD_BYTES    4096u

#define N64_PI_RESET    0x00000001u
#define N64_PI_CLR_INTR 0x00000002u

#define CHUNK_BYTES   65536u
#define CHUNK_WORDS   16384u
#define PAYLOAD_CHUNKS 384u
#define PAYLOAD_BYTES (PAYLOAD_CHUNKS * CHUNK_BYTES) /* 25165824 */
#define CONFIG_BYTES  33554432u
#define MAX_DMA_BYTES 262144u

#define PAYLOAD_SEED_BASE 0x9E3779B9u

#ifndef T64_ROM_BUILD_ID
#define T64_ROM_BUILD_ID "pi-dom1-soak-v1"
#endif

typedef struct {
    uint32_t lat, pwd, pgs, rls;
    bool is_control;
    uint32_t dma_bytes;
    uint32_t start_off;
    uint32_t load; /* bit0: CPU uncached RDRAM read-modify-write, bit1: SP DMA RDRAM<->DMEM ping-pong, during the PI DMA */
} soak_config_t;

#define TIM(l, w, g, r, sz, off) {l, w, g, r, false, sz, off, 0}
#define CTL(sz, off) {5, 5, 15, 1, true, sz, off, 0}
#define CAN(sz, off) {5, 4, 15, 0, false, sz, off, 0}
#define CTLL(sz, off, ld) {5, 5, 15, 1, true, sz, off, ld}
#define CANL(sz, off, ld) {5, 4, 15, 0, false, sz, off, ld}

#define SET_NAME "W"
static const soak_config_t g_configs[] = {
    CTL(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CAN(65536,0),
    CTL(65536,0),
};

#define NUM_CONFIGS (sizeof(g_configs) / sizeof(g_configs[0]))

static uint32_t dom1_bad = 0;
static uint32_t *dst_buf = NULL;
static uint32_t *exp_buf = NULL;
static volatile uint32_t *load_buf_uc = NULL; /* uncached scratch (KSEG1) for the load generators */
static uint32_t load_phys = 0;
static uint32_t load_toggle = 0;
static uint32_t load_idx = 0;
static int32_t exp_chunk = -1;

static inline uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static inline void dom1_set(uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls)
{
    PIR_LAT = lat;
    PIR_PWD = pwd;
    PIR_PGS = pgs;
    PIR_RLS = rls;
}

static inline bool dom1_check(uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls)
{
    return PIR_LAT == lat && PIR_PWD == pwd && PIR_PGS == pgs && PIR_RLS == rls;
}

static inline void dom1_restore_control(void)
{
    dom1_set(5u, 5u, 15u, 1u);
    if (!dom1_check(5u, 5u, 15u, 1u)) {
        dom1_bad++;
    }
}

/* One slice of background RDRAM traffic; called from the PI DMA wait loop. */
static inline void load_step(uint32_t load)
{
    if (load & 1u) {
        for (uint32_t k = 0; k < 4u; k++) {
            uint32_t i = (load_idx++) & 0x3FFFu;
            load_buf_uc[i] = load_buf_uc[i] + 1u;
        }
    }
    if ((load & 2u) && !(SP_REG_DMA_BUSY & 1u)) {
        SP_REG_MEM_ADDR = 0u; /* DMEM */
        SP_REG_DRAM_ADDR = load_phys + 0x10000u;
        if (load_toggle++ & 1u) {
            SP_REG_WR_LEN = SP_LOAD_BYTES - 1u; /* DMEM -> RDRAM (RDRAM write) */
        } else {
            SP_REG_RD_LEN = SP_LOAD_BYTES - 1u; /* RDRAM -> DMEM (RDRAM read) */
        }
    }
}

/* Expected payload word at 32-bit word index w, regenerating the cached chunk when it changes. */
static inline uint32_t expected_word(uint32_t w)
{
    int32_t c = (int32_t)(w / CHUNK_WORDS);
    if (c != exp_chunk) {
        uint32_t state = PAYLOAD_SEED_BASE * ((uint32_t)c + 1u);
        for (uint32_t i = 0; i < CHUNK_WORDS; i++) {
            exp_buf[i] = xorshift32(&state);
        }
        exp_chunk = c;
    }
    return exp_buf[w % CHUNK_WORDS];
}

/* The payload is word-aligned in ROM, but a cart address at start_off % 8 == 2/6 is a halfword offset:
 * the DMA then delivers payload bytes shifted by that many bytes, so compare against bytes, not words. */
static inline uint8_t expected_byte(uint32_t byte_off)
{
    uint32_t w = expected_word(byte_off >> 2);
    return (uint8_t)(w >> (24u - 8u * (byte_off & 3u)));
}

static bool run_soak(uint32_t payload_cart_base)
{
    bool all_control_ok = true;

    dom1_set(5u, 5u, 15u, 1u);
    if (!dom1_check(5u, 5u, 15u, 1u)) {
        dom1_bad++;
    }

    debugf("T64BENCH,PI_SWEEP_META,rom_build_id=%s,set=%s,configs=%u,payload_bytes=%u,config_bytes=%u,payload_seed=0x%08X,payload_cart_base=0x%08X\n",
           T64_ROM_BUILD_ID, SET_NAME, (unsigned)NUM_CONFIGS, (unsigned)PAYLOAD_BYTES,
           (unsigned)CONFIG_BYTES, (unsigned)PAYLOAD_SEED_BASE, (unsigned)payload_cart_base);

    for (uint32_t cfg_idx = 0; cfg_idx < NUM_CONFIGS; cfg_idx++) {
        const soak_config_t cfg = g_configs[cfg_idx];
        const uint32_t dmas = CONFIG_BYTES / cfg.dma_bytes;
        const uint32_t walk_span = PAYLOAD_BYTES - MAX_DMA_BYTES - 8u; /* keeps off + size inside the payload */

        dom1_set(cfg.lat, cfg.pwd, cfg.pgs, cfg.rls);
        uint32_t readback_ok = dom1_check(cfg.lat, cfg.pwd, cfg.pgs, cfg.rls) ? 1u : 0u;

        uint32_t timeouts = 0, bad_words = 0, bad_dmas = 0, bad_bits_or = 0;
        int32_t first_bad_dma = -1, first_bad_byte = -1;
        uint32_t ticks_min = 0xFFFFFFFFu, ticks_max = 0;
        uint64_t ticks_total = 0;

        for (uint32_t i = 0; i < dmas; i++) {
            /* offset of this DMA inside the payload: walk by dma_bytes, wrap inside walk_span, keep start_off alignment */
            uint32_t pos = (i * cfg.dma_bytes) % (walk_span & ~7u);
            uint32_t off = pos + cfg.start_off;
            uint32_t cart_addr = payload_cart_base + off;

            data_cache_hit_invalidate(dst_buf, cfg.dma_bytes);
            disable_interrupts();

            uint32_t t_pre = TICKS_READ();
            while (PI_REG_STATUS & 3u) {
                if ((uint32_t)(TICKS_READ() - t_pre) > TIMEOUT_TICKS) {
                    PI_REG_STATUS = N64_PI_RESET | N64_PI_CLR_INTR;
                    break;
                }
            }

            uint32_t t_start = TICKS_READ();
            PI_REG_DRAM = ((uint32_t)dst_buf) & 0x1FFFFFFFu;
            PI_REG_CART = cart_addr;
            PI_REG_WR_LEN = cfg.dma_bytes - 1u;

            bool dma_timed_out = false;
            while (PI_REG_STATUS & 3u) {
                if ((uint32_t)(TICKS_READ() - t_start) > TIMEOUT_TICKS) {
                    dma_timed_out = true;
                    PI_REG_STATUS = N64_PI_RESET | N64_PI_CLR_INTR;
                    break;
                }
                if (cfg.load) load_step(cfg.load);
            }
            uint32_t t_end = TICKS_READ();
            enable_interrupts();
            while (SP_REG_DMA_BUSY & 1u) { }

            uint32_t dt = t_end - t_start;
            ticks_total += dt;
            if (dt < ticks_min) ticks_min = dt;
            if (dt > ticks_max) ticks_max = dt;
            if (dma_timed_out) timeouts++;

            /* Compare: aligned start compares words; shifted start compares bytes. */
            bool dma_bad = false;
            if ((cfg.start_off & 3u) == 0u) {
                uint32_t w0 = off >> 2;
                for (uint32_t w = 0; w < cfg.dma_bytes / 4u; w++) {
                    uint32_t got = dst_buf[w];
                    uint32_t exp = expected_word(w0 + w);
                    if (got != exp) {
                        bad_words++;
                        dma_bad = true;
                        bad_bits_or |= got ^ exp;
                        if (first_bad_dma < 0) { first_bad_dma = (int32_t)i; first_bad_byte = (int32_t)(w * 4u); }
                    }
                }
            } else {
                const uint8_t *got8 = (const uint8_t *)dst_buf;
                for (uint32_t b = 0; b < cfg.dma_bytes; b += 4u) {
                    uint32_t got = ((uint32_t)got8[b] << 24) | ((uint32_t)got8[b + 1] << 16) |
                                   ((uint32_t)got8[b + 2] << 8) | (uint32_t)got8[b + 3];
                    uint32_t exp = ((uint32_t)expected_byte(off + b) << 24) | ((uint32_t)expected_byte(off + b + 1) << 16) |
                                   ((uint32_t)expected_byte(off + b + 2) << 8) | (uint32_t)expected_byte(off + b + 3);
                    if (got != exp) {
                        bad_words++;
                        dma_bad = true;
                        bad_bits_or |= got ^ exp;
                        if (first_bad_dma < 0) { first_bad_dma = (int32_t)i; first_bad_byte = (int32_t)b; }
                    }
                }
            }
            if (dma_bad) bad_dmas++;
        }

        dom1_restore_control();

        debugf("T64BENCH,PI_SWEEP,cfg=%u,lat=%u,pwd=%u,pgs=%u,rls=%u,dma_bytes=%u,start_off=%u,load=%u"
               ",readback_ok=%u,dmas=%u,timeouts=%u,ticks_total=%llu"
               ",ticks_min=%lu,ticks_max=%lu,bytes=%u"
               ",bad_words=%u,bad_dmas=%u,first_bad_dma=%d,first_bad_byte=%d,bad_bits_or=0x%08X\n",
               (unsigned)cfg_idx, (unsigned)cfg.lat, (unsigned)cfg.pwd, (unsigned)cfg.pgs, (unsigned)cfg.rls,
               (unsigned)cfg.dma_bytes, (unsigned)cfg.start_off, (unsigned)cfg.load,
               (unsigned)readback_ok, (unsigned)dmas, (unsigned)timeouts, (unsigned long long)ticks_total,
               (unsigned long)ticks_min, (unsigned long)ticks_max, (unsigned)(dmas * cfg.dma_bytes),
               (unsigned)bad_words, (unsigned)bad_dmas, (int)first_bad_dma, (int)first_bad_byte,
               (unsigned)bad_bits_or);

        if (cfg.is_control && (bad_words != 0 || timeouts != 0 || readback_ok != 1u)) {
            all_control_ok = false;
        }
    }
    return all_control_ok;
}

static bool set_rom_write(bool enabled, uint32_t *previous)
{
    io_write(0x1fff0010u, 0);
    io_write(0x1fff0010u, 0x5f554e4cu);
    io_write(0x1fff0010u, 0x4f434b5fu);
    io_write(0x1fff0004u, 1);
    io_write(0x1fff0008u, enabled ? 1 : 0);
    io_write(0x1fff0000u, 'C');
    uint32_t start = TICKS_READ(), status;
    do {
        status = io_read(0x1fff0000u);
        if (!(status & 0x80000000u)) break;
        sc64aux_poll();
    } while ((uint32_t)(TICKS_READ()-start) < TICKS_FROM_MS(250));
    if (status & 0xc0000000u) return false;
    if (previous) *previous = io_read(0x1fff0008u) & 1u;
    return true;
}

/* Scratch [32,40) MiB is outside the 24 MiB ROM and USB staging [56,64). */
static bool test_writes(void)
{
    uint32_t *src = memalign(64, CHUNK_BYTES), *dst = memalign(64, CHUNK_BYTES);
    if (!src || !dst) return false;
    uint32_t previous = 0;
    if (!set_rom_write(true, &previous)) { debugf("T64BENCH,WRITE_ENABLE_FAIL\n"); return false; }
    bool ok = true;
    for (uint32_t cfg = 0; cfg < 4; cfg++) {
        uint32_t pwd = (cfg == 0 || cfg == 3) ? 5 : 4;
        uint32_t rls = (cfg == 1) ? 0 : 1;
        uint32_t bad = 0, timeouts = 0;
        for (uint32_t i = 0; i < 512; i++) {
            uint32_t state = PAYLOAD_SEED_BASE ^ (i * 0x10204081u) ^ rls;
            for (uint32_t w = 0; w < CHUNK_WORDS; w++) src[w] = xorshift32(&state);
            data_cache_hit_writeback_invalidate(src, CHUNK_BYTES);
            data_cache_hit_invalidate(dst, CHUNK_BYTES);
            uint32_t addr = 0x12000000u + (i % 128u) * CHUNK_BYTES;
            disable_interrupts();
            while (PI_REG_STATUS & 3u) { }
            dom1_set(5,pwd,15,rls);
            if (!dom1_check(5,pwd,15,rls)) timeouts++;
            PI_REG_DRAM = (uint32_t)src & 0x1fffffffu;
            PI_REG_CART = addr;
            uint32_t t = TICKS_READ();
            PI_REG_RD_LEN = CHUNK_BYTES - 1u;
            while (PI_REG_STATUS & 3u) {
                if ((uint32_t)(TICKS_READ()-t) > TIMEOUT_TICKS) { PI_REG_STATUS = N64_PI_RESET | N64_PI_CLR_INTR; timeouts++; break; }
            }
            dom1_restore_control();
            PI_REG_DRAM = (uint32_t)dst & 0x1fffffffu;
            PI_REG_CART = addr;
            t = TICKS_READ();
            PI_REG_WR_LEN = CHUNK_BYTES - 1u;
            while (PI_REG_STATUS & 3u) {
                if ((uint32_t)(TICKS_READ()-t) > TIMEOUT_TICKS) { PI_REG_STATUS = N64_PI_RESET | N64_PI_CLR_INTR; timeouts++; break; }
            }
            enable_interrupts();
            for (uint32_t w = 0; w < CHUNK_WORDS; w++) if (src[w] != dst[w]) bad++;
        }
        debugf("T64BENCH,PI_WRITE,lat=5,pwd=%u,pgs=15,rls=%u,bytes=33554432,bad_words=%u,timeouts=%u\n", (unsigned)pwd,(unsigned)rls,(unsigned)bad,(unsigned)timeouts);
        if (bad || timeouts) ok = false;
    }
    if (!set_rom_write(previous != 0, NULL)) ok = false;
    free(src); free(dst);
    return ok;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("pi_timing_v2_write", T64_BUILD_SHA);

    if (!debug_init_usblog()) {
        return 1;
    }

    int dfs_rc = dfs_init(DFS_DEFAULT_LOCATION);
    if (dfs_rc != DFS_ESUCCESS) {
        debugf("ERROR,dfs_init_failed,rc=%d\n", dfs_rc);
        debugf("T64BENCH,PI_SWEEP_DONE,pass=0,dom1_bad=0\n");
        return 1;
    }

    uint32_t raw_payload_addr = dfs_rom_addr("payload.bin");
    if (!raw_payload_addr) {
        debugf("ERROR,payload_missing\n");
        debugf("T64BENCH,PI_SWEEP_DONE,pass=0,dom1_bad=0\n");
        return 1;
    }
    uint32_t payload_cart_base = (raw_payload_addr & 0x1FFFFFFFu) | 0x10000000u;

    dst_buf = memalign(64, MAX_DMA_BYTES);
    exp_buf = memalign(64, CHUNK_BYTES);
    void *load_cached = memalign(64, 2u * CHUNK_BYTES); /* 64 KiB CPU-load area + 64 KiB SP DMA area */
    if (!dst_buf || !exp_buf || !load_cached) {
        debugf("ERROR,buffer_alloc_failed\n");
        debugf("T64BENCH,PI_SWEEP_DONE,pass=0,dom1_bad=0\n");
        return 1;
    }

    load_phys = ((uint32_t)load_cached) & 0x1FFFFFFFu;
    load_buf_uc = (volatile uint32_t *)(0xA0000000u | load_phys);
    data_cache_hit_writeback_invalidate(load_cached, 2u * CHUNK_BYTES);

    bool pass = test_writes() && dom1_bad == 0;
    debugf("T64BENCH,PI_SWEEP_DONE,pass=%u,dom1_bad=%u\n", pass ? 1u : 0u, (unsigned)dom1_bad);
    return pass ? 0 : 1;
}
