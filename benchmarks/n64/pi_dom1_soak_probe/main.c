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
#include "../common/t64_status.h"
#include "../common/t64_pwd0.h"

#define TPS 46875000u
#define TIMEOUT_TICKS (2u * TPS)

#define PI_REG_DRAM   (*(volatile uint32_t *)0xA4600000u)
#define PI_REG_CART   (*(volatile uint32_t *)0xA4600004u)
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
#define CTL(sz, off) {40, 0, 15, 0, true, sz, off, 0}
#define CAN(sz, off) {5, 4, 15, 0, false, sz, off, 0}
#define CTLL(sz, off, ld) {40, 0, 15, 0, true, sz, off, ld}
#define CANL(sz, off, ld) {5, 4, 15, 0, false, sz, off, ld}

#ifdef T64_SOAK_HEADROOM
#define SET_NAME "H"
/* Headroom set: 64 KiB DMAs, +0, no load. PGS sweep at (5,4,*,0), one 5-cycle candidate, LAT/PWD/RLS neighbours. Controls bracket every group. */
static const soak_config_t g_configs[] = {
    CTL(65536, 0),
    TIM(5, 4, 15, 0, 65536, 0), TIM(5, 4, 14, 0, 65536, 0), TIM(5, 4, 13, 0, 65536, 0), TIM(5, 4, 12, 0, 65536, 0),
    CTL(65536, 0),
    TIM(5, 4, 11, 0, 65536, 0), TIM(5, 4, 10, 0, 65536, 0), TIM(5, 4, 9, 0, 65536, 0), TIM(5, 4, 8, 0, 65536, 0),
    CTL(65536, 0),
    TIM(5, 4, 7, 0, 65536, 0), TIM(5, 4, 6, 0, 65536, 0), TIM(5, 4, 5, 0, 65536, 0), TIM(5, 4, 4, 0, 65536, 0),
    CTL(65536, 0),
    TIM(5, 3, 15, 0, 65536, 0),  /* 5 cycles per word: PWD 3 (64 ns /RD low) already fails at RLS 1 */
    TIM(4, 4, 15, 0, 65536, 0), TIM(3, 4, 15, 0, 65536, 0), TIM(5, 4, 15, 0, 65536, 0),
    CTL(65536, 0),
};
#elif defined(T64_SOAK_RLS)
#define SET_NAME "R"
/* RLS isolation: 64 KiB DMAs, +0, no load. RLS 0..3 at PWD 4 and PWD 5 (one field changes against the (5,4,15,0) candidate). Controls bracket every group. */
static const soak_config_t g_configs[] = {
    CTL(65536, 0),
    TIM(5, 4, 15, 0, 65536, 0), TIM(5, 4, 15, 1, 65536, 0), TIM(5, 4, 15, 2, 65536, 0), TIM(5, 4, 15, 3, 65536, 0),
    CTL(65536, 0),
    TIM(5, 5, 15, 0, 65536, 0), TIM(5, 5, 15, 1, 65536, 0), TIM(5, 5, 15, 2, 65536, 0), TIM(5, 5, 15, 3, 65536, 0),
    CTL(65536, 0),
};
#elif defined(T64_SOAK_PWD2)
#define SET_NAME "P"
/* PWD floor search: 64 KiB DMAs, +0, no load. PWD 2 (4 cycles / 48 ns per
 * word) bracketed by the PWD 3 candidate and controls; one small size, one
 * large size and one shifted start to catch alignment effects at the new
 * minimum. */
static const soak_config_t g_configs[] = {
    CTL(65536, 0),
    TIM(5, 3, 15, 0, 65536, 0), CTL(65536, 0),
    TIM(5, 2, 15, 0, 65536, 0), CTL(65536, 0),
    TIM(5, 2, 15, 0, 4096, 0), CTL(4096, 0),
    TIM(5, 2, 15, 0, 262144, 0), CTL(262144, 0),
    TIM(5, 2, 15, 0, 65536, 2), CTL(65536, 2),
    CTL(65536, 0),
};
#else
#define SET_NAME "S"
/* Candidate variants, each followed by a control at the same size/alignment. */
static const soak_config_t g_configs[] = {
    CTL(65536, 0),
    CAN(65536, 0),     CTL(65536, 0),
    CAN(4096, 0),      CTL(4096, 0),
    CAN(16384, 0),     CTL(16384, 0),
    CAN(262144, 0),    CTL(262144, 0),
    CAN(65536, 2),     CTL(65536, 2),
    CAN(65536, 4),     CTL(65536, 4),
    CAN(65536, 6),     CTL(65536, 6),
    CAN(16384, 2),     CTL(16384, 2),
    CAN(4096, 6),      CTL(4096, 6),
    CAN(65536, 0),     CTL(65536, 0),
    /* PI DMA while the CPU and/or the SP DMA engine hit RDRAM */
    CANL(65536, 0, 1), CTLL(65536, 0, 1),
    CANL(65536, 0, 2), CTLL(65536, 0, 2),
    CANL(65536, 0, 3), CTLL(65536, 0, 3),
    CANL(16384, 4, 3), CTLL(16384, 4, 3),
};
#endif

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
    dom1_set(40u, 0u, 15u, 0u);
    if (!dom1_check(40u, 0u, 15u, 0u)) {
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

    if (!t64_pwd0_arm()) dom1_bad++;
    dom1_set(40u, 0u, 15u, 0u);
    if (!dom1_check(40u, 0u, 15u, 0u)) {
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
    t64_pwd0_restore();
    return all_control_ok;
}

int main(void)
{
    t64_crash_recovery_install();
    t64_status_init("pi_dom1_soak_probe", T64_BUILD_SHA);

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

    bool soak_ok = run_soak(payload_cart_base);
    bool pass = soak_ok && (dom1_bad == 0);
    debugf("T64BENCH,PI_SWEEP_DONE,pass=%u,dom1_bad=%u\n", pass ? 1u : 0u, (unsigned)dom1_bad);
    return pass ? 0 : 1;
}
