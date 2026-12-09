/*
 * PI DOM1 timing sweep probe ROM.
 *
 * Measures PI DMA transfer rates and bit-exactness across different DOM1
 * configurations (LAT, PWD, PGS, RLS) against a 4 MiB PRNG payload stored in DFS.
 *
 * CONTRACT:
 * 1. main() first line t64_crash_recovery_install();
 * 2. Link crash_recovery.o + sc64aux.o; -fno-fast-math; savetype sram256k.
 * 3. Config sets: A, B, C via -DT64_PI_SWEEP_SET=A|B|C.
 * 4. 8 passes x 64 chunks (512 DMAs per config).
 * 5. Restore (5,5,15,1) and read back after each config.
 * 6. NO USB/debugf or SC64 register access while non-control timing is active.
 * 7. Lines: PI_SWEEP_META, PI_SWEEP, PI_SWEEP_DONE.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <inttypes.h>

#include <libdragon.h>
#include <malloc.h>

#include "../crash_recovery.h"
#include "../common/t64_status.h"

#define TPS 46875000u
#define TIMEOUT_TICKS (2u * TPS)

/* PI hardware registers */
#define PI_REG_DRAM   (*(volatile uint32_t *)0xA4600000u)
#define PI_REG_CART   (*(volatile uint32_t *)0xA4600004u)
#define PI_REG_RD_LEN (*(volatile uint32_t *)0xA4600008u)
#define PI_REG_WR_LEN (*(volatile uint32_t *)0xA460000Cu)
#define PI_REG_STATUS (*(volatile uint32_t *)0xA4600010u)
#define PIR_LAT       (*(volatile uint32_t *)0xA4600014u)
#define PIR_PWD       (*(volatile uint32_t *)0xA4600018u)
#define PIR_PGS       (*(volatile uint32_t *)0xA460001Cu)
#define PIR_RLS       (*(volatile uint32_t *)0xA4600020u)

#define N64_PI_RESET    0x00000001u
#define N64_PI_CLR_INTR 0x00000002u

#define CHUNKS_PER_PASS 64u
#define CHUNK_BYTES     65536u
#define CHUNK_WORDS     16384u
#define PASSES_COUNT    8u
#define TOTAL_DMAS      (PASSES_COUNT * CHUNKS_PER_PASS) /* 512 */
#define TOTAL_BYTES     (TOTAL_DMAS * CHUNK_BYTES)       /* 33554432 */

#define PAYLOAD_SEED_BASE 0x9E3779B9u

#ifndef T64_ROM_BUILD_ID
#define T64_ROM_BUILD_ID "pi-timing-sweep-v1"
#endif

/* Set definitions */
#define SET_A 1
#define SET_B 2
#define SET_C 3
#define SET_D 4
#define SET_E 5
#define SET_F 6

#define A SET_A
#define B SET_B
#define C SET_C
#define D SET_D
#define E SET_E
#define F SET_F

#ifndef T64_PI_SWEEP_SET
#define T64_PI_SWEEP_SET SET_A
#endif

typedef struct {
    uint32_t lat;
    uint32_t pwd;
    uint32_t pgs;
    uint32_t rls;
    bool is_control;
} sweep_config_t;

#if T64_PI_SWEEP_SET == SET_A
static const char *g_sweep_set_name = "A";
static const sweep_config_t g_configs[] = {
    {5, 5, 15, 1, true},
    {5, 4, 15, 1, false},
    {5, 5, 15, 1, true},
};
#elif T64_PI_SWEEP_SET == SET_B
static const char *g_sweep_set_name = "B";
static const sweep_config_t g_configs[] = {
    {5, 5, 15, 1, true},
    {5, 4, 15, 1, false},
    {5, 3, 15, 1, false},
    {5, 5, 15, 1, true},
};
#elif T64_PI_SWEEP_SET == SET_C
static const char *g_sweep_set_name = "C";
static const sweep_config_t g_configs[] = {
    {5, 5, 15, 1, true},
    {5, 3, 15, 1, false},
    {5, 2, 15, 1, false},
    {5, 1, 15, 1, false},
    {5, 5, 15, 0, false},
    {2, 3, 15, 1, false},
    {5, 5, 15, 1, true},
};
#elif T64_PI_SWEEP_SET == SET_D
/* 6-cycle words without the PWD3 pulse: PWD4 + RLS0 (C showed RLS0 clean, PWD3 errors with no SC64 FIFO flag). */
static const char *g_sweep_set_name = "D";
static const sweep_config_t g_configs[] = {
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 4, 15, 1, false},
    {2, 4, 15, 0, false},
    {5, 5, 15, 0, false},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
};
#elif T64_PI_SWEEP_SET == SET_E
/* Soak of the 19.46 MB/s candidate (5,4,15,0): control first, then 16 x (candidate, control) = 512 MiB at the candidate. */
static const char *g_sweep_set_name = "E";
static const sweep_config_t g_configs[] = {
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
    {5, 4, 15, 0, false},
    {5, 5, 15, 1, true},
};
#elif T64_PI_SWEEP_SET == SET_F
/* Finer grid around the clean best (5,3,15,0): LAT down, PGS down, RLS0 vs 1.
 * PWD2 was all-bad at LAT5 in C and at LAT5/RLS0 later; retry it with LAT 7/9
 * in case the data phase, not the pulse, is the limit. */
static const char *g_sweep_set_name = "F";
static const sweep_config_t g_configs[] = {
    {5, 5, 15, 1, true},
    {5, 3, 15, 0, false},
    {4, 3, 15, 0, false},
    {3, 3, 15, 0, false},
    {5, 3, 14, 0, false},
    {5, 3, 15, 1, false},
    {5, 2, 15, 1, false},
    {5, 2, 15, 0, false},
    {7, 2, 15, 0, false},
    {9, 2, 15, 0, false},
    {5, 3, 15, 0, false},
    {5, 5, 15, 1, true},
};
#else
#error "Unknown T64_PI_SWEEP_SET: must be A, B, C, D, E or F"
#endif

#define NUM_CONFIGS (sizeof(g_configs) / sizeof(g_configs[0]))

static uint32_t dom1_bad = 0;
static uint32_t *dst_buf = NULL;
static uint32_t *expected_buf = NULL;
static uint32_t dma_ticks[TOTAL_DMAS];

static inline uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void sort_u32(uint32_t *arr, uint32_t n)
{
    for (uint32_t i = 1; i < n; i++) {
        uint32_t key = arr[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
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
    return (PIR_LAT == lat && PIR_PWD == pwd && PIR_PGS == pgs && PIR_RLS == rls);
}

static inline void dom1_restore_control(void)
{
    dom1_set(5u, 5u, 15u, 1u);
    if (!dom1_check(5u, 5u, 15u, 1u)) {
        dom1_bad++;
    }
}

static void regenerate_chunk_expected(uint32_t c, uint32_t *out)
{
    uint32_t state = PAYLOAD_SEED_BASE * (c + 1u);
    for (uint32_t w = 0; w < CHUNK_WORDS; w++) {
        out[w] = xorshift32(&state);
    }
}

static bool run_sweep(uint32_t payload_cart_base)
{
    bool all_control_ok = true;

    /* Ensure initial DOM1 is control */
    dom1_set(5u, 5u, 15u, 1u);
    if (!dom1_check(5u, 5u, 15u, 1u)) {
        dom1_bad++;
    }

    /* Print META under control timing */
    debugf("T64BENCH,PI_SWEEP_META,rom_build_id=%s,set=%s,configs=%u,chunks=%u,chunk_bytes=%u,passes=%u,payload_seed=0x%08X\n",
           T64_ROM_BUILD_ID, g_sweep_set_name, (unsigned)NUM_CONFIGS,
           (unsigned)CHUNKS_PER_PASS, (unsigned)CHUNK_BYTES, (unsigned)PASSES_COUNT,
           (unsigned)PAYLOAD_SEED_BASE);

    for (uint32_t cfg_idx = 0; cfg_idx < NUM_CONFIGS; cfg_idx++) {
        const sweep_config_t cfg = g_configs[cfg_idx];

        /* 1. Set DOM1 registers */
        dom1_set(cfg.lat, cfg.pwd, cfg.pgs, cfg.rls);
        uint32_t readback_ok = dom1_check(cfg.lat, cfg.pwd, cfg.pgs, cfg.rls) ? 1u : 0u;

        uint32_t timeouts = 0;
        uint64_t ticks_total = 0;
        uint32_t bad_words = 0;
        uint32_t bad_chunks = 0;
        int32_t first_bad_chunk = -1;
        int32_t first_bad_word = -1;
        uint32_t bad_bits_or = 0;
        uint32_t shift_like = 0;
        uint32_t bad_even = 0;
        uint32_t bad_odd = 0;
        uint32_t stride2_like = 0;
        uint32_t got_zero = 0;
        uint32_t got_ffff = 0;
        uint32_t bad_samples = 0;
        uint32_t bad_sample[8][5];

        uint32_t dma_idx = 0;

        /* 2. 8 passes x 64 chunks */
        for (uint32_t pass = 0; pass < PASSES_COUNT; pass++) {
            for (uint32_t c = 0; c < CHUNKS_PER_PASS; c++) {
                uint32_t cart_addr = payload_cart_base + c * CHUNK_BYTES;

                /* Invalidate cached 64 KiB destination */
                data_cache_hit_invalidate(dst_buf, CHUNK_BYTES);

                /* Raw PI DMA with interrupts disabled */
                disable_interrupts();

                /* Wait for any prior PI busy to clear */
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
                PI_REG_WR_LEN = CHUNK_BYTES - 1u;

                bool dma_timed_out = false;
                while (PI_REG_STATUS & 3u) {
                    if ((uint32_t)(TICKS_READ() - t_start) > TIMEOUT_TICKS) {
                        dma_timed_out = true;
                        PI_REG_STATUS = N64_PI_RESET | N64_PI_CLR_INTR;
                        break;
                    }
                }
                uint32_t t_end = TICKS_READ();
                enable_interrupts();

                uint32_t dt = t_end - t_start;
                dma_ticks[dma_idx++] = dt;
                ticks_total += dt;

                if (dma_timed_out) {
                    timeouts++;
                }

                /* Compare destination words with expectation */
                regenerate_chunk_expected(c, expected_buf);

                bool chunk_has_bad = false;
                for (uint32_t w = 0; w < CHUNK_WORDS; w++) {
                    uint32_t got = dst_buf[w];
                    uint32_t exp = expected_buf[w];
                    if (got != exp) {
                        bad_words++;
                        chunk_has_bad = true;
                        bad_bits_or |= (got ^ exp);
                        if (first_bad_chunk < 0) {
                            first_bad_chunk = (int32_t)c;
                            first_bad_word = (int32_t)w;
                        }
                        if ((w > 0 && got == expected_buf[w - 1]) ||
                            (w + 1 < CHUNK_WORDS && got == expected_buf[w + 1])) {
                            shift_like++;
                        }
                        if (w & 1u) {
                            bad_odd++;
                        } else {
                            bad_even++;
                        }
                        if ((w > 1 && got == expected_buf[w - 2]) ||
                            (w + 2 < CHUNK_WORDS && got == expected_buf[w + 2])) {
                            stride2_like++;
                        }
                        if (got == 0) {
                            got_zero++;
                        }
                        if (got == 0xFFFFFFFFu) {
                            got_ffff++;
                        }
                        if (bad_samples < 8) {
                            bad_sample[bad_samples][0] = (uint32_t)cfg_idx;
                            bad_sample[bad_samples][1] = c;
                            bad_sample[bad_samples][2] = w;
                            bad_sample[bad_samples][3] = got;
                            bad_sample[bad_samples][4] = exp;
                            bad_samples++;
                        }
                    }
                }
                if (chunk_has_bad) {
                    bad_chunks++;
                }
            }
        }

        /* 3. ALWAYS restore DOM1 to control (5,5,15,1) before any print or access */
        dom1_restore_control();

        for (uint32_t s_i = 0; s_i < bad_samples; s_i++) {
            debugf("T64BENCH,PI_SWEEP_BAD,cfg=%u,chunk=%u,w=%u,got=0x%08X,exp=0x%08X\n",
                   (unsigned)bad_sample[s_i][0], (unsigned)bad_sample[s_i][1],
                   (unsigned)bad_sample[s_i][2], (unsigned)bad_sample[s_i][3],
                   (unsigned)bad_sample[s_i][4]);
        }

        /* Compute timing percentiles */
        sort_u32(dma_ticks, TOTAL_DMAS);
        uint32_t ticks_min = dma_ticks[0];
        uint32_t ticks_med = dma_ticks[TOTAL_DMAS / 2];
        uint32_t ticks_max = dma_ticks[TOTAL_DMAS - 1];

        /* Print per-config result line under control timing */
        debugf("T64BENCH,PI_SWEEP,cfg=%u,lat=%u,pwd=%u,pgs=%u,rls=%u"
               ",readback_ok=%u,dmas=%u,timeouts=%u,ticks_total=%llu"
               ",ticks_min=%lu,ticks_med=%lu,ticks_max=%lu,bytes=%u"
               ",bad_words=%u,bad_chunks=%u,first_bad_chunk=%d,first_bad_word=%d"
               ",bad_bits_or=0x%08X,shift_like=%u"
               ",bad_even=%u,bad_odd=%u,stride2=%u,zero=%u,ffff=%u\n",
               (unsigned)cfg_idx, (unsigned)cfg.lat, (unsigned)cfg.pwd, (unsigned)cfg.pgs, (unsigned)cfg.rls,
               (unsigned)readback_ok, (unsigned)TOTAL_DMAS, (unsigned)timeouts, (unsigned long long)ticks_total,
               (unsigned long)ticks_min, (unsigned long)ticks_med, (unsigned long)ticks_max, (unsigned)TOTAL_BYTES,
               (unsigned)bad_words, (unsigned)bad_chunks, (int)first_bad_chunk, (int)first_bad_word,
               (unsigned)bad_bits_or, (unsigned)shift_like,
               (unsigned)bad_even, (unsigned)bad_odd, (unsigned)stride2_like,
               (unsigned)got_zero, (unsigned)got_ffff);

        /* Check control config pass status */
        if (cfg.is_control) {
            if (bad_words != 0 || timeouts != 0 || readback_ok != 1u) {
                all_control_ok = false;
            }
        }
    }

    return all_control_ok;
}

int main(void)
{
    /* Requirement 1: main() first line t64_crash_recovery_install() */
    t64_crash_recovery_install();
    t64_status_init("pi_timing_sweep_probe", T64_BUILD_SHA);

    if (!debug_init_usblog()) {
        return 1;
    }

    /* Initialize DFS */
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

    /* Allocate 64-byte aligned buffers */
    dst_buf = memalign(64, CHUNK_BYTES);
    expected_buf = memalign(64, CHUNK_BYTES);
    if (!dst_buf || !expected_buf) {
        debugf("ERROR,buffer_alloc_failed\n");
        debugf("T64BENCH,PI_SWEEP_DONE,pass=0,dom1_bad=0\n");
        return 1;
    }

    bool sweep_ok = run_sweep(payload_cart_base);

    /* Final line: pass = every control config has 0 bad words, 0 timeouts and readback_ok, and dom1_bad == 0 */
    bool pass = sweep_ok && (dom1_bad == 0);
    debugf("T64BENCH,PI_SWEEP_DONE,pass=%u,dom1_bad=%u\n", pass ? 1u : 0u, (unsigned)dom1_bad);

    return pass ? 0 : 1;
}
