/*
 * sc64_sd_engram.h - SummerCart64 MicroSD Engram Retrieval & Prefetch Harness
 *
 * Part of Tensor64 (T64-Engram-SD Architecture).
 *
 * Provides high-throughput, non-blocking factual knowledge engram retrieval
 * directly from MicroSD over the SC64 SD controller into Cartridge SDRAM
 * and N64 RDRAM, hiding retrieval latency behind early neural layer compute.
 */
#ifndef T64_SC64_SD_ENGRAM_H
#define T64_SC64_SD_ENGRAM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Default Cartridge SDRAM Staging Buffer:
 * Located in the top 1 MiB of Cartridge SDRAM (64 MiB chip limit = 0x14000000).
 * 0x13F00000 (cartridge bus space) == 0x03F00000 (internal SDRAM space).
 * Dedicated 64 KiB buffer isolated from model weight streaming arenas.
 */
#define SC64_SD_ENGRAM_SDRAM_STAGING     0x13F00000u
#define SC64_SD_ENGRAM_STAGING_INTERNAL  0x03F00000u
#define SC64_SD_ENGRAM_STAGING_SIZE      0x00010000u /* 64 KiB */

#define SC64_SD_SECTOR_SIZE              512u
#define SC64_SD_ENTRY_SIZE_128           128u
#define SC64_SD_ENTRY_SIZE_512           512u
#define SC64_SD_ENGRAM_DEFAULT_TIMEOUT_CYCLES 1000000u

#define SC64_SD_FLAG_VALID               0x0001u
#define SC64_SD_FLAG_ORDER2              0x0002u
#define SC64_SD_FLAG_ORDER3              0x0004
#define SC64_SD_FLAG_FROZEN              0x0008u

/*
 * 128-byte engram slot (4 entries per 512-byte LBA sector).
 * Designed for 16-byte vector alignment and O(1) direct addressing.
 */
typedef struct __attribute__((packed, aligned(16))) {
    uint16_t fingerprint;      /* 16-bit hash fingerprint for collision rejection */
    uint16_t scale;            /* Learned scale factor (IEEE-754 FP16, big-endian) */
    uint32_t token_key;        /* Packed (token_prev << 16) | token_curr */
    uint16_t d_engram;         /* Active vector dimension (e.g. 64) */
    uint16_t flags;            /* Validity and order flags (SC64_SD_FLAG_*) */
    uint32_t reserved;         /* Alignment padding (must be 0) */
    int8_t   vector[112];      /* INT8 factual representation (16-byte aligned at offset 16) */
} t64_engram_entry_128_t;

/*
 * Configuration structure for the SD Engram driver.
 */
typedef struct {
    uint32_t start_lba;           /* Base LBA sector of the engram bank (e.g. 2048 or 0) */
    uint32_t total_sectors;       /* Total sectors in the engram bank (e.g. 1048576 for 512 MB) */
    uint32_t entry_size;          /* 128 or 512 bytes (default: 128) */
    uint32_t d_engram;            /* Vector dimension (default: 64) */
    uint32_t sdram_staging_addr;  /* Cartridge SDRAM staging buffer (default: 0x13F00000) */
    bool     use_direct_mmio;     /* True = direct SC64 registers, False = libcart fallback */
} t64_sd_engram_config_t;

/*
 * Telemetry and latency statistics.
 */
typedef struct {
    uint32_t total_prefetches;        /* Number of prefetch commands dispatched */
    uint32_t poll_ready_checks;       /* Total poll checks issued */
    uint32_t immediate_ready_count;   /* Number of times retrieval was ready on first poll (0 wait) */
    uint64_t total_wait_cycles;       /* Total CP0 cycles spent waiting for SD completion */
    uint32_t empty_slot_misses;       /* Entries rejected because the valid flag is clear */
    uint32_t collision_rejections;    /* Valid entries rejected by fingerprint/key mismatch */
    uint32_t valid_retrievals;        /* Number of verified engram hits */
    uint32_t hardware_errors;         /* Number of SDIO timeout / CRC errors */
    uint32_t last_dispatch_lba;       /* LBA of most recent prefetch */
    uint32_t last_retrieval_cycles;   /* Duration of last retrieval in CP0 cycles */
} t64_sd_engram_stats_t;

/*
 * Core Driver Interface
 */

/**
 * Initialize the SD Engram retrieval engine.
 * Sets up default configuration, verifies SC64 hardware, and prepares staging arena.
 */
int sc64_sd_engram_init(const t64_sd_engram_config_t *config);

/**
 * Shut down the SD Engram driver.
 */
void sc64_sd_engram_deinit(void);

/**
 * Calculate LBA sector and entry index within sector for a token bigram.
 * Returns LBA sector number and writes entry index (0..3) to out_entry_in_sector.
 */
uint32_t sc64_sd_engram_calc_lba(uint32_t token_prev, uint32_t token_curr, uint32_t *out_entry_in_sector);

/**
 * Calculate 16-bit independent verification fingerprint for a token bigram.
 */
uint16_t sc64_sd_engram_calc_fingerprint(uint32_t token_prev, uint32_t token_curr);

/**
 * Non-blocking prefetch dispatch (Issue at Cycle 0 of token step).
 * Initiates the asynchronous SD read into Cartridge SDRAM staging buffer.
 * Returns immediately without waiting (0 wait cycles).
 *
 * @param lba Starting MicroSD LBA sector
 * @param sdram_target_addr Cartridge SDRAM staging address (0x13F00000)
 * @return 0 on successful dispatch, non-zero on immediate hardware error
 */
int sc64_sd_engram_prefetch(uint32_t lba, uint32_t sdram_target_addr);

/**
 * Check if the outstanding prefetch has completed.
 * Non-blocking query of SC64 hardware busy status.
 *
 * @return 1 if completed/idle, 0 if still streaming, negative on error.
 */
int sc64_sd_engram_poll_ready(void);

/**
 * Wait for outstanding prefetch completion with timeout.
 * Called at Layer 3 fusion. Typically completes in 0 spins because
 * SD latency (~300 µs) is much shorter than Layer 0-2 execution (~50-150 ms).
 *
 * @param timeout_cycles Max CP0 ticks to wait; zero selects the finite default
 * @return 0 on success, -1 on timeout, -2 on hardware error.
 */
int sc64_sd_engram_wait_ready(uint32_t timeout_cycles);

/**
 * Transfer retrieved engram data from Cartridge SDRAM staging to N64 RDRAM.
 * Enforces the memory_arbiter.sv safe chunking rule (<= 4 KiB bursts)
 * to avoid starving the FPGA SD RX FIFO.
 *
 * @param rdram_dst Destination pointer in RDRAM (must be 8-byte aligned)
 * @param sdram_src_addr Cartridge SDRAM source address (0x13F00000)
 * @param bytes Number of bytes to transfer (e.g. 512 for sector, or 128 for entry)
 * @return 0 on success, non-zero on DMA failure.
 */
int sc64_sd_engram_dma_to_rdram(void *rdram_dst, uint32_t sdram_src_addr, size_t bytes);

/**
 * Verify key fingerprint and token identity.
 * Rejects hash collisions with 99.998% confidence.
 *
 * @param entry Pointer to retrieved entry in RDRAM
 * @param token_prev Previous token ID
 * @param token_curr Current token ID
 * @return true if authentic match, false if collision / invalid (fallback to g_t = 0).
 */
bool sc64_sd_engram_verify_fingerprint(const t64_engram_entry_128_t *entry, uint32_t token_prev, uint32_t token_curr);

/**
 * Convert IEEE-754 FP16 half-float scale to native single-precision float.
 */
float sc64_sd_engram_scale_to_float(uint16_t fp16_val);

/**
 * Query performance and reliability telemetry.
 */
void sc64_sd_engram_get_stats(t64_sd_engram_stats_t *out_stats);

/**
 * Reset telemetry counters.
 */
void sc64_sd_engram_reset_stats(void);

#ifdef __cplusplus
}
#endif

#endif /* T64_SC64_SD_ENGRAM_H */
