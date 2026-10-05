#ifndef T64_RDRAM_TUNING_H
#define T64_RDRAM_TUNING_H

/*
 * Dormant RI/RDRAM timing-characterization scaffolding.
 *
 * This module is deliberately NOT wired into the ROM build or execution path.
 * Register writes are additionally compiled out unless
 * T64_RDRAM_TUNING_ALLOW_WRITES=1 is defined explicitly.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef T64_RDRAM_TUNING_ALLOW_WRITES
#define T64_RDRAM_TUNING_ALLOW_WRITES 0
#endif
#ifndef T64_RDRAM_TUNING_ALLOW_ERROR_CLEAR
#define T64_RDRAM_TUNING_ALLOW_ERROR_CLEAR 0
#endif

#define T64_RI_MODE_ADDR         UINT32_C(0xA4700000)
#define T64_RI_CONFIG_ADDR       UINT32_C(0xA4700004)
#define T64_RI_CURRENT_LOAD_ADDR UINT32_C(0xA4700008)
#define T64_RI_SELECT_ADDR       UINT32_C(0xA470000C)
#define T64_RI_REFRESH_ADDR      UINT32_C(0xA4700010)
#define T64_RI_LATENCY_ADDR      UINT32_C(0xA4700014)
#define T64_RI_RERROR_ADDR       UINT32_C(0xA4700018)
#define T64_RI_WERROR_ADDR       UINT32_C(0xA470001C)

#define T64_RDRAM_CONFIG_ADDR       UINT32_C(0xA3F00000)
#define T64_RDRAM_DEVICE_ID_ADDR    UINT32_C(0xA3F00004)
#define T64_RDRAM_DELAY_ADDR        UINT32_C(0xA3F00008)
#define T64_RDRAM_MODE_ADDR         UINT32_C(0xA3F0000C)
#define T64_RDRAM_REF_INTERVAL_ADDR UINT32_C(0xA3F00010)
#define T64_RDRAM_REF_ROW_ADDR      UINT32_C(0xA3F00014)
#define T64_RDRAM_RAS_INTERVAL_ADDR UINT32_C(0xA3F00018)
#define T64_RDRAM_MIN_INTERVAL_ADDR UINT32_C(0xA3F0001C)
#define T64_RDRAM_ADDR_SELECT_ADDR  UINT32_C(0xA3F00020)
#define T64_RDRAM_DEVICE_MANUF_ADDR UINT32_C(0xA3F00024)

/* RDRAM register writes with physical bit 19 set are broadcast. */
#define T64_RDRAM_BROADCAST_BASE UINT32_C(0xA3F80000)

typedef enum {
    T64_TUNE_RISK_LOW = 0,
    T64_TUNE_RISK_MEDIUM,
    T64_TUNE_RISK_HIGH,
    T64_TUNE_RISK_BOOT_CRITICAL,
} t64_tune_risk_t;

typedef enum {
    T64_TUNE_TARGET_RI = 0,
    T64_TUNE_TARGET_RDRAM,
} t64_tune_target_t;

typedef enum {
    T64_TUNE_PARAM_RI_LATENCY = 0,
    T64_TUNE_PARAM_RI_SELECT_LO,
    T64_TUNE_PARAM_RI_SELECT_HI,
    T64_TUNE_PARAM_RI_REFRESH_CLEAN_DELAY,
    T64_TUNE_PARAM_RI_REFRESH_DIRTY_DELAY,
    T64_TUNE_PARAM_RI_REFRESH_BANK,
    T64_TUNE_PARAM_RI_REFRESH_ENABLE,
    T64_TUNE_PARAM_RI_REFRESH_OPTIMIZE,
    T64_TUNE_PARAM_RI_CONFIG_CURRENT,
    T64_TUNE_PARAM_RI_CONFIG_CURRENT_ENABLE,
    T64_TUNE_PARAM_RI_MODE_OPERATING,
    T64_TUNE_PARAM_RI_MODE_STOP_TX,
    T64_TUNE_PARAM_RI_MODE_STOP_RX,
    T64_TUNE_PARAM_RDRAM_DELAY_RAW,
    T64_TUNE_PARAM_RDRAM_MODE_RAW,
    T64_TUNE_PARAM_RDRAM_REF_INTERVAL_RAW,
    T64_TUNE_PARAM_RDRAM_RAS_INTERVAL_RAW,
    T64_TUNE_PARAM_RDRAM_MIN_INTERVAL_RAW,
    T64_TUNE_PARAM_RDRAM_ADDR_SELECT_RAW,
    T64_TUNE_PARAM_COUNT,
} t64_tune_param_id_t;

enum {
    T64_TUNE_F_FIELD_SWEEP = 1u << 0,
    T64_TUNE_F_RAW_ONLY = 1u << 1,
    T64_TUNE_F_ELECTRICAL = 1u << 2,
    T64_TUNE_F_REFRESH = 1u << 3,
    T64_TUNE_F_MAPPING = 1u << 4,
    T64_TUNE_F_REQUIRES_RESET_RECOVERY = 1u << 5,
};

typedef struct {
    t64_tune_param_id_t id;
    const char *name;
    t64_tune_target_t target;
    uint32_t address;
    uint32_t mask;
    uint8_t shift;
    uint32_t min_value;
    uint32_t max_value;
    uint32_t flags;
    t64_tune_risk_t risk;
} t64_tune_param_t;

typedef struct {
    uint32_t mode;
    uint32_t config;
    uint32_t current_load;
    uint32_t select;
    uint32_t refresh;
    uint32_t latency;
    uint32_t rerror;
    uint32_t werror;
} t64_ri_snapshot_t;

typedef struct {
    uint32_t config;
    uint32_t device_id;
    uint32_t delay;
    uint32_t mode;
    uint32_t ref_interval;
    uint32_t ref_row;
    uint32_t ras_interval;
    uint32_t min_interval;
    uint32_t addr_select;
    uint32_t device_manuf;
} t64_rdram_reg_snapshot_t;

typedef struct {
    t64_ri_snapshot_t ri;
    /*
     * Raw selector-zero view. Post-IPL3 device IDs can remap devices away
     * from selector zero, so use t64_rdram_discover_devices() for the
     * authoritative per-device inventory.
     */
    t64_rdram_reg_snapshot_t rdram_direct;
} t64_rdram_tuning_snapshot_t;

enum {
    /* Retail (post-version-1) hardware exposes five chip-select bits. */
    T64_RDRAM_SELECTOR_COUNT = 32,
    T64_RDRAM_MAX_DEVICES = 8,
};

typedef struct {
    uint16_t selector;
    uint16_t reserved;
    uint32_t register_base;
    t64_rdram_reg_snapshot_t regs;
} t64_rdram_device_snapshot_t;

/*
 * Read-only post-IPL3 device discovery. On normal retail hardware, the five
 * RDRAM chip-select bits occupy physical address bits 11..15; bit 10 is the
 * extra S bit used by 9-Mbit development RDRAM. Reads require MI RDRAM-register
 * mode, which this helper enables only for the discovery window and then clears.
 * Version-1 RCP addressing is intentionally not guessed here.
 */
size_t t64_rdram_discover_devices(t64_rdram_device_snapshot_t *out,
    size_t out_count);

typedef enum {
    T64_RDRAM_PATTERN_ZERO = 0,
    T64_RDRAM_PATTERN_ONES,
    T64_RDRAM_PATTERN_AA55,
    T64_RDRAM_PATTERN_55AA,
    T64_RDRAM_PATTERN_ADDRESS,
    T64_RDRAM_PATTERN_ADDRESS_INVERTED,
    T64_RDRAM_PATTERN_WALKING_ONE,
    T64_RDRAM_PATTERN_PRNG,
    T64_RDRAM_PATTERN_COUNT,
} t64_rdram_pattern_t;

typedef struct {
    bool passed;
    size_t words_checked;
    size_t first_bad_word;
    uint32_t expected;
    uint32_t actual;
    uint32_t crc32;
} t64_rdram_check_result_t;

typedef struct {
    uint32_t register_value;
    uint32_t field_value;
} t64_tune_candidate_t;

typedef bool (*t64_tune_probe_fn)(void *opaque, t64_rdram_check_result_t *result);

typedef struct {
    size_t candidates_attempted;
    size_t candidates_passed;
    size_t first_failed_candidate;
    bool baseline_restored;
    t64_rdram_check_result_t last_probe;
} t64_tune_sweep_result_t;

const t64_tune_param_t *t64_rdram_tune_params(size_t *count);
const t64_tune_param_t *t64_rdram_tune_param(t64_tune_param_id_t id);

void t64_rdram_capture_snapshot(t64_rdram_tuning_snapshot_t *out);
uint32_t t64_rdram_field_value(const t64_tune_param_t *param, uint32_t reg_value);

/*
 * Build monotonically stepped candidates from the captured baseline.
 * direction must be +1 or -1. This does not touch hardware.
 */
size_t t64_rdram_build_field_sweep(const t64_tune_param_t *param,
    uint32_t baseline_register, int direction, uint32_t max_steps,
    t64_tune_candidate_t *out, size_t out_count);

/*
 * Hardware-write helpers. With the default build configuration they always
 * return false and perform no MMIO writes.
 */
bool t64_rdram_apply_candidate(const t64_tune_param_t *param,
    const t64_tune_candidate_t *candidate);
bool t64_rdram_restore_register(const t64_tune_param_t *param,
    uint32_t baseline_register);

/* RI_RERROR: bit 0 NACK, bit 1 ACK error. Writing RI_WERROR clears both. */
uint32_t t64_rdram_ri_error_status(void);
bool t64_rdram_ri_clear_errors(void);

/*
 * Generic dormant sweep runner. It restores the baseline after every probe.
 * It cannot write anything unless T64_RDRAM_TUNING_ALLOW_WRITES=1.
 */
bool t64_rdram_run_field_sweep(const t64_tune_param_t *param,
    uint32_t baseline_register, const t64_tune_candidate_t *candidates,
    size_t candidate_count, t64_tune_probe_fn probe, void *opaque,
    t64_tune_sweep_result_t *result);

uint32_t t64_rdram_pattern_word(t64_rdram_pattern_t pattern,
    size_t word_index, uint32_t seed);
void t64_rdram_fill_pattern(volatile uint32_t *base, size_t word_count,
    t64_rdram_pattern_t pattern, uint32_t seed);
t64_rdram_check_result_t t64_rdram_check_pattern(
    const volatile uint32_t *base, size_t word_count,
    t64_rdram_pattern_t pattern, uint32_t seed);

/*
 * Generate deterministic access offsets for later contention tests.
 * Offsets are byte offsets within region_bytes and are always 4-byte aligned.
 */
typedef enum {
    T64_RDRAM_ACCESS_SEQUENTIAL = 0,
    T64_RDRAM_ACCESS_REVERSE,
    T64_RDRAM_ACCESS_STRIDE_64,
    T64_RDRAM_ACCESS_STRIDE_4096,
    T64_RDRAM_ACCESS_PRNG,
} t64_rdram_access_pattern_t;

size_t t64_rdram_build_access_offsets(t64_rdram_access_pattern_t pattern,
    uint32_t region_bytes, uint32_t seed, uint32_t *out, size_t out_count);

#endif
