#include "rdram_tuning.h"

#include <limits.h>

#define T64_MMIO32(addr) (*(volatile uint32_t *)(uintptr_t)(addr))
#define T64_MI_MODE_ADDR UINT32_C(0xA4300000)
#define T64_MI_VERSION_ADDR UINT32_C(0xA4300004)
#define T64_MI_CLR_RDRAM UINT32_C(0x1000)
#define T64_MI_SET_RDRAM UINT32_C(0x2000)
#define T64_MI_VERSION_1 UINT32_C(0x01010101)

static const t64_tune_param_t k_params[] = {
    {
        T64_TUNE_PARAM_RI_LATENCY, "ri_latency", T64_TUNE_TARGET_RI,
        T64_RI_LATENCY_ADDR, 0x0000000Fu, 0, 0, 15,
        T64_TUNE_F_FIELD_SWEEP, T64_TUNE_RISK_HIGH,
    },
    {
        T64_TUNE_PARAM_RI_SELECT_LO, "ri_select_low_nibble", T64_TUNE_TARGET_RI,
        T64_RI_SELECT_ADDR, 0x0000000Fu, 0, 0, 15,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RI_SELECT_HI, "ri_select_high_nibble", T64_TUNE_TARGET_RI,
        T64_RI_SELECT_ADDR, 0x000000F0u, 4, 0, 15,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RI_REFRESH_CLEAN_DELAY, "ri_refresh_clean_delay", T64_TUNE_TARGET_RI,
        T64_RI_REFRESH_ADDR, 0x000000FFu, 0, 0, 255,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_REFRESH |
            T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RI_REFRESH_DIRTY_DELAY, "ri_refresh_dirty_delay", T64_TUNE_TARGET_RI,
        T64_RI_REFRESH_ADDR, 0x0000FF00u, 8, 0, 255,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_REFRESH |
            T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RI_REFRESH_BANK, "ri_refresh_bank", T64_TUNE_TARGET_RI,
        T64_RI_REFRESH_ADDR, 0x00010000u, 16, 0, 1,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_REFRESH |
            T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RI_REFRESH_ENABLE, "ri_refresh_enable", T64_TUNE_TARGET_RI,
        T64_RI_REFRESH_ADDR, 0x00020000u, 17, 0, 1,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_REFRESH |
            T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RI_REFRESH_OPTIMIZE, "ri_refresh_optimize", T64_TUNE_TARGET_RI,
        T64_RI_REFRESH_ADDR, 0x00040000u, 18, 0, 1,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_REFRESH |
            T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_HIGH,
    },
    {
        T64_TUNE_PARAM_RI_CONFIG_CURRENT, "ri_current_control_input", T64_TUNE_TARGET_RI,
        T64_RI_CONFIG_ADDR, 0x0000003Fu, 0, 0, 63,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_ELECTRICAL |
            T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RI_CONFIG_CURRENT_ENABLE, "ri_current_control_enable", T64_TUNE_TARGET_RI,
        T64_RI_CONFIG_ADDR, 0x00000040u, 6, 0, 1,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_ELECTRICAL |
            T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RI_MODE_OPERATING, "ri_operating_mode", T64_TUNE_TARGET_RI,
        T64_RI_MODE_ADDR, 0x00000003u, 0, 0, 3,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RI_MODE_STOP_TX, "ri_stop_transmit", T64_TUNE_TARGET_RI,
        T64_RI_MODE_ADDR, 0x00000004u, 2, 0, 1,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RI_MODE_STOP_RX, "ri_stop_receive", T64_TUNE_TARGET_RI,
        T64_RI_MODE_ADDR, 0x00000008u, 3, 0, 1,
        T64_TUNE_F_FIELD_SWEEP | T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RDRAM_DELAY_RAW, "rdram_delay_raw", T64_TUNE_TARGET_RDRAM,
        T64_RDRAM_DELAY_ADDR, UINT32_MAX, 0, 0, UINT32_MAX,
        T64_TUNE_F_RAW_ONLY | T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RDRAM_MODE_RAW, "rdram_mode_raw", T64_TUNE_TARGET_RDRAM,
        T64_RDRAM_MODE_ADDR, UINT32_MAX, 0, 0, UINT32_MAX,
        T64_TUNE_F_RAW_ONLY | T64_TUNE_F_ELECTRICAL |
            T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RDRAM_REF_INTERVAL_RAW, "rdram_ref_interval_raw", T64_TUNE_TARGET_RDRAM,
        T64_RDRAM_REF_INTERVAL_ADDR, UINT32_MAX, 0, 0, UINT32_MAX,
        T64_TUNE_F_RAW_ONLY | T64_TUNE_F_REFRESH |
            T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RDRAM_RAS_INTERVAL_RAW, "rdram_ras_interval_raw", T64_TUNE_TARGET_RDRAM,
        T64_RDRAM_RAS_INTERVAL_ADDR, UINT32_MAX, 0, 0, UINT32_MAX,
        T64_TUNE_F_RAW_ONLY | T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RDRAM_MIN_INTERVAL_RAW, "rdram_min_interval_raw", T64_TUNE_TARGET_RDRAM,
        T64_RDRAM_MIN_INTERVAL_ADDR, UINT32_MAX, 0, 0, UINT32_MAX,
        T64_TUNE_F_RAW_ONLY | T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
    {
        T64_TUNE_PARAM_RDRAM_ADDR_SELECT_RAW, "rdram_addr_select_raw", T64_TUNE_TARGET_RDRAM,
        T64_RDRAM_ADDR_SELECT_ADDR, UINT32_MAX, 0, 0, UINT32_MAX,
        T64_TUNE_F_RAW_ONLY | T64_TUNE_F_MAPPING |
            T64_TUNE_F_REQUIRES_RESET_RECOVERY,
        T64_TUNE_RISK_BOOT_CRITICAL,
    },
};

static uint32_t mmio_read(uint32_t address)
{
    return T64_MMIO32(address);
}

#if T64_RDRAM_TUNING_ALLOW_WRITES
static void mmio_write_masked(uint32_t address, uint32_t mask, uint32_t value)
{
    uint32_t old_value = T64_MMIO32(address);
    T64_MMIO32(address) = (old_value & ~mask) | (value & mask);
}
#endif

const t64_tune_param_t *t64_rdram_tune_params(size_t *count)
{
    if (count)
        *count = sizeof(k_params) / sizeof(k_params[0]);
    return k_params;
}

const t64_tune_param_t *t64_rdram_tune_param(t64_tune_param_id_t id)
{
    size_t count = sizeof(k_params) / sizeof(k_params[0]);
    for (size_t i = 0; i < count; ++i) {
        if (k_params[i].id == id)
            return &k_params[i];
    }
    return NULL;
}

static void capture_rdram_regs(uint32_t base,
    t64_rdram_reg_snapshot_t *out)
{
    out->config = mmio_read(base + 0x00u);
    out->device_id = mmio_read(base + 0x04u);
    out->delay = mmio_read(base + 0x08u);
    out->mode = mmio_read(base + 0x0Cu);
    out->ref_interval = mmio_read(base + 0x10u);
    out->ref_row = mmio_read(base + 0x14u);
    out->ras_interval = mmio_read(base + 0x18u);
    out->min_interval = mmio_read(base + 0x1Cu);
    out->addr_select = mmio_read(base + 0x20u);
    out->device_manuf = mmio_read(base + 0x24u);
}

size_t t64_rdram_discover_devices(t64_rdram_device_snapshot_t *out,
    size_t out_count)
{
    if (!out || out_count == 0)
        return 0;

    /*
     * RDRAM register reads are only meaningful while MI RDRAM-register mode
     * is set. Nintendo's command bits are write-one set/clear controls.
     */
    uint32_t mi_version = mmio_read(T64_MI_VERSION_ADDR);
    if (mi_version == T64_MI_VERSION_1)
        return 0;

    T64_MMIO32(T64_MI_MODE_ADDR) = T64_MI_SET_RDRAM;

    size_t found = 0;
    for (uint32_t selector = 0; selector < T64_RDRAM_SELECTOR_COUNT; ++selector) {
        /* Retail layout: ccccc in address bits 15..11, S=0 in bit 10. */
        uint32_t base = T64_RDRAM_CONFIG_ADDR | (selector << 11);
        uint32_t config = mmio_read(base);

        /*
         * IPL3 expects (CONFIG & 0xf0ff0000) == 0xb0190000. Use that as a
         * strong presence test rather than accepting arbitrary nonzero bus
         * values.
         */
        if ((config & UINT32_C(0xF0FF0000)) != UINT32_C(0xB0190000))
            continue;

        if (found >= out_count)
            break;

        out[found].selector = (uint16_t)selector;
        out[found].reserved = 0;
        out[found].register_base = base;
        capture_rdram_regs(base, &out[found].regs);
        ++found;
    }

    T64_MMIO32(T64_MI_MODE_ADDR) = T64_MI_CLR_RDRAM;
    return found;
}

void t64_rdram_capture_snapshot(t64_rdram_tuning_snapshot_t *out)
{
    if (!out)
        return;

    out->ri.mode = mmio_read(T64_RI_MODE_ADDR);
    out->ri.config = mmio_read(T64_RI_CONFIG_ADDR);
    /* RI_CURRENT_LOAD and RI_WERROR are write-only in Nintendo's header. */
    out->ri.current_load = UINT32_MAX;
    out->ri.select = mmio_read(T64_RI_SELECT_ADDR);
    out->ri.refresh = mmio_read(T64_RI_REFRESH_ADDR);
    out->ri.latency = mmio_read(T64_RI_LATENCY_ADDR);
    out->ri.rerror = mmio_read(T64_RI_RERROR_ADDR);
    out->ri.werror = UINT32_MAX;

    capture_rdram_regs(T64_RDRAM_CONFIG_ADDR, &out->rdram_direct);
}

uint32_t t64_rdram_field_value(const t64_tune_param_t *param, uint32_t reg_value)
{
    if (!param)
        return 0;
    return (reg_value & param->mask) >> param->shift;
}

size_t t64_rdram_build_field_sweep(const t64_tune_param_t *param,
    uint32_t baseline_register, int direction, uint32_t max_steps,
    t64_tune_candidate_t *out, size_t out_count)
{
    if (!param || !out || out_count == 0 || max_steps == 0)
        return 0;
    if (!(param->flags & T64_TUNE_F_FIELD_SWEEP) ||
        (param->flags & T64_TUNE_F_RAW_ONLY))
        return 0;
    if (direction != -1 && direction != 1)
        return 0;

    uint32_t base = t64_rdram_field_value(param, baseline_register);
    size_t written = 0;

    for (uint32_t step = 1; step <= max_steps && written < out_count; ++step) {
        int64_t next = (int64_t)base + (int64_t)direction * (int64_t)step;
        if (next < (int64_t)param->min_value || next > (int64_t)param->max_value)
            break;

        uint32_t field = (uint32_t)next;
        uint32_t encoded = (field << param->shift) & param->mask;
        out[written].field_value = field;
        out[written].register_value =
            (baseline_register & ~param->mask) | encoded;
        ++written;
    }

    return written;
}

bool t64_rdram_apply_candidate(const t64_tune_param_t *param,
    const t64_tune_candidate_t *candidate)
{
    if (!param || !candidate)
        return false;

#if !T64_RDRAM_TUNING_ALLOW_WRITES
    return false;
#else
    /*
     * Do not make raw RDRAM-device writes through the generic RMW path.
     * RDRAM register addressing is device-selective/broadcast, MODE readback
     * has inverted bits, and RAS timing fields include write-only behavior.
     * Those need a separate, per-device transaction layer before activation.
     */
    if (param->target != T64_TUNE_TARGET_RI ||
        (param->flags & T64_TUNE_F_RAW_ONLY))
        return false;

    uint32_t encoded = (candidate->field_value << param->shift) & param->mask;
    mmio_write_masked(param->address, param->mask, encoded);
    return t64_rdram_field_value(param, mmio_read(param->address)) ==
        candidate->field_value;
#endif
}

bool t64_rdram_restore_register(const t64_tune_param_t *param,
    uint32_t baseline_register)
{
    if (!param)
        return false;

#if !T64_RDRAM_TUNING_ALLOW_WRITES
    (void)baseline_register;
    return false;
#else
    if (param->target != T64_TUNE_TARGET_RI ||
        (param->flags & T64_TUNE_F_RAW_ONLY))
        return false;

    mmio_write_masked(param->address, param->mask, baseline_register);
    return (mmio_read(param->address) & param->mask) ==
        (baseline_register & param->mask);
#endif
}

uint32_t t64_rdram_ri_error_status(void)
{
    return mmio_read(T64_RI_RERROR_ADDR) & 0x3u;
}

bool t64_rdram_ri_clear_errors(void)
{
#if !T64_RDRAM_TUNING_ALLOW_ERROR_CLEAR
    return false;
#else
    /*
     * Physical retail hardware does not clear RI_RERROR when 0x0470001c is
     * written. Ares' RI model matches the observed behavior: 0x04700018 is
     * clear-on-write, while 0x0470001c is bank status. Clear by writing the
     * error register address itself and verify bits 0..1 immediately.
     */
    T64_MMIO32(T64_RI_RERROR_ADDR) = 0u;
    return t64_rdram_ri_error_status() == 0u;
#endif
}

bool t64_rdram_run_field_sweep(const t64_tune_param_t *param,
    uint32_t baseline_register, const t64_tune_candidate_t *candidates,
    size_t candidate_count, t64_tune_probe_fn probe, void *opaque,
    t64_tune_sweep_result_t *result)
{
    if (!param || !candidates || !probe || !result)
        return false;

    result->candidates_attempted = 0;
    result->candidates_passed = 0;
    result->first_failed_candidate = SIZE_MAX;
    result->baseline_restored = false;
    result->last_probe = (t64_rdram_check_result_t){0};

#if !T64_RDRAM_TUNING_ALLOW_WRITES
    (void)baseline_register;
    (void)candidate_count;
    (void)opaque;
    return false;
#else
    for (size_t i = 0; i < candidate_count; ++i) {
        ++result->candidates_attempted;

        if (!t64_rdram_apply_candidate(param, &candidates[i])) {
            result->first_failed_candidate = i;
            result->baseline_restored =
                t64_rdram_restore_register(param, baseline_register);
            return false;
        }

        t64_rdram_check_result_t probe_result = {0};
        bool probe_ok = probe(opaque, &probe_result);
        result->last_probe = probe_result;

        bool restored = t64_rdram_restore_register(param, baseline_register);
        result->baseline_restored = restored;
        if (!restored)
            return false;

        if (!probe_ok || !probe_result.passed) {
            result->first_failed_candidate = i;
            return true;
        }

        ++result->candidates_passed;
    }

    result->baseline_restored = true;
    return true;
#endif
}

static uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    if (x == 0)
        x = 0x6D2B79F5u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

uint32_t t64_rdram_pattern_word(t64_rdram_pattern_t pattern,
    size_t word_index, uint32_t seed)
{
    uint32_t index = (uint32_t)word_index;

    switch (pattern) {
    case T64_RDRAM_PATTERN_ZERO:
        return 0u;
    case T64_RDRAM_PATTERN_ONES:
        return UINT32_MAX;
    case T64_RDRAM_PATTERN_AA55:
        return (word_index & 1u) ? 0x55AA55AAu : 0xAA55AA55u;
    case T64_RDRAM_PATTERN_55AA:
        return (word_index & 1u) ? 0xAA55AA55u : 0x55AA55AAu;
    case T64_RDRAM_PATTERN_ADDRESS:
        return index * 4u;
    case T64_RDRAM_PATTERN_ADDRESS_INVERTED:
        return ~(index * 4u);
    case T64_RDRAM_PATTERN_WALKING_ONE:
        return UINT32_C(1) << (index & 31u);
    case T64_RDRAM_PATTERN_PRNG: {
        /*
         * Stateless reconstruction of the PRNG word at index. This is slower
         * than a streaming fill but keeps fill/check semantics identical.
         */
        uint32_t state = seed ? seed : 0xC001D00Du;
        for (uint32_t i = 0; i <= index; ++i)
            (void)xorshift32(&state);
        return state;
    }
    default:
        return 0u;
    }
}

void t64_rdram_fill_pattern(volatile uint32_t *base, size_t word_count,
    t64_rdram_pattern_t pattern, uint32_t seed)
{
    if (!base)
        return;

    if (pattern == T64_RDRAM_PATTERN_PRNG) {
        uint32_t state = seed ? seed : 0xC001D00Du;
        for (size_t i = 0; i < word_count; ++i)
            base[i] = xorshift32(&state);
        return;
    }

    for (size_t i = 0; i < word_count; ++i)
        base[i] = t64_rdram_pattern_word(pattern, i, seed);
}

static uint32_t crc32_byte(uint32_t crc, uint8_t byte)
{
    crc ^= byte;
    for (unsigned bit = 0; bit < 8; ++bit)
        crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
    return crc;
}

static uint32_t crc32_word_be(uint32_t crc, uint32_t word)
{
    crc = crc32_byte(crc, (uint8_t)(word >> 24));
    crc = crc32_byte(crc, (uint8_t)(word >> 16));
    crc = crc32_byte(crc, (uint8_t)(word >> 8));
    return crc32_byte(crc, (uint8_t)word);
}

t64_rdram_check_result_t t64_rdram_check_pattern(
    const volatile uint32_t *base, size_t word_count,
    t64_rdram_pattern_t pattern, uint32_t seed)
{
    t64_rdram_check_result_t result = {
        .passed = true,
        .words_checked = 0,
        .first_bad_word = SIZE_MAX,
        .expected = 0,
        .actual = 0,
        .crc32 = 0,
    };

    if (!base) {
        result.passed = false;
        return result;
    }

    uint32_t crc = UINT32_MAX;
    uint32_t prng_state = seed ? seed : 0xC001D00Du;

    for (size_t i = 0; i < word_count; ++i) {
        uint32_t expected;
        if (pattern == T64_RDRAM_PATTERN_PRNG)
            expected = xorshift32(&prng_state);
        else
            expected = t64_rdram_pattern_word(pattern, i, seed);

        uint32_t actual = base[i];
        crc = crc32_word_be(crc, actual);

        if (result.passed && actual != expected) {
            result.passed = false;
            result.first_bad_word = i;
            result.expected = expected;
            result.actual = actual;
        }
        result.words_checked = i + 1u;
    }

    result.crc32 = ~crc;
    return result;
}

size_t t64_rdram_build_access_offsets(t64_rdram_access_pattern_t pattern,
    uint32_t region_bytes, uint32_t seed, uint32_t *out, size_t out_count)
{
    if (!out || out_count == 0 || region_bytes < 4u)
        return 0;

    uint32_t words = region_bytes / 4u;
    uint32_t state = seed ? seed : 0x9E3779B9u;

    for (size_t i = 0; i < out_count; ++i) {
        uint32_t word_index;
        switch (pattern) {
        case T64_RDRAM_ACCESS_SEQUENTIAL:
            word_index = (uint32_t)(i % words);
            break;
        case T64_RDRAM_ACCESS_REVERSE:
            word_index = words - 1u - (uint32_t)(i % words);
            break;
        case T64_RDRAM_ACCESS_STRIDE_64:
            word_index = (uint32_t)(((uint64_t)i * 16u) % words);
            break;
        case T64_RDRAM_ACCESS_STRIDE_4096:
            word_index = (uint32_t)(((uint64_t)i * 1024u) % words);
            break;
        case T64_RDRAM_ACCESS_PRNG:
            word_index = xorshift32(&state) % words;
            break;
        default:
            word_index = 0;
            break;
        }
        out[i] = word_index * 4u;
    }

    return out_count;
}
