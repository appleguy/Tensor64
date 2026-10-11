#include <libdragon.h>
#include <malloc.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "hardware_telemetry.h"
#include "ternary_rsp_probe.h"

DEFINE_RSP_UCODE(rsp_ternary_decode_probe);

enum { CMD_PRELOAD = 0, CMD_COMPUTE = 1, CMD_STORE = 2,
       SAMPLES = 5, REPEATS = 128 };
static uint32_t overlay_id;
static bool initialized;

void t64_ternary_rsp_init(void)
{
    if (!initialized) {
        overlay_id = rspq_overlay_register(&rsp_ternary_decode_probe);
        initialized = true;
    }
}

void t64_ternary_rsp_preload(const uint8_t *weights,
                            const int16_t *activation, uint32_t packed_bytes)
{
    assertf(packed_bytes == 64 || packed_bytes == 80,
        "ternary probe packed_bytes must be 64 or 80");
    rspq_write(overlay_id, CMD_PRELOAD, PhysicalAddr(weights) & 0xffffff,
        PhysicalAddr(activation) & 0xffffff, packed_bytes);
}

void t64_ternary_rsp_compute(uint32_t mode, uint32_t repeats)
{
    assertf(mode <= 1 && repeats <= 0xffff,
        "ternary probe mode/repeats out of range");
    rspq_write(overlay_id, CMD_COMPUTE, repeats, mode);
}

void t64_ternary_rsp_store(int16_t *output)
{
    rspq_write(overlay_id, CMD_STORE, PhysicalAddr(output) & 0xffffff, 0);
}

static int8_t fixture_weight(uint32_t row, uint32_t col)
{
    return (int8_t)((int32_t)((row * 13u + col * 7u + 1u) % 3u) - 1);
}

static uint32_t fixture_pack(uint32_t mode, uint8_t *packed)
{
    const uint32_t stride = mode == T64_TERNARY_BASE3 ? 5u : 4u;
    const uint32_t groups = T64_TERNARY_K / stride;
    for (uint32_t group = 0; group < groups; ++group) {
        for (uint32_t row = 0; row < T64_TERNARY_ROWS; ++row) {
            uint32_t code = 0, multiplier = 1;
            for (uint32_t j = 0; j < stride; ++j) {
                uint32_t digit = (uint32_t)(fixture_weight(row, group * stride + j) + 1);
                code += digit * multiplier;
                multiplier *= mode == T64_TERNARY_BASE3 ? 3u : 4u;
            }
            packed[group * T64_TERNARY_ROWS + row] = (uint8_t)code;
        }
    }
    return groups * T64_TERNARY_ROWS;
}

static int32_t oracle_dot(uint32_t row, const int16_t *activation)
{
    int32_t acc = 0;
    for (uint32_t k = 0; k < T64_TERNARY_K; ++k)
        acc += (int32_t)fixture_weight(row, k) * activation[k];
    return acc;
}

bool t64_ternary_rsp_probe_run(void)
{
    // All operands are uncached/aligned for repeatable RSP SP-DMA and CPU validation.
    uint8_t *weights = malloc_uncached(80);
    int16_t *act = malloc_uncached(T64_TERNARY_K * sizeof(int16_t));
    int16_t *out = malloc_uncached(T64_TERNARY_ROWS * sizeof(int16_t));
    if (!weights || !act || !out) {
        t64_hwtelemetry_logf("STATUS,ternary_rsp,allocation_failed\n");
        if (weights) free_uncached(weights);
        if (act) free_uncached(act);
        if (out) free_uncached(out);
        return false;
    }
    for (uint32_t k = 0; k < T64_TERNARY_K; ++k)
        act[k] = (int16_t)((int32_t)((k * 37u + 11u) % 255u) - 127);

    bool all_ok = true;
    t64_hwtelemetry_logf(
        "META,schema=20,kind=ternary_rsp_decode,rows=8,k=40,"
        "samples=5,repeats=128,lane_layout=outputs_in_lanes,"
        "weight_codes=w_plus_1,weight_dma=rdram_to_dmem,"
        "work_boundary=preloaded_rsp_decode_and_gemv,"
        "timing_domain=cpu_cp0_observed_submit_wait\n");

    for (uint32_t mode = 0; mode < 2; ++mode) {
        const char *label = mode == T64_TERNARY_BASE3 ? "base3_5trit" : "bit2_4weight";
        uint32_t packed_bytes = fixture_pack(mode, weights);
        uint32_t preload[5], compute[5], control[5];
        memset(out, 0, T64_TERNARY_ROWS * sizeof(int16_t));
        for (uint32_t sample = 0; sample < SAMPLES; ++sample) {
            uint32_t start = TICKS_READ();
            t64_ternary_rsp_preload(weights, act, packed_bytes);
            rspq_wait();
            preload[sample] = TICKS_READ() - start;

            start = TICKS_READ();
            t64_ternary_rsp_compute(mode, 0); // same command, empty control
            rspq_wait();
            control[sample] = TICKS_READ() - start;

            start = TICKS_READ();
            t64_ternary_rsp_compute(mode, REPEATS);
            rspq_wait();
            compute[sample] = TICKS_READ() - start;

            t64_ternary_rsp_store(out);
            rspq_wait();

            uint32_t errors = 0;
            int32_t checksum = 0;
            for (uint32_t row = 0; row < T64_TERNARY_ROWS; ++row) {
                int32_t expected = oracle_dot(row, act);
                if (out[row] != expected) ++errors;
                checksum += (int32_t)out[row] * (int32_t)(row + 1);
            }
            all_ok &= errors == 0;
            t64_hwtelemetry_logf(
                "TERNARY_RSP,mode=%s,sample=%" PRIu32 ",rows=8,k=40,"
                "packed_bytes=%" PRIu32 ",preload_ticks=%" PRIu32 ","
                "empty_command_ticks=%" PRIu32 ",compute_ticks_128=%" PRIu32 ","
                "mismatches=%" PRIu32 ",weighted_checksum=%" PRId32 "\n",
                label, sample, packed_bytes, preload[sample], control[sample],
                compute[sample], errors, checksum);
        }
    }
    t64_hwtelemetry_logf("STATUS,ternary_rsp,%s\n", all_ok ? "passed" : "failed");
    free_uncached(weights);
    free_uncached(act);
    free_uncached(out);
    return all_ok;
}
