/* Offline instrumentation: all output remains on CPU; the RSP result is checked. */
#include <libdragon.h>
#include <stdint.h>
#include <string.h>
#include "guest_probe.h"

DEFINE_RSP_UCODE(rsp_l10_guest);
static uint32_t overlay;
static int16_t input[512] __attribute__((aligned(16)));
static int32_t output[8] __attribute__((aligned(16)));
static struct {
    uint64_t submit, wait, control_submit, control_wait;
    uint32_t calls, errors, controls;
} stats;

void l10_guest_init(void) { overlay = rspq_overlay_register(&rsp_l10_guest); }

void l10_guest_quant_shadow(const int16_t *act, const int32_t *cpu_sums) {
    uint32_t t;
    memcpy(input, act, sizeof input);
    data_cache_hit_writeback(input, sizeof input);
    data_cache_hit_writeback_invalidate(output, sizeof output);
    t = TICKS_READ();
    /* The overlay reserves 12 command bytes; the unused third word keeps the
       queue aligned with RSPQ_DefineCommand QuantSums_Run,12. */
    rspq_write(overlay, 1, PhysicalAddr(input), PhysicalAddr(output), 0);
    rspq_flush();
    stats.submit += (uint32_t)(TICKS_READ() - t);
    t = TICKS_READ(); rspq_wait(); stats.wait += (uint32_t)(TICKS_READ() - t);
    data_cache_hit_invalidate(output, sizeof output);
    for (unsigned i = 0; i < 8; ++i) if (output[i] != cpu_sums[i]) ++stats.errors;
    ++stats.calls;
    /* Same overlay, argument count, flush and wait; no payload DMA or work.
       Order is fixed and hence this is a diagnostic, not a randomized control. */
    t = TICKS_READ();
    rspq_write(overlay, 2, PhysicalAddr(input), PhysicalAddr(output), 0);
    rspq_flush();
    stats.control_submit += (uint32_t)(TICKS_READ() - t);
    t = TICKS_READ(); rspq_wait(); stats.control_wait += (uint32_t)(TICKS_READ() - t);
    ++stats.controls;
}

void l10_guest_report(void) {
    debugf("L10_GUEST,quant_calls=%u,mismatch_groups=%u,submit_ticks=%llu,wait_ticks=%llu,control_calls=%u,control_submit_ticks=%llu,control_wait_ticks=%llu,payload_dma_count=%llu,payload_dma_bytes=%llu,ticks_per_sec=%u\n",
        (unsigned)stats.calls, (unsigned)stats.errors, (unsigned long long)stats.submit,
        (unsigned long long)stats.wait, (unsigned)stats.controls,
        (unsigned long long)stats.control_submit, (unsigned long long)stats.control_wait,
        (unsigned long long)stats.calls * 2u, (unsigned long long)stats.calls * 1056u, (unsigned)TICKS_PER_SECOND);
}
