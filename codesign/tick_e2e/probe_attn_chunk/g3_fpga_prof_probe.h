/* SC64 FPGA per-stage PI timeline. Only compiled by --g3-fpga-prof.
 * Uses the 4-window profiler in bitstream 4d450c6e867a.
 * Even generated tokens arm one stage (rotate across six); odd tokens
 * are unarmed controls. Snapshots are read only after TICKS_READ elapsed.
 */
#ifndef G3_FPGA_PROF_PROBE_H
#define G3_FPGA_PROF_PROBE_H
#include <stdint.h>
#include <stdio.h>
#include "t64_fpga_prof.h"
#define G3_FPGA_TOKEN_COUNT 128u
#define G3_FPGA_UNITS 6u
#define G3_FPGA_CAPTURE_COUNT (G3_FPGA_TOKEN_COUNT / 2u)

typedef struct {
    unsigned tok, stage, state, status, count, raw_count, loss, waits, failures;
    uint16_t words[T64PROF_MAX_RECORDS][16];
} g3_fpga_sample;
static g3_fpga_sample g3_fpga_samples[G3_FPGA_CAPTURE_COUNT];
static const unsigned g3_fpga_stages[G3_FPGA_UNITS] =
    {S_EMBED, S_NORM, S_ROPE, S_KVSTORE, S_ACT, S_HEAD};
static unsigned g3_fpga_enabled, g3_fpga_tok = G3_FPGA_TOKEN_COUNT;
static unsigned g3_fpga_stage_want, g3_fpga_state;
static uint64_t g3_fpga_unarmed_ticks;
static unsigned g3_fpga_unarmed_count, g3_fpga_armed_count;
/* The weight-streaming PI chain relaunches the next DMA from an interrupt handler, so "PI idle" polled in
 * thread context can be followed by a DMA before the arm write lands (write dropped, reads garbage).
 * Poll and touch the profiler with interrupts disabled; the pending PI interrupt is delivered afterwards. */
/* FPGA MMIO writes/readback share the PI bus with the model's ring DMA.
 * A 32-bit ARM write made while PI busy is dropped by the SC64 FPGA.
 * Bound the drain; a failed arm/stop/capture is skipped, not emitted as data. */
#define G3_FPGA_IDLE_POLLS 200000u
static inline int g3_fpga_pi_idle(void) {
    for (unsigned i=0; i<G3_FPGA_IDLE_POLLS; ++i)
        if ((*(volatile uint32_t *)0xA4600010u & 3u) == 0u) return 1;
    return 0;
}

static void g3_fpga_init(void) {
    g3_fpga_enabled = t64prof_unlock();
    if (!g3_fpga_enabled)
        debugf("T64PROF,ERROR,reason=unlock_or_idle,bitstream=4d450c6e867a\n");
}
static inline void g3_fpga_begin(unsigned pos) {
    g3_fpga_tok = pos >= 127u ? pos - 127u : G3_FPGA_TOKEN_COUNT;
    g3_fpga_state = 0;
    g3_fpga_stage_want = g3_fpga_stages[(g3_fpga_tok / 2u) % G3_FPGA_UNITS];
}
/* Record the first matching stage invocation only, not all repeats. */
static inline void g3_fpga_stage(unsigned stage, unsigned begin) {
    if (!g3_fpga_enabled || g3_fpga_tok >= G3_FPGA_TOKEN_COUNT ||
        (g3_fpga_tok & 1u) || stage != g3_fpga_stage_want) return;
    if (begin && g3_fpga_state == 0) {
        disable_interrupts();
        if (!g3_fpga_pi_idle()) g3_fpga_state = 5u;
        else g3_fpga_state = t64prof_arm() ? 1u : 3u;
        enable_interrupts();
    } else if (!begin && g3_fpga_state == 1) {
        disable_interrupts();
        if (!g3_fpga_pi_idle()) g3_fpga_state = 5u;
        else g3_fpga_state = t64prof_stop() ? 2u : 4u;
        enable_interrupts();
    }
}
static void g3_fpga_capture(unsigned pos, uint32_t elapsed) {
    if (pos < 127u) return;
    unsigned tok = pos - 127u;
    if (!g3_fpga_enabled || (tok & 1u)) {
        g3_fpga_unarmed_ticks += elapsed;
        ++g3_fpga_unarmed_count;
        return;
    }
    g3_fpga_sample *r = &g3_fpga_samples[tok / 2u];
    r->tok = tok; r->stage = g3_fpga_stage_want;
    r->state = g3_fpga_state;
    if (g3_fpga_state != 2u) return;
    disable_interrupts();
    if (!g3_fpga_pi_idle()) { r->state = 5u; enable_interrupts(); return; }
    r->status = t64prof_rd(0);
    r->raw_count = t64prof_rd(6);
    r->count = r->raw_count > T64PROF_MAX_RECORDS ? T64PROF_MAX_RECORDS : r->raw_count;
    if (r->raw_count > T64PROF_MAX_RECORDS || (r->status & 14u)) {
        r->state = 6u; /* corrupted PI read or invalid profiler state */
        enable_interrupts();
        return;
    }
    r->loss = t64prof_rd32(8);
    r->waits = t64prof_rd32(12);
    r->failures = t64prof_rd32(16);
    ++g3_fpga_armed_count;
    for (unsigned i = 0; i < r->count; ++i) {
        for (unsigned j = 0; j < 16; ++j) {
            t64prof_wr(2, (uint16_t)(i * 16u + j));
            r->words[i][j] = t64prof_rd(4);
        }
    }
    enable_interrupts();
}
static void g3_fpga_dump(void) {
    unsigned skipped = 0;
    for (unsigned i = 0; i < G3_FPGA_CAPTURE_COUNT; ++i) {
        const g3_fpga_sample *r = &g3_fpga_samples[i];
        if (r->state != 2u || r->raw_count > T64PROF_MAX_RECORDS ||
            (r->status & 14u)) {
            ++skipped;
            debugf("T64PROF,SKIP,tok=%u,unit=%s,reason=%s,state=%u,raw_records=%u,status=%u\n",
                   i * 2u, e_stage_names[g3_fpga_stages[i % G3_FPGA_UNITS]],
                   r->state == 3u ? "arm_rejected" : r->state == 4u ? "stop_rejected" :
                   r->state == 5u ? "pi_busy" : r->state == 6u ? "bad_capture" : "not_captured",
                   r->state, r->raw_count, r->status);
            continue;
        }
        debugf("T64PROF,META,tok=%u,unit=%s,status=%u,records=%u,loss=%u,waits=%u,failures=%u\n",
               r->tok, e_stage_names[r->stage], r->status, r->count,
               r->loss, r->waits, r->failures);
        for (unsigned j = 0; j < r->count; ++j) {
            char line[180];
            int n = snprintf(line, sizeof(line), "T64PROF,REC,tok=%u,unit=%s,%u",
                             r->tok, e_stage_names[r->stage], j);
            if (n <= 0 || (unsigned)n >= sizeof(line)) continue;
            for (unsigned k = 0; k < 16; ++k) {
                int m = snprintf(line + n, sizeof(line) - (unsigned)n, ",%04x",
                                 (unsigned)r->words[j][k]);
                if (m <= 0 || (unsigned)m >= sizeof(line) - (unsigned)n) break;
                n += m;
            }
            debugf("%s\n", line);
        }
    }
    debugf("T64PROF,SUMMARY,armed=%u,unarmed=%u,skipped=%u,unarmed_mean_ticks=%llu,ticks_per_sec=%u,bitstream=4d450c6e867a\n",
           g3_fpga_armed_count, g3_fpga_unarmed_count, skipped,
           (unsigned long long)(g3_fpga_unarmed_count ? g3_fpga_unarmed_ticks / g3_fpga_unarmed_count : 0),
           (unsigned)TICKS_PER_SECOND);
    debugf("T64PROF,DONE\n");
}
#endif
