/* T64-TICK-HOLDOUT-LAUNCH-HALT-V1.
 * HOST source/build artifact only until a separate exact-ROM physical scope.
 * All host output is delayed until four launch-to-HALT records are buffered.
 */
#include <libdragon.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include "../crash_recovery.h"
#include "../common/t64_status.h"

#ifndef TH_BUILD_ID
#define TH_BUILD_ID "unbuilt"
#endif

#define MMIO32(a) (*(volatile uint32_t *)(uintptr_t)(a))
#define T64_SP_STATUS MMIO32(0xA4040010u)
#define T64_SP_PC MMIO32(0xA4080000u)
#define SP_STATUS_HALT 0x00000001u
#define TIMEOUT_COUNT_TICKS 10000000u

DEFINE_RSP_UCODE(rsp_tick_holdout_0000);
DEFINE_RSP_UCODE(rsp_tick_holdout_0128);
DEFINE_RSP_UCODE(rsp_tick_holdout_0512);
DEFINE_RSP_UCODE(rsp_tick_holdout_2048);

typedef struct {
    uint32_t mode, start_count, end_count, elapsed_count;
    uint32_t final_status, timeout;
} sample_t;

static sample_t samples[4];
static rsp_ucode_t *const ucodes[4] = {
    &rsp_tick_holdout_0000, &rsp_tick_holdout_0128,
    &rsp_tick_holdout_0512, &rsp_tick_holdout_2048
};
static const uint32_t control_ops[4] = {0, 128, 512, 2048};

static inline uint32_t count_read(void)
{
    __asm__ volatile("" ::: "memory");
    uint32_t value = C0_COUNT();
    __asm__ volatile("" ::: "memory");
    return value;
}

static inline void mmio_barrier(void)
{
    __asm__ volatile("sync" ::: "memory");
}

static bool run_one(unsigned mode)
{
    sample_t *row = &samples[mode];
    row->mode = mode;

    /* Initial ucode transfer and any prior work are outside the interval. */
    rsp_load(ucodes[mode]);
    if (!(T64_SP_STATUS & SP_STATUS_HALT)) {
        row->timeout = 2;
        return false;
    }

    disable_interrupts();
    row->start_count = count_read();
    T64_SP_PC = 0;                   /* launch/register programming is timed */
    T64_SP_STATUS = SP_WSTATUS_CLEAR_HALT;
    mmio_barrier();
    for (;;) {
        row->final_status = T64_SP_STATUS;
        if (row->final_status & SP_STATUS_HALT) break;
        if ((uint32_t)(count_read() - row->start_count) >= TIMEOUT_COUNT_TICKS) {
            row->timeout = 1;
            break;
        }
    }
    row->end_count = count_read();
    row->elapsed_count = row->end_count - row->start_count;
    enable_interrupts();
    if (row->timeout) {
        T64_SP_STATUS = SP_WSTATUS_SET_HALT;
        mmio_barrier();
        return false;
    }
    return true;
}

int main(void)
{
    t64_crash_recovery_install(); /* Required first executable statement. */
    t64_status_init("rsp_tick_holdout_v1", T64_BUILD_SHA);
    rsp_init();                  /* Halt/reset the SP before staging each ucode. */
    unsigned completed = 0;
    for (; completed < 4; ++completed)
        if (!run_one(completed)) break;

    debug_init_usblog();
    debug_init_emulog();
    debugf("T64TICK,START,schema=launch_halt_v1,fixture=T64-TICK-HOLDOUT-LAUNCH-HALT-V1,"
           "count=CP0_COUNT,timeout_count_ticks=%" PRIu32 ",build_id=%s\n",
           (uint32_t)TIMEOUT_COUNT_TICKS, TH_BUILD_ID);
    for (unsigned mode = 0; mode < 4; ++mode) {
        const sample_t *row = &samples[mode];
        debugf("T64TICK,SAMPLE,mode=%" PRIu32 ",control_ops=%" PRIu32 ",start=%" PRIu32
               ",end=%" PRIu32 ",elapsed=%" PRIu32 ",status=%08" PRIx32
               ",timeout=%" PRIu32 "\n", row->mode, control_ops[mode],
               row->start_count, row->end_count, row->elapsed_count,
               row->final_status, row->timeout);
    }
    debugf("T64TICK,DONE,records=%u\n", completed);
    for (;;) wait_ms(1000);
}
