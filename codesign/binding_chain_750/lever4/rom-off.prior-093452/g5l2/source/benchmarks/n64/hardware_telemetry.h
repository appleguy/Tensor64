#ifndef T64_HARDWARE_TELEMETRY_H
#define T64_HARDWARE_TELEMETRY_H

#include <stdbool.h>
#include <stdint.h>

#include <exception.h>


/*
 * Physical SRAM layout.  Keep the fixed trailer out of the text payload so
 * durable probe breadcrumbs, recovery state, full exception frames, and the
 * high-frequency live checkpoint cannot overwrite one another.
 */
#define T64_HW_SRAM_BYTES       32768u
#define T64_HW_LIVE_BYTES          64u
#define T64_HW_CRASH_BYTES        608u
#define T64_HW_RECOVERY_BYTES      64u
#define T64_HW_JOURNAL_BYTES       64u
#define T64_HW_LIVE_OFFSET       (T64_HW_SRAM_BYTES - T64_HW_LIVE_BYTES)
#define T64_HW_CRASH_OFFSET      (T64_HW_LIVE_OFFSET - T64_HW_CRASH_BYTES)
#define T64_HW_RECOVERY_OFFSET   (T64_HW_CRASH_OFFSET - T64_HW_RECOVERY_BYTES)
#define T64_HW_JOURNAL_OFFSET    (T64_HW_RECOVERY_OFFSET - T64_HW_JOURNAL_BYTES)
#define T64_HW_PAYLOAD_END       T64_HW_JOURNAL_OFFSET

typedef enum {
    T64_HW_STAGE_NONE = 0,
    T64_HW_STAGE_STARTUP = 1,
    T64_HW_STAGE_PREFILL = 10,
    T64_HW_STAGE_DECODE_STEP = 20,
    T64_HW_STAGE_DECODE_LAYER = 21,
    T64_HW_STAGE_DECODE_HEAD = 22,
    T64_HW_STAGE_DECODE_DONE = 23,
    T64_HW_STAGE_CASE = 30,
    T64_HW_STAGE_RSP_PROBE = 31,
    T64_HW_STAGE_ERROR = 255,
} t64_hw_stage_t;

void t64_hwtelemetry_init(void);
void t64_hwtelemetry_show_status(const char *phase, uint32_t current, uint32_t total);
void t64_hwtelemetry_show_substatus(const char *phase, uint32_t current,
    uint32_t total, const char *subphase, uint32_t subcurrent, uint32_t subtotal);
void t64_hwtelemetry_logf(const char *fmt, ...);
void t64_hwtelemetry_flush(bool complete);
void t64_hwtelemetry_checkpoint(t64_hw_stage_t stage, uint32_t current,
    uint32_t total, uint32_t detail);
void t64_hwtelemetry_heartbeat(void);
bool t64_hwtelemetry_crash_record(const exception_t *ex);
bool t64_hwtelemetry_run(bool memory_expanded);
bool t64_hwtelemetry_run_model_pi(bool memory_expanded, void *pi_buffer,
    uint32_t pi_buffer_bytes);

#endif
