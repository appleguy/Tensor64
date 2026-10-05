#ifndef T64_HARDWARE_TELEMETRY_H
#define T64_HARDWARE_TELEMETRY_H

#include <stdbool.h>
#include <stdint.h>

#include <exception.h>

typedef enum {
    T64_HW_STAGE_NONE = 0,
    T64_HW_STAGE_STARTUP = 1,
    T64_HW_STAGE_PREFILL = 10,
    T64_HW_STAGE_DECODE_STEP = 20,
    T64_HW_STAGE_DECODE_LAYER = 21,
    T64_HW_STAGE_DECODE_HEAD = 22,
    T64_HW_STAGE_DECODE_DONE = 23,
    T64_HW_STAGE_ERROR = 255,
} t64_hw_stage_t;

void t64_hwtelemetry_init(void);
void t64_hwtelemetry_show_status(const char *phase, uint32_t current, uint32_t total);
void t64_hwtelemetry_logf(const char *fmt, ...);
void t64_hwtelemetry_flush(bool complete);
void t64_hwtelemetry_checkpoint(t64_hw_stage_t stage, uint32_t current,
    uint32_t total, uint32_t detail);
void t64_hwtelemetry_crash_record(const exception_t *ex);
bool t64_hwtelemetry_run(bool memory_expanded);
bool t64_hwtelemetry_run_model_pi(bool memory_expanded, void *pi_buffer,
    uint32_t pi_buffer_bytes);

#endif
