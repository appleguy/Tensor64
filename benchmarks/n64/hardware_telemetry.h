#ifndef T64_HARDWARE_TELEMETRY_H
#define T64_HARDWARE_TELEMETRY_H

#include <stdbool.h>
#include <stdint.h>

void t64_hwtelemetry_init(void);
void t64_hwtelemetry_logf(const char *fmt, ...);
void t64_hwtelemetry_flush(bool complete);
bool t64_hwtelemetry_run(bool memory_expanded);
bool t64_hwtelemetry_run_model_pi(bool memory_expanded, void *pi_buffer,
    uint32_t pi_buffer_bytes);

#endif
