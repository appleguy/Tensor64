#ifndef TENSOR64_GEMV_I4V_PROBE_H
#define TENSOR64_GEMV_I4V_PROBE_H

#include <stdint.h>

void gemv_i4v_probe_init(void);
void gemv_i4v_probe_preload(const uint8_t *weights, const int16_t *activation);
void gemv_i4v_probe_compute(uint32_t repeats);
void gemv_i4v_probe_store(uint16_t *output);

#endif
