#ifndef TENSOR64_TERNARY_RSP_PROBE_H
#define TENSOR64_TERNARY_RSP_PROBE_H
#include <stdbool.h>
#include <stdint.h>

enum { T64_TERNARY_K = 40, T64_TERNARY_ROWS = 8 };
enum { T64_TERNARY_BASE3 = 0, T64_TERNARY_BIT2 = 1 };

void t64_ternary_rsp_init(void);
void t64_ternary_rsp_preload(const uint8_t *weights,
                            const int16_t *activation, uint32_t packed_bytes);
void t64_ternary_rsp_compute(uint32_t mode, uint32_t repeats);
void t64_ternary_rsp_store(int16_t *output);
bool t64_ternary_rsp_probe_run(void);
#endif
