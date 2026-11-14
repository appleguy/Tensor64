/* Experimental guest-side shadow check. Call init only after rspq_init(). */
#ifndef T64_L10_GUEST_PROBE_H
#define T64_L10_GUEST_PROBE_H
#include <stdint.h>
void l10_guest_init(void);
void l10_guest_quant_shadow(const int16_t *act, const int32_t *cpu_sums);
void l10_guest_report(void);
#endif
