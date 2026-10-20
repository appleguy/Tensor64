/*
 * SummerCart64 AUX channel support.
 * Adapted from rgloria/n64net (MIT), Copyright (c) 2026 Rodrigo Gloria.
 */
#ifndef T64_SC64AUX_H
#define T64_SC64AUX_H

#include <stdint.h>

#define SC64_AUX_PING   0xFF000000u
#define SC64_AUX_HALT   0xFF000001u
#define SC64_AUX_REBOOT 0xFF000002u
#define T64_AUX_REBOOT_ALT 0x54365242u /* "T6RB" legacy alternate reboot */
#define SC64_AUX_COUNT  0xFF000003u
#define SC64_AUX_PROGRESS_BASE 0x5436F000u
#define SC64_AUX_PROGRESS_MASK 0xFFFFF000u
#define SC64_AUX_PROGRESS_SEQ_MASK 0x00000FFFu
#define SC64_AUX_PROGRESS_DONE 0x5436E001u
#define SC64_AUX_PROGRESS_INCOMPLETE 0x5436E002u

typedef void (*sc64aux_halt_fn)(void);
typedef void (*sc64aux_reboot_hook_fn)(void);

void sc64aux_init(sc64aux_halt_fn on_halt);
void sc64aux_set_reboot_hook(sc64aux_reboot_hook_fn before_reboot);
uint32_t sc64aux_poll(void);
int sc64aux_halted(void);
int sc64aux_ready(void);
uint32_t sc64aux_irq_count(void);
uint32_t sc64aux_last_message(void);
uint32_t sc64aux_handshake_reads(void);
uint32_t sc64aux_pi_reset_count(void);
void sc64aux_progress(void);
void sc64aux_finish(int complete);
void sc64aux_reboot(void) __attribute__((noreturn));
void sc64aux_set_cic_seed(uint8_t seed);
void sc64aux_prepare_recovery_io(void);

#endif
