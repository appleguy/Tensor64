#ifndef T64_CRASH_RECOVERY_H
#define T64_CRASH_RECOVERY_H

#include <stdbool.h>
#include <stdint.h>

/* Call as the first executable statement in main(). Installs CPU exception,
 * libdragon assert/abort, and the standard libdragon RSPQ crash hooks.
 * libdragon assertf() is covered only when the ROM links with
 * --wrap=debug_assert_func_f (LDFLAGS in each ROM Makefile). */
void t64_crash_recovery_install(void);
typedef void (*t64_crash_cleanup_fn)(void);
void t64_crash_recovery_set_pre_crash_hook(t64_crash_cleanup_fn cleanup);
bool t64_crash_recovery_assertf_wrapped(void);
void t64_crash_recovery_startup_gate(void);
uint32_t t64_crash_recovery_previous_kind(void);
uint32_t t64_crash_recovery_previous_held(void);

#endif
