#ifndef T64_CRASH_RECOVERY_H
#define T64_CRASH_RECOVERY_H

#include <stdint.h>

/* Call as the first executable statement in main(). Installs CPU exception,
 * libdragon assert/abort, and the standard libdragon RSPQ crash hooks. */
void t64_crash_recovery_install(void);
void t64_crash_recovery_startup_gate(void);
uint32_t t64_crash_recovery_previous_kind(void);
uint32_t t64_crash_recovery_previous_held(void);

#endif
