#ifndef T64_JOINT_GUEST_H
#define T64_JOINT_GUEST_H
#include <stdint.h>

/* Sequential stream. Resolve request through the admitted wave, slots through
 * the current grants. A read-only catalog slot uses request-specific offsets.
 * Stop on the first failed action and retain unresolved ownership. */
enum jg_opcode {
    JG_SD_ISSUE = 1, JG_SD_READY, JG_PI_ISSUE, JG_PI_JOIN_RESTORE,
    JG_USE, JG_RELEASE, JG_KEEP, JG_EVICT
};
struct jg_action {
    uint16_t request;
    uint8_t opcode, cart, ram, flags;
};
/* KEEP acknowledges the completed source after RELEASE. EVICT names the
 * incoming slot before the replacement request. Flags reserved, zero. */
#endif
/* Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
