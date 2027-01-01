/* Explicit PI Domain 1 windows. Caller owns the PI and its cache protocol.
 * Default is for SC64 E3fix-ceea59df only. Gateware is externally attested,
 * never inferred from register readback. Historical controls are opt-in.
 * Keep programming/restoration outside timed traffic, including USB output.
 */
#ifndef T64_PI_PROFILE_H
#define T64_PI_PROFILE_H
#include <stdint.h>
#include <stdbool.h>
#include "t64_pwd0.h"
#ifndef T64_PI_PWD
#define T64_PI_PWD 0
#endif
#if T64_PI_PWD == 0
#define T64_PI_REQUIRED "PWD0"
#define T64_PI_WINDOW 0x000f0028u
#elif T64_PI_PWD == 3
#define T64_PI_REQUIRED "E3fix-ceea59df"
#define T64_PI_WINDOW 0x000f0305u
#elif T64_PI_PWD == 4
#define T64_PI_REQUIRED "stock"
#define T64_PI_WINDOW 0x000f0405u
#elif T64_PI_PWD == 5
#define T64_PI_REQUIRED "control"
#define T64_PI_WINDOW 0x010f0505u
#else
#error "Unsupported PI Domain 1 profile"
#endif
#if T64_PI_PWD != 0 && !defined(T64_PI_REPLAY)
#error "PI default must be PWD0; define T64_PI_REPLAY for an explicit legacy replay"
#endif

#ifndef T64_PI_DOM1
#define T64_PI_DOM1 ((volatile uint32_t *)(uintptr_t)0xa4600014u)
#endif

/* Low byte first, LAT/PWD/PGS/RLS. The caller waits for PI idle. */
static inline uint32_t t64_pi_read(void) {
    uint32_t lat = T64_PI_DOM1[0] & 255u;
    uint32_t pwd = T64_PI_DOM1[1] & 255u;
    uint32_t pgs = T64_PI_DOM1[2] & 15u;
    uint32_t rls = T64_PI_DOM1[3] & 3u;
    return lat | (pwd << 8) | (pgs << 16) | (rls << 24);
}

static inline uint32_t t64_pi_set(uint32_t v) {
    if (v == T64_PWD0_WINDOW && !t64_pwd0_arm())
        return 0u; /* arm failed: keep current (boot) timing, caller must fail */
    T64_PI_DOM1[0] = v & 255u;
    T64_PI_DOM1[1] = (v >> 8) & 255u;
    T64_PI_DOM1[2] = (v >> 16) & 15u;
    T64_PI_DOM1[3] = (v >> 24) & 3u;
#ifdef __mips__
    __asm__ volatile("sync" ::: "memory");
#endif
    return t64_pi_read();
}
#endif
