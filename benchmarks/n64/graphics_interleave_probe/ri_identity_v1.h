/* N64 RI_REFRESH bank phase (bit 16) is volatile, NOT a timing-control mutation.
 * Match Tensor64 hardware-profile identity masking (5002ca6), retain raw values.
 */
#ifndef T64_GRAPHICS_RI_IDENTITY_V1_H
#define T64_GRAPHICS_RI_IDENTITY_V1_H
#include <stdint.h>
#define T64_RI_REFRESH_BANK_PHASE (UINT32_C(1) << 16)
static inline int t64_graphics_ri_unchanged(uint32_t base_latency,
    uint32_t base_refresh, uint32_t current_latency, uint32_t current_refresh) {
    return current_latency == base_latency &&
           ((base_refresh ^ current_refresh) & ~T64_RI_REFRESH_BANK_PHASE) == 0;
}
#endif
