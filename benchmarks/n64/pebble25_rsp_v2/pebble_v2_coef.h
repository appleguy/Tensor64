/* Pebble-25M RSP tile GEMV v2: per-group coefficient table (host + N64).
 *
 * Mirrors scripts/pebble_gemv_v2.py coef_table()/coef_slots()/mask_slots()
 * exactly.  The table is what the activation prologue would produce in the
 * VU; producing it on the CPU keeps the RSP overlay to the validated kernel.
 */
#ifndef PEBBLE_V2_COEF_H
#define PEBBLE_V2_COEF_H

#include <stdint.h>

#define PEBBLE_V2_COEF_BYTES 224
#define PEBBLE_V2_GROUP_COLS 64

/* Returns 0 on success, -1 if a coefficient leaves int16 or bits is invalid. */
int pebble_v2_coef_table(int bits, const int8_t x[PEBBLE_V2_GROUP_COLS],
                         uint8_t out[PEBBLE_V2_COEF_BYTES]);

#endif
