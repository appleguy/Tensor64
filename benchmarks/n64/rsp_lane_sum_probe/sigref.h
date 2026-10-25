/* Lane-sum signature reference (C oracle) for the RSP lane-sum kernel variant.
 * One tile = 64 weight vectors of 16 bytes (1,024 B). Vector n goes to accumulator
 *   n % 4 == 0 -> v25, n % 4 == 2 -> v27, n % 4 in {1, 3} -> v26   (placement P2, see lanesum_transform.py)
 * and each accumulator holds the lane-wise sum mod 2^16 of its vectors; lane l is the big-endian 16-bit word at byte 2l.
 * Output layout (what the ucode stores with three sqv): v25, v26, v27, 16 bytes each, 48 bytes. */
#ifndef T64_SIGREF_H
#define T64_SIGREF_H
#include <stdint.h>

static inline void t64_lanesum_ref(const uint8_t *tile, uint8_t out[48])
{
    uint16_t acc[3][8] = {{0}};
    for (unsigned n = 0; n < 64; ++n) {
        const unsigned slot = n % 4;
        const unsigned a = slot == 0 ? 0 : slot == 2 ? 2 : 1;
        for (unsigned lane = 0; lane < 8; ++lane)
            acc[a][lane] = (uint16_t)(acc[a][lane] +
                           (((unsigned)tile[16 * n + 2 * lane] << 8) | tile[16 * n + 2 * lane + 1]));
    }
    for (unsigned a = 0; a < 3; ++a)
        for (unsigned lane = 0; lane < 8; ++lane) {
            out[16 * a + 2 * lane] = (uint8_t)(acc[a][lane] >> 8);
            out[16 * a + 2 * lane + 1] = (uint8_t)acc[a][lane];
        }
}
#endif
