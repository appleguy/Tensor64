#ifndef TENSOR64_SOL6_ADAPTER_H
#define TENSOR64_SOL6_ADAPTER_H
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <libdragon.h>

/* Repack canonical [group][row8] scales into SOL6's [row32][group][row8]
 * order. Source and destination must be distinct; callers provide an 8-byte
 * aligned destination and write it back once after packing. */
static inline size_t sol6_scale_bytes(unsigned rows, unsigned cols) {
    assert(rows && !(rows & 31));
    assert(cols && !(cols & 63));
    return (size_t)(rows / 8) * (cols / 64) * 2;
}

static inline void sol6_repack_scales(uint8_t *dst, const uint8_t *canonical,
                                      unsigned rows, unsigned cols) {
    assert(dst && canonical && dst != canonical);
    unsigned groups = cols / 64;
    for (unsigned b = 0; b < rows / 32; ++b)
        for (unsigned g = 0; g < groups; ++g)
            for (unsigned sub = 0; sub < 4; ++sub) {
                size_t src = ((size_t)g * (rows / 8) + b * 4 + sub) * 2;
                size_t out = (((size_t)b * groups + g) * 4 + sub) * 2;
                dst[out] = canonical[src];
                dst[out + 1] = canonical[src + 1];
            }
}

/* The scaling array is STATIC per model. Repack once OFFLINE, retain in
 * aligned accessible RDRAM before calling the overlay. The weights and codes
 * are byte-for-byte unchanged; column count is unchanged.
 *
 * The command keeps SOL5 Batch ID 1 and its original seven argument words:
 * a0 weights, a1 activations, a2 output, a3 rows,
 * +16 scales_repacked, +20 sums, +24 (cols/64).
 * The first argument occupies the 24-bit payload of the command's word 0;
 * PhysicalAddr() gives an N64 RDRAM address which fits that payload.
 *
 * All pointers must satisfy the baseline DMA alignment requirements (8B).
 * The packed scales are cached CPU data: write back before enqueue. The
 * caller remains responsible for its usual weight/activation/sums cache
 * coherence and output invalidation; do NOT write back PI-produced weights.
 */
static inline void sol6_enqueue_batch(uint32_t overlay_id,
    const uint8_t *canonical_codes_rdram,
    const int16_t *act_rdram,
    int32_t *out_planar_rdram,
    unsigned rows, unsigned cols,
    const uint8_t *repacked_scales_rdram,
    const int32_t *group_sums_rdram)
{
    assert(rows && !(rows&31));
    assert(cols && !(cols&63));
    /* Current Batch DMEM slab size: K groups <=64 in uncached wide mode.
     * The target list uses K<=16. */
    assert(cols/64<=64);
    rspq_write(overlay_id, 1,
        PhysicalAddr(canonical_codes_rdram),
        PhysicalAddr(act_rdram),
        PhysicalAddr(out_planar_rdram),
        rows,
        PhysicalAddr(repacked_scales_rdram),
        PhysicalAddr(group_sums_rdram),
        cols/64);
}
#endif
