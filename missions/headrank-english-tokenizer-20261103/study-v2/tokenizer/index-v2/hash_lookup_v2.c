/* Proposed research export-v2 lookup; HOST compiled/checked, not N64 qualified.
 * Inputs are validated, accessible byte arrays (no PI/cache driver is implied).
 * Slot table: capacity BE uint32 ordinal+1 values; zero means empty.
 * Merge records: merge_count ordered BE uint16(left,right,result) triples.
 * Caller verifies backing lengths, hashes and semantic validity before lookup.
 * No deletion/tombstones. Build by ascending merge ordinal, linear probing.
 */
#include <stdint.h>
#include <stddef.h>

static uint16_t be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}
static uint32_t be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16)
         | ((uint32_t)p[2] << 8) | p[3];
}
uint32_t t64_pair_hash_v2(uint16_t left, uint16_t right) {
    uint32_t h = ((uint32_t)left << 16) | (uint32_t)right;
    h ^= h >> 16;
    h *= UINT32_C(0x7feb352d);
    h ^= h >> 15;
    h *= UINT32_C(0x846ca68b);
    h ^= h >> 16;
    return h;
}
/* Returns 1=found, 0=absent, -1=invalid arguments/corrupt table.
 * probes counts slot reads, including the empty slot for an absent query.
 * All arithmetic is uint32; unsigned multiplication wraps modulo 2^32.
 * Two 32-bit multiplies, shifts/xors and masking; no division/64-bit math.
 */
int t64_merge_lookup_v2(const uint8_t *slots, uint32_t capacity,
                      const uint8_t *merges, uint32_t merge_count,
                      uint16_t left, uint16_t right,
                      uint32_t *rank, uint16_t *result, uint32_t *probes) {
    uint32_t mask, slot, n;
    if (!slots || !merges || !rank || !result || !probes) return -1;
    *rank = UINT32_MAX; *result = UINT16_MAX; *probes = 0;
    if (capacity < 2 || capacity > UINT32_C(131072)
        || (capacity & (capacity - 1)) != 0 || merge_count > 65535
        || capacity < 2 * merge_count) return -1;
    mask = capacity - 1;
    slot = t64_pair_hash_v2(left, right) & mask;
    for (n = 0; n < capacity; ++n) {
        uint32_t entry = be32(slots + 4 * slot);
        const uint8_t *m;
        *probes = n + 1;
        if (entry == 0) return 0;
        if (entry > merge_count) return -1;
        m = merges + 6 * (entry - 1);
        if (be16(m) == left && be16(m + 2) == right) {
            *rank = entry - 1; *result = be16(m + 4); return 1;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}
