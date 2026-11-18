/* Merge one already-segmented byte span. Host proof, not a guest text frontend. */
#include "visitor_cart_reader.h"
#include <string.h>

enum { FALCON_SPAN_BYTES = 512 };

unsigned fw8_bpe_segment(visitor_cart *cart, const uint8_t *bytes, unsigned count,
                         uint32_t *output, unsigned capacity) {
    if (!cart || !bytes || !output || count == 0 || count > FALCON_SPAN_BYTES) return 0;
    uint32_t ids[FALCON_SPAN_BYTES];
    for (unsigned i = 0; i < count; ++i) {
        if (!visitor_cart_byte_id(cart, bytes[i], &ids[i])) return 0;
    }
    for (;;) {
        uint32_t best = UINT32_MAX, replacement = 0;
        unsigned left = 0;
        for (unsigned i = 0; i + 1 < count; ++i) {
            uint32_t id, rank;
            int found = visitor_cart_pair(cart, ids[i], ids[i + 1], &id, &rank);
            if (found < 0) return 0;
            /* Strict comparison keeps the leftmost occurrence for equal rank. */
            if (found && rank < best) {
                best = rank;
                replacement = id;
                left = i;
            }
        }
        if (best == UINT32_MAX) break;
        ids[left] = replacement;
        memmove(ids + left + 1, ids + left + 2, (count - left - 2) * sizeof(*ids));
        --count;
    }
    if (count > capacity) return 0;
    memcpy(output, ids, count * sizeof(*ids));
    return count;
}
