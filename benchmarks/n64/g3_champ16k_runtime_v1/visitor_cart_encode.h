#ifndef VISITOR_CART_ENCODE_H
#define VISITOR_CART_ENCODE_H
#include "visitor_cart_reader.h"
/* ASCII input only, 1..512 bytes. Returns ID count, or zero on error. */
unsigned visitor_cart_encode(visitor_cart *, const uint8_t *, size_t, uint32_t *, unsigned);
/* Stage-two SuperBPE Split pretokenizer, ASCII inputs only. */
unsigned visitor_cart_encode_superbpe(visitor_cart *, const uint8_t *, size_t, uint32_t *, unsigned);
/* LFM3 teacher-matched Split + ByteLevel, same ASCII-only contract.
 * Diagnostic only: no ignore_merges whole-piece lookup. */
unsigned visitor_cart_encode_lfm3_merge_only(visitor_cart *, const uint8_t *, size_t, uint32_t *, unsigned);
/* Requires the LFM3 whole-piece appendix; refuses plain T64TOKC1 input. */
unsigned visitor_cart_encode_lfm3(visitor_cart *, const uint8_t *, size_t, uint32_t *, unsigned);
/* Internal ordinary span operation: does not recognize added tokens. */
unsigned visitor_cart_encode_span(visitor_cart *, const uint8_t *, size_t, uint32_t *, unsigned);
#endif
