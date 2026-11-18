/* Raw UTF-8 text -> Falcon IDs: streaming spans to cart BPE. Off by default. */
#include "falcon_w8_text.h"
#include "visitor_cart_reader.h"

unsigned fw8_bpe_segment(visitor_cart *cart, const uint8_t *bytes, unsigned count,
                         uint32_t *output, unsigned capacity);

typedef struct {
    visitor_cart *cart;
    const uint8_t *text;
    uint32_t *ids;
    unsigned cap, used;
} encoder;

static int encode_span(void *arg, unsigned start, unsigned len, int64_t literal) {
    encoder *e = arg;
    if (e->used >= e->cap) return 0;
    if (literal >= 0) {
        e->ids[e->used++] = (uint32_t)literal;
        return 1;
    }
    unsigned got = fw8_bpe_segment(e->cart, e->text + start, len,
                                   e->ids + e->used, e->cap - e->used);
    if (!got) return 0;
    e->used += got;
    return 1;
}

/* Text and IDs must not alias. On error *count is zero; ignore any written IDs. */
int fw8_text_encode(visitor_cart *cart, const uint8_t *text, unsigned n,
                    uint32_t *ids, unsigned cap, unsigned *count) {
    if (!count) return FW8_TEXT_ARGS;
    *count = 0;
    if (!ids && cap) return FW8_TEXT_ARGS;
    encoder e = {cart, text, ids, cap, 0};
    int rc = fw8_text_visit(text, n, encode_span, &e);
    if (rc == FW8_TEXT_OK) *count = e.used;
    return rc;
}
