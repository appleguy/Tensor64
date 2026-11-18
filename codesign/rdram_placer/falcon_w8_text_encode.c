/* Raw UTF-8 text -> Falcon IDs: fw8_text_segment + cart BPE. Off by default. */
#include "falcon_w8_text.h"
#include "visitor_cart_reader.h"

unsigned fw8_bpe_segment(visitor_cart *cart, const uint8_t *bytes, unsigned count,
                         uint32_t *output, unsigned capacity);

/* Returns FW8_TEXT_OK or an error; *count is 0 on error (partial IDs are not reported). */
int fw8_text_encode(visitor_cart *cart, const uint8_t *text, unsigned n,
                    uint32_t *ids, unsigned cap, unsigned *count) {
    fw8_span spans[FW8_TEXT_MAX_BYTES];
    unsigned ns, used = 0;
    if (!count) return FW8_TEXT_ARGS;
    *count = 0;
    int rc = fw8_text_segment(text, n, spans, FW8_TEXT_MAX_BYTES, &ns);
    if (rc) return rc;
    if (!ids && cap) return FW8_TEXT_ARGS;
    for (unsigned i = 0; i < ns; ++i) {
        if (spans[i].literal >= 0) {
            if (used >= cap) return FW8_TEXT_SPAN_CAP;
            ids[used++] = (uint32_t)spans[i].literal;
            continue;
        }
        uint32_t tmp[512];
        unsigned got = spans[i].len > 512 ? 0 : fw8_bpe_segment(cart, text + spans[i].start, spans[i].len, tmp, 512);
        if (!got || got > cap - used) return FW8_TEXT_SPAN_CAP;
        for (unsigned j = 0; j < got; ++j) ids[used++] = tmp[j];
    }
    *count = used;
    return FW8_TEXT_OK;
}
