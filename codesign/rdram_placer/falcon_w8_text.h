/* Bounded Falcon text segmentation: UTF-8 validation, literal-first added-token
 * match, Punctuation(Contiguous), the Falcon Split regex, then ASCII-digit isolation.
 * No heap, no globals mutated, no cart dependency. Off by default (not linked into any ROM). */
#ifndef FALCON_W8_TEXT_H
#define FALCON_W8_TEXT_H
#include <stdint.h>

enum { FW8_TEXT_MAX_BYTES = 1024 };
enum { FW8_TEXT_OK = 0, FW8_TEXT_BAD_UTF8 = 1, FW8_TEXT_TOO_LONG = 2, FW8_TEXT_SPAN_CAP = 3,
       FW8_TEXT_ARGS = 4 };

typedef struct {
    uint32_t start, len; /* byte range in the input */
    int64_t literal;     /* added-token id, or -1 for a span to BPE */
} fw8_span;

/* Parse only after validating all UTF-8. A visitor returns nonzero to
 * continue; zero stops with FW8_TEXT_SPAN_CAP. It may observe prior valid
 * spans on a visitor failure. Text must stay unchanged for the entire call. */
typedef int (*fw8_span_visitor)(void *arg, unsigned start, unsigned len, int64_t literal);
int fw8_text_visit(const uint8_t *text, unsigned n, fw8_span_visitor visit, void *arg);

/* On FW8_TEXT_OK, *count spans cover the input exactly, in order. Never truncates. */
int fw8_text_segment(const uint8_t *text, unsigned n, fw8_span *out, unsigned cap, unsigned *count);
#endif
