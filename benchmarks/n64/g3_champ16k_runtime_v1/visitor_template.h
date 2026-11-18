#ifndef T64_VISITOR_TEMPLATE_H
#define T64_VISITOR_TEMPLATE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef VISITOR_VOCAB_CFG
#define VISITOR_VOCAB_CFG 16384
#endif
enum { VISITOR_CONTEXT = 256, VISITOR_VOCAB = VISITOR_VOCAB_CFG };
/* Values must come from the tokenizer-bound template/ID map, never from the
 * older G1 tokenizer. encode_text must disable special-token recognition. */
typedef struct {
    unsigned bos, eos, eot, pad, system, user, assistant, think_start, think_end;
} visitor_controls;
typedef unsigned (*visitor_encode_text)(const uint8_t *, size_t, unsigned *, unsigned);
/* Output is unchanged on failure.  For P consumed prompt tokens, the decoder
 * can emit at most 257-P outputs: the first output uses the final prompt token. */
bool visitor_chat_prefix(const visitor_controls *, visitor_encode_text,
                         const uint8_t *system, size_t system_n,
                         const uint8_t *user, size_t user_n,
                         unsigned requested_output, unsigned *out,
                         unsigned *out_count, unsigned *output_limit);
#endif
