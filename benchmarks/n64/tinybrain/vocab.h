#ifndef TENSOR64_TINYBRAIN_VOCAB_H
#define TENSOR64_TINYBRAIN_VOCAB_H

#include "tinybrain.h"

/* Index the little-endian GGUF string array. Return 0 on success. */
int tb_vocab_init(uint32_t first_string_offset);

/* tb_piece (declared in tinybrain.h) NUL-terminates on success and returns
 * the byte count before that terminator. Write by count: a fallback token
 * can contain NUL or a single byte of a multi-token UTF-8 sequence. Spaces
 * are preserved so the renderer can handle the start of the whole reply. */

#endif
