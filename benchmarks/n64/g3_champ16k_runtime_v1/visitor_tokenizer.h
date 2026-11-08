#ifndef T64_VISITOR_TOKENIZER_H
#define T64_VISITOR_TOKENIZER_H
#include <stddef.h>
#include <stdint.h>
/* Returns zero on non-ASCII/NUL, overflow, empty input, or tokenizer failure. */
unsigned visitor_encode_ascii(const uint8_t *, size_t, unsigned *, unsigned);
#endif
