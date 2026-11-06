#ifndef T64_DEMO_TOKENIZER_H
#define T64_DEMO_TOKENIZER_H
#include <stddef.h>
#include <stdint.h>
unsigned demo_tokenize(const uint8_t *,size_t,unsigned *,unsigned);
size_t demo_token_bytes(unsigned,const uint8_t **);
#endif
