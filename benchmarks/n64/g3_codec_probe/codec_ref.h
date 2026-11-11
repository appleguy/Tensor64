#ifndef T64_G3_CODEC_REF_H
#define T64_G3_CODEC_REF_H
#include <stddef.h>
#include <stdint.h>
/* Returns 0 on success; the caller supplies a complete 1024-byte tile. */
int g3_lossless_tile_decode(const uint8_t *source, size_t source_bytes,
                            const uint8_t book[7], int raw, uint8_t output[1024]);
/* Output is 2048 signed centered values, each an even integer in [-8,6]. */
int g3_q3_tile_decode(const uint8_t *source, size_t source_bytes, int8_t output[2048]);
#endif
