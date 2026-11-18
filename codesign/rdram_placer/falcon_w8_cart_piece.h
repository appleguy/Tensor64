#ifndef FALCON_W8_CART_PIECE_H
#define FALCON_W8_CART_PIECE_H

#include <stdbool.h>
#include <stdint.h>

enum { FW8_VOCAB = 32768, FW8_PIECE_MAX = 256, FW8_DISPLAY_LEGACY = 48 };
typedef bool (*fw8_cart_read)(void *, uint32_t, void *, uint32_t);
typedef struct {
    fw8_cart_read read;
    void *opaque;
    uint32_t base, logical, extent;
} fw8_cart;

/* The asset starts on a 16-byte-aligned PI address and includes tail padding to
 * that alignment. The callback synchronously fills a 16-byte-aligned bounce
 * buffer from a 16-byte-aligned address and length. It owns PI/cache handling. */
bool fw8_cart_init(fw8_cart *, fw8_cart_read, void *, uint32_t base, uint32_t bytes);
bool fw8_cart_piece(const fw8_cart *, uint32_t id, uint8_t *dst, uint32_t cap, uint32_t *size);

#endif
