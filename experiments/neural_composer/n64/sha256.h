#ifndef T64_NEURAL_COMPOSER_SHA256_H
#define T64_NEURAL_COMPOSER_SHA256_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t block[64];
    size_t block_bytes;
} nc_sha256_ctx;

void nc_sha256_init(nc_sha256_ctx *ctx);
void nc_sha256_update(nc_sha256_ctx *ctx, const void *data, size_t bytes);
void nc_sha256_final(nc_sha256_ctx *ctx, uint8_t digest[32]);
void nc_sha256_hex(const uint8_t digest[32], char output[65]);

#endif
