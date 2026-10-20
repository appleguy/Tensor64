#ifndef TENSOR64_SOL7_LAYOUT_H
#define TENSOR64_SOL7_LAYOUT_H
#include <stdint.h>
int sol7_repack(uint8_t *dst, const uint8_t *src, unsigned rows, unsigned cols);
int sol7_byte_code(const uint8_t *dst, unsigned rows, unsigned r, unsigned c);
int sol7_preprocess_act(const int16_t *act, int16_t even[32], int16_t hi[32], int16_t lo[32]);
#endif
