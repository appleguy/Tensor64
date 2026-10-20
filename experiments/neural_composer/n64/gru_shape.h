#ifndef T64_COMPOSER_GRU_SHAPE_H
#define T64_COMPOSER_GRU_SHAPE_H
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#define T64_GRU_H 128
#define T64_GRU_EMBED 64
#define T64_GRU_GATES 3
#define T64_GRU_CLASSES 512
#define T64_GRU_PARAM_COUNT (T64_GRU_GATES*T64_GRU_H*(T64_GRU_EMBED+T64_GRU_H) + T64_GRU_GATES*T64_GRU_H*(T64_GRU_H+T64_GRU_H) + T64_GRU_CLASSES*T64_GRU_H)
typedef struct {
    int8_t *weights;
    int8_t hidden[2][T64_GRU_H];
    uint32_t steps;
    uint32_t checksum;
} t64_gru_shape_t;
bool t64_gru_shape_init(t64_gru_shape_t *s, int8_t *weight_arena,
                        size_t weight_arena_bytes, uint32_t seed);
void t64_gru_shape_step(t64_gru_shape_t *s, const uint8_t row[4]);
#endif
