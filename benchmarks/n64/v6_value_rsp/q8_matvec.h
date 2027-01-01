#ifndef T64_Q8_MATVEC_H
#define T64_Q8_MATVEC_H

#include <stdint.h>

enum { T64_Q8_GROUP_COLUMNS = 32, T64_Q8_MAX_GROUPS = 24 };

struct t64_q8_input {
    _Alignas(16) int16_t codes[T64_Q8_MAX_GROUPS][T64_Q8_GROUP_COLUMNS];
    float scales[T64_Q8_MAX_GROUPS];
};

void t64_q8_prepare(struct t64_q8_input *dst, const float *src, unsigned groups);
void t64_q8_project(const uint8_t *weights, unsigned rows, unsigned groups,
                    const struct t64_q8_input *input, float *const *out,
                    unsigned positions);

#endif
