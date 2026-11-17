#ifndef T64_HOST_N64_MATH_H
#define T64_HOST_N64_MATH_H

#include <stdbool.h>
#include <stdint.h>

float t64_n64_expf(float x);
float t64_n64_log1pf(float x);
bool t64_n64_falcon_rope(float theta, uint32_t i, uint32_t pos,
    float *cos_out, float *sin_out);

#endif
