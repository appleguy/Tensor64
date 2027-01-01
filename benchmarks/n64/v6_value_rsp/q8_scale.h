#ifndef T64_Q8_SCALE_H
#define T64_Q8_SCALE_H

#include <stdint.h>
#include <string.h>

static inline float q8_head_half(uint16_t half)
{
    uint32_t magnitude = half & 0x7fffu;
    uint32_t sign = (uint32_t)(half & 0x8000u) << 16;
    if (magnitude < 0x0400u) {
        float value = magnitude * 0x1p-24f;
        return sign ? -value : value;
    }
    uint32_t bias = magnitude < 0x7c00u ? 0x38000000u : 0x70000000u;
    uint32_t bits = sign | ((magnitude << 13) + bias);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

#endif
