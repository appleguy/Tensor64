#include <assert.h>

#define main probe_main
#include "quant_probe.c"
#undef main

static float weighted_error(const uint8_t *original, const uint8_t *candidate,
                            const float *importance)
{
    float result = 0;
    for (int j = 0; j < GROUP; ++j) {
        float diff = scale_of(original) * (int8_t)original[2 + j]
                   - scale_of(candidate) * (int8_t)candidate[2 + j];
        result += importance[j] * diff * diff;
    }
    return result;
}

int main(void)
{
    uint8_t original[BLOCK] = {0, 0xbc}; /* negative FP16 unit scale */
    uint8_t standard[BLOCK], weighted[BLOCK], zero[BLOCK] = {0};
    float importance[GROUP];
    for (int j = 0; j < GROUP; ++j) {
        original[2 + j] = (uint8_t)(j * 8 - 128);
        importance[j] = j ? 2.0f : 0.01f;
    }
    for (int bits = 4; bits <= 7; ++bits) {
        int limit = (1 << (bits - 1)) - 1;
        memcpy(standard, original, sizeof(standard));
        memcpy(weighted, original, sizeof(weighted));
        requantize(standard, limit, NULL);
        requantize(weighted, limit, importance);
        requantize(zero, limit, importance);
        assert(scale_of(standard) > 0 && scale_of(weighted) > 0);
        assert((int8_t)standard[2] == limit);
        assert(weighted_error(original, weighted, importance)
               <= weighted_error(original, standard, importance));
        for (int j = 0; j < GROUP; ++j) {
            assert(abs((int8_t)standard[2 + j]) <= limit);
            assert(abs((int8_t)weighted[2 + j]) <= limit);
            assert(zero[2 + j] == 0);
        }
    }
    return 0;
}
