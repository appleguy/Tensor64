#include <stddef.h>

/* Candidate resident linear order: FP32 multiply then add, ascending K. */
void sco340_linear(const float *x, const float *w, float *y,
                   size_t experts, size_t tokens, size_t outputs, size_t k) {
    for (size_t e = 0; e < experts; ++e)
        for (size_t t = 0; t < tokens; ++t)
            for (size_t o = 0; o < outputs; ++o) {
                float sum = 0.0f;
                for (size_t i = 0; i < k; ++i)
                    sum = sum + x[(e * tokens + t) * k + i] *
                                w[(e * outputs + o) * k + i];
                y[(e * tokens + t) * outputs + o] = sum;
            }
}
