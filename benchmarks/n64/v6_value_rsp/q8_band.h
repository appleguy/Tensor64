#ifndef T64_Q8_BAND_H
#define T64_Q8_BAND_H

#include "q8_matvec.h"

enum { T64_Q8_BAND_ROWS = 64 };

struct t64_q8_band_input {
    struct t64_q8_input quantized;
    _Alignas(16) uint16_t alpha[T64_Q8_MAX_GROUPS];
    int alpha_shift;
#ifdef TB_MODEL_RSP_Q8_AUDIT
    const float *original;
#endif
};

void t64_q8_band_prepare(struct t64_q8_band_input *input, const float *src, unsigned cols,
                         unsigned alpha_limit);
int t64_q8_band_project(const uint8_t *weights, unsigned rows, unsigned cols,
                        unsigned weight_shift, const struct t64_q8_band_input *input, float *out);
void t64_q8_band_publish(void *weights, unsigned bytes);
void t64_q8_band_report(unsigned token);

void t64_q8_band_forget(void);

#endif
