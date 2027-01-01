#ifndef T64_Q8_MATRIX_GUEST_H
#define T64_Q8_MATRIX_GUEST_H

#include <stdint.h>

int t64_q8_matrix_project(const uint8_t *weights, unsigned rows, unsigned cols,
                          unsigned weight_shift, unsigned alpha_limit, unsigned positions,
                          const float *const *input, float *const *output);
void t64_q8_matrix_report(unsigned token);

void t64_q8_matrix_forget(void);

#endif
