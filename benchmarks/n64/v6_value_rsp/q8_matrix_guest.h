#ifndef T64_Q8_MATRIX_GUEST_H
#define T64_Q8_MATRIX_GUEST_H

#include <stdbool.h>
#include <stdint.h>

struct t64_q8_band_input;

int t64_q8_matrix_project(const uint8_t *weights, unsigned rows, unsigned cols,
                          unsigned weight_shift, unsigned alpha_limit, unsigned positions,
                          const float *const *input, float *const *output
#ifdef TB_MODEL_Q8_REUSE
                          , const struct t64_q8_band_input *const *prepared
#endif
#ifdef TB_MODEL_RSP_Q8_PIECES
                          , int (*publish)(void *, unsigned
#ifdef TB_Q8_ASYNC_EXTRAS
                                           , bool
#endif
                                           ), void *stream
#endif
#ifdef TB_GATE_UP_PREFETCH
                          , int (*publish_next)(void)
#endif
                          );
void t64_q8_matrix_report(unsigned token);
#ifdef TB_MODEL_RSP_Q8_PIECES
uint64_t t64_q8_matrix_prepare_ticks(void);
#endif

void t64_q8_matrix_forget(void);

#endif
