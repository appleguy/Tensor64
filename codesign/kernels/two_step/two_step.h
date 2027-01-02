/* CPU side of the two-step word scan: input codes, the shortlist, and the last exact check.
 * Layouts and programs: kernel.py and rescore.py. No transfers here; the guest owns them. */
#pragma once
#include <stdint.h>

enum { TWO_STEP_LIMIT = 1337, TWO_STEP_KEEP = 128 };

/* Input codes, biases and constants of the first pass: the first `bytes` of its data memory,
 * 64 and 4 bytes a group of 32 columns plus 16. Returns that size. */
unsigned two_step_first(int16_t *image, const float *x, unsigned cols);

/* Input codes of the second pass (cols of them). Returns the float value of one code step. */
float two_step_second(int16_t *code, const float *x, unsigned cols);

/* Largest error of a second-pass score. weight_sum and scale_sum are facts of the table (rescore.margin). */
int32_t two_step_margin(const int16_t *code, unsigned cols, double weight_sum, double scale_sum);

struct two_step_list { int32_t key[TWO_STEP_KEEP]; unsigned rows; };    /* a heap, least first */
void two_step_clear(struct two_step_list *);
/* Takes one launch's output (scores of 16 x blocks rows at out, flags at out + 256). Returns the threshold for the next launch. */
int two_step_offer(struct two_step_list *, const int16_t *out, unsigned blocks, unsigned first_row);
/* The kept rows, lowest first, so equal exact scores go to the lowest row as in a full scan. */
unsigned two_step_rows(const struct two_step_list *, uint16_t *row);
