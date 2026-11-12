#ifndef T64_NEURAL_COMPOSER_SCORE_H
#define T64_NEURAL_COMPOSER_SCORE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { T64S_RATE = 24, T64S_VOICES = 4, T64S_HEADER_BYTES = 9,
       T64S_MAX_STEPS = 24 * 600 };
typedef struct {
    const uint8_t *rows;
    uint32_t nsteps;
} t64s_view_t;
/* Implemented only in planner-audition ROM builds (audition_evidence.c). */
#ifdef NC_AUDITION
void nc_audition_evidence(const t64s_view_t *score);
#else
#define nc_audition_evidence(score) ((void)0)
#endif
/* Validates exact size, magic, 4-voice codes; no allocations or mutable data. */
bool t64s_open(t64s_view_t *out, const uint8_t *data, size_t length);
/* Exact frame->step mapping with integer arithmetic, saturates at final row. */
uint32_t t64s_step_at(const t64s_view_t *score, uint64_t sample_frame,
                      uint32_t sample_rate);
const uint8_t *t64s_row(const t64s_view_t *score, uint32_t step);
#endif
