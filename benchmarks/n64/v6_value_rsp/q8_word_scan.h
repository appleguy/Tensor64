#ifndef T64_Q8_WORD_SCAN_H
#define T64_Q8_WORD_SCAN_H

#include <stddef.h>
#include <stdint.h>

int t64_q8_word_scan(uint8_t *buffer, uint32_t offset, const float *state,
                     int (*read)(uint32_t, void *, size_t), int ids[2], float scores[2]);
void t64_q8_word_scan_report(unsigned token);
#ifdef TB_Q8_SCAN_COMPACT
int t64_q8_word_shortlist(const float *state, uint16_t *rows);
void t64_q8_word_gather_report(uint64_t gather, uint64_t score);
#ifdef TB_Q8_SCAN_RESCORE
int t64_q8_word_rescore(const float *state, const uint8_t *landings, uint32_t offset,
                       const uint16_t *rows, unsigned slot_bytes, uint8_t *check);
#endif
#endif
#ifdef TB_MODEL_RSP_Q8_PIECES
uint64_t t64_q8_scan_prepare_ticks(void);
#endif

#endif
