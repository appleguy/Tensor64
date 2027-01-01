#ifndef T64_Q8_WORD_SCAN_H
#define T64_Q8_WORD_SCAN_H

#include <stddef.h>
#include <stdint.h>

int t64_q8_word_scan(uint8_t *buffer, uint32_t offset, const float *state,
                     int (*read)(uint32_t, void *, size_t), int ids[2], float scores[2]);
void t64_q8_word_scan_report(unsigned token);
#ifdef TB_MODEL_RSP_Q8_PIECES
uint64_t t64_q8_scan_prepare_ticks(void);
#endif

#endif
