#ifndef FALCON_W8_RUNTIME_PROMPT_PI_H
#define FALCON_W8_RUNTIME_PROMPT_PI_H
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    uint32_t base, extent, init_reads, init_bytes, encode_reads, encode_bytes;
} fw8_prompt_pi_stats;

/* Caller owns PI, has initialized DFS and must reject IDs on failure. */
bool fw8_encode_prompt1(uint32_t ids[14], fw8_prompt_pi_stats *stats);

/* Qualification fixture only. On success, ids contain the freshly encoded
 * control, which matched the same 14 bank IDs, and stats are available to the
 * caller's SRAM logger. Call with PI quiescent. */
bool fw8_runtime_prompt1(uint32_t *ids, unsigned count, fw8_prompt_pi_stats *stats);
#endif
