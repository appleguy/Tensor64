#ifndef FALCON_W8_RUNTIME_PROMPT_PI_H
#define FALCON_W8_RUNTIME_PROMPT_PI_H
#include <stdbool.h>
#include <stdint.h>

/* Qualification fixture only. On success, ids contain the freshly encoded
 * control, which matched the same 14 bank IDs. Call with PI quiescent. */
bool fw8_runtime_prompt1(uint32_t *ids, unsigned count);
#endif
