#ifndef T64_E2E_PROBE_H
#define T64_E2E_PROBE_H
/* Per-stage state CRC probe for the e2e decoder.
 *
 * The staged e2e_core already calls e_stage_hook(stage, begin) around every
 * TICK stage. Setting e_stage_hook = e_probe_hook and arming e_probe_on for one
 * e_step emits one line per stage end over the debug channel, over every buffer
 * the CPU reads, so a host oracle and a physical ROM can be diffed stage by
 * stage. The v2 Engram block also calls e_probe_mark at its sub-steps.
 * Disarmed, the probe costs one branch per stage and changes no arithmetic.
 */
#include <stdint.h>

struct e_state_tag;
typedef struct e_state_tag e_state_probe;

/* Set by the driver once: the state the decoder is stepping. */
extern const void *e_probe_s;
extern unsigned e_probe_on;      /* arm for one e_step */
extern unsigned e_probe_prompt;  /* prompt index printed on every line */
extern unsigned e_engram_off;    /* runtime ablation: skip the v2 Engram block */

/* Prompt index (0-based) that runs with the Engram block skipped in probe builds. */
#ifndef X5V6_PROBE_ENGRAM_OFF_PROMPT
#define X5V6_PROBE_ENGRAM_OFF_PROMPT 3
#endif

/* Engram sub-step marks, emitted between stage lines when armed. */
enum { E_PM_ENG_PRE = 1, E_PM_ENG_Q, E_PM_ENG_GEMV, E_PM_ENG_NORM, E_PM_ENG_ADD };

void e_probe_hook(unsigned stage, unsigned begin);
void e_probe_mark(unsigned tag, const void *state);
void e_probe_done(void);         /* emits the line count; call after the step */

/* Call-site macro: expands to nothing unless the probe is compiled in. Keeping
 * it macro-shaped (not #if inside the function) leaves the staged opt-in
 * stripper in build_heldout_x5_v6.py able to pair its own #if/#else/#endif. */
#if X5V6_PROBE
#define E_PROBE_HOOK(stage, begin) do { if (e_probe_on) e_probe_hook((stage), (begin)); } while (0)
#else
#define E_PROBE_HOOK(stage, begin) ((void)0)
#endif

/* Implemented in e2e_probe.c (device: debugf, host: stderr). */
void e_probe_emit(unsigned prompt, unsigned pos, unsigned stage, uint32_t crc24);
void e_probe_emit_kv(unsigned prompt, unsigned pos, uint32_t crc24);
void e_probe_emit_mark(unsigned prompt, unsigned pos, unsigned tag, uint32_t crc24);
void e_probe_emit_done(unsigned prompt, unsigned count);

#endif
