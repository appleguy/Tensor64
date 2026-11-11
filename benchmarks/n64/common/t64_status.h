#ifndef T64_STATUS_H
#define T64_STATUS_H

#include <stdint.h>

/* Update only outside measured windows. Zero values mean unavailable. */
typedef struct {
    const char *phase;
    const char *reason;
    unsigned token, tokens, prompt, prompts;
    uint64_t last_ticks, total_ticks;
    unsigned measured_tokens;
    uint64_t pi_bytes;
    const char *verification;
} t64_status_data;

void t64_status_init(const char *rom, const char *sha8);
void t64_status_update(const t64_status_data *data);
void t64_status_idle(const char *park_time, const char *rom, const char *sha8, const char *result);
/* Best-effort exception display; no-op before display setup or after close. */
void t64_status_crash(const char *kind, int code, uint32_t epc);
/* Sends an SC64 screenshot outside timed windows; returns false without USB. */
int t64_status_screenshot(void);
void t64_status_close(void);

#endif
