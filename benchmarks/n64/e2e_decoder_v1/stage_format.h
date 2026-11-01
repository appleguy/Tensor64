#ifndef T64_E2E_STAGE_FORMAT_H
#define T64_E2E_STAGE_FORMAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* Return false on any truncation; callers must not emit partial records. */
static bool e_format_stages(char *line, size_t cap, unsigned p, const char *scope,
                            unsigned tokens, const uint64_t *ticks) {
    int n = snprintf(line, cap, "T64BENCH,E2E_STAGES,p=%u,scope=%s,tokens=%u", p, scope, tokens);
    if (n < 0 || (size_t)n >= cap) return false;
    size_t used = (size_t)n;
    for (unsigned i = 0; i < S_NSTAGE; i++) {
        n = snprintf(line + used, cap - used, ",%s=%llu", e_stage_names[i],
                     (unsigned long long)ticks[i]);
        if (n < 0 || (size_t)n >= cap - used) return false;
        used += (size_t)n;
    }
    if (cap - used < 2) return false;
    line[used++] = '\n';
    line[used] = '\0';
    return true;
}

#endif
