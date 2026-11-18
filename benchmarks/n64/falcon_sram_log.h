#ifndef T64_FALCON_SRAM_LOG_H
#define T64_FALCON_SRAM_LOG_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    size_t length;
    bool truncated;
} falcon_sram_log_t;

/* Includes room for the terminator. Once full, preserve the complete prefix,
 * mark the stream invalid for parity, and never append a misleading DONE.
 * Return true only for a new failure, so the caller can persist that marker. */
static inline bool falcon_sram_log_append(falcon_sram_log_t *log, char *payload,
    size_t capacity, const char *fmt, va_list ap)
{
    static const char error[] = "T64BENCH,SMOL_ERROR,sram_log_truncated,0\n";
    if (log->truncated) return false;
    if (capacity < sizeof(error)) {
        log->length = 0;
        log->truncated = true;
        return true;
    }
    size_t room = capacity - log->length - (sizeof(error) - 1u);
    int n = vsnprintf(payload + log->length, room, fmt, ap);
    if (n >= 0 && (size_t)n < room) {
        log->length += (size_t)n;
        return false;
    }

    while (log->length && payload[log->length - 1u] != '\n') --log->length;
    memcpy(payload + log->length, error, sizeof(error));
    log->length += sizeof(error) - 1u;
    log->truncated = true;
    return true;
}

#endif
