#ifndef T64_RDRAM_RAS_RECORD_FORMAT_H
#define T64_RDRAM_RAS_RECORD_FORMAT_H

#include <inttypes.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

/* libdragon's target stdio uses a 1024-byte BUFSIZ; ordinary debugf output is
 * forwarded in USB transfer chunks, so keep each record within that bound. */
#define T64_RAS_RECORD_BUFFER_SIZE BUFSIZ

#define T64_RAS_META_FORMAT \
    "T64RAS,META,schema=t64_rdram_ras_write_v3,pak=%u,build_id=%s,candidate=pak_explicit_restore_4_to_2" \
    ",boot_fields=1/7/10/4,stage_sense_fields=1/2/10/4,stage_irest_fields=1/2/2/4" \
    ",candidate_fields=1/2/2/2,retention_policy=new_candidate_only,candidate_dwell_ms=1000/10000/60000" \
    ",boot_control_dwell_ms=0,stage_dwell_ms=0,boot_ras=%08" PRIx32 ",stage_sense_ras=%08" PRIx32 \
    ",stage_irest_ras=%08" PRIx32 ",candidate_ras=%08" PRIx32 ",count_hz=%u,memory_size=%" PRIu32 \
    ",mi_version=%08" PRIx32 ",ri_select=%08" PRIx32 ",ri_refresh=%08" PRIx32 \
    ",ri_latency=%08" PRIx32 ",vi_control=%08" PRIx32 ",reps=%u/%u\n"

typedef enum {
    T64_RAS_RECORD_OK = 0,
    T64_RAS_RECORD_FORMAT_ERROR,
    T64_RAS_RECORD_TOO_LONG,
    T64_RAS_RECORD_MISSING_NEWLINE,
    T64_RAS_RECORD_EMBEDDED_NEWLINE,
} t64_ras_record_status;

static inline t64_ras_record_status t64_ras_vformat_record(
    char *buffer, size_t capacity, size_t *length, const char *format, va_list args)
{
    if (length) *length = 0;
    if (!buffer || !format || capacity == 0) return T64_RAS_RECORD_FORMAT_ERROR;

    int written = vsnprintf(buffer, capacity, format, args);
    if (written < 0) {
        buffer[0] = '\0';
        return T64_RAS_RECORD_FORMAT_ERROR;
    }
    if ((size_t)written >= capacity) {
        buffer[0] = '\0';
        return T64_RAS_RECORD_TOO_LONG;
    }
    if (written == 0 || buffer[written - 1] != '\n') {
        buffer[0] = '\0';
        return T64_RAS_RECORD_MISSING_NEWLINE;
    }
    if (memchr(buffer, '\n', (size_t)written - 1) != NULL) {
        buffer[0] = '\0';
        return T64_RAS_RECORD_EMBEDDED_NEWLINE;
    }

    if (length) *length = (size_t)written;
    return T64_RAS_RECORD_OK;
}

static inline t64_ras_record_status t64_ras_format_record(
    char *buffer, size_t capacity, size_t *length, const char *format, ...)
    __attribute__((format(printf, 4, 5)));

static inline t64_ras_record_status t64_ras_format_record(
    char *buffer, size_t capacity, size_t *length, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    t64_ras_record_status status = t64_ras_vformat_record(buffer, capacity, length, format, args);
    va_end(args);
    return status;
}

#endif
