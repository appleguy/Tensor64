#ifndef T64_RSP_MULTIPOS_Q6_MAILBOX_WIRE_H
#define T64_RSP_MULTIPOS_Q6_MAILBOX_WIRE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    T64Q6_MBOX_VERSION = 2,
    T64Q6_MBOX_SEQUENCE = 2,
    T64Q6_MBOX_BYTES = 192,
    T64Q6_MBOX_WORDS = 48,
    T64Q6_MBOX_SRAM = 0x08000000u,
    T64Q6_MBOX_SDRAM = 0x13F00000u,
    T64Q6_MBOX_STATUS_COMPLETE = 1u << 0,
    T64Q6_MBOX_STATUS_OUTPUTS_MATCHED = 1u << 1,
    T64Q6_MBOX_STATUS_FIXTURES_COMPLETE = 1u << 2,
    T64Q6_MBOX_STATUS_SCHEDULES_COMPLETE = 1u << 3,
    T64Q6_MBOX_STATUS_SUCCESS = 0x0Fu,
    T64Q6_MBOX_FAIL_NONE = 0,
    T64Q6_MBOX_FAIL_ORACLE = 1,
    T64Q6_MBOX_FAIL_CANDIDATE = 2,
    T64Q6_MBOX_FAIL_INCOMPLETE = 3,
    T64Q6_MBOX_FAIL_OUTPUT_DIGEST = 4,
    T64Q6_MBOX_FAIL_SC64_CONFIG = 5,
};

typedef struct {
    uint32_t median_ticks[4][3]; /* M=1/2/4/8; schedules A/S/N */
    uint32_t output_digest[4][3]; /* FNV-1a over the four fixture sample hashes */
    uint32_t cp0_count;
    uint32_t sample_count;
    uint32_t status_flags;
    uint32_t failure_code;
} t64q6_mailbox_summary_t;

static inline void t64q6mb_put32(uint8_t *record, unsigned word, uint32_t value)
{
    const unsigned offset = word * 4u;
    record[offset] = (uint8_t)(value >> 24);
    record[offset + 1u] = (uint8_t)(value >> 16);
    record[offset + 2u] = (uint8_t)(value >> 8);
    record[offset + 3u] = (uint8_t)value;
}

static inline uint32_t t64q6mb_get32(const uint8_t *record, unsigned word)
{
    const unsigned offset = word * 4u;
    return ((uint32_t)record[offset] << 24) |
           ((uint32_t)record[offset + 1u] << 16) |
           ((uint32_t)record[offset + 2u] << 8) |
           (uint32_t)record[offset + 3u];
}

static inline uint32_t t64q6mb_fnv_update(uint32_t hash, uint8_t byte)
{
    return (hash ^ byte) * 16777619u;
}

static inline uint32_t t64q6mb_fnv1a(const uint8_t *bytes, size_t count)
{
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < count; ++i) hash = t64q6mb_fnv_update(hash, bytes[i]);
    return hash;
}

static inline uint32_t t64q6mb_hash_i32_be(const int32_t *values, size_t count)
{
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t value = (uint32_t)values[i];
        hash = t64q6mb_fnv_update(hash, (uint8_t)(value >> 24));
        hash = t64q6mb_fnv_update(hash, (uint8_t)(value >> 16));
        hash = t64q6mb_fnv_update(hash, (uint8_t)(value >> 8));
        hash = t64q6mb_fnv_update(hash, (uint8_t)value);
    }
    return hash;
}

static inline uint32_t t64q6mb_aggregate_hashes(const uint32_t fixture_hashes[4])
{
    uint32_t hash = 2166136261u;
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t value = fixture_hashes[i];
        hash = t64q6mb_fnv_update(hash, (uint8_t)(value >> 24));
        hash = t64q6mb_fnv_update(hash, (uint8_t)(value >> 16));
        hash = t64q6mb_fnv_update(hash, (uint8_t)(value >> 8));
        hash = t64q6mb_fnv_update(hash, (uint8_t)value);
    }
    return hash;
}

static inline void t64q6mb_build(uint8_t record[T64Q6_MBOX_BYTES], uint32_t target,
                                 const t64q6_mailbox_summary_t *summary)
{
    static const unsigned m_values[] = { 1, 2, 4, 8 };
    for (unsigned i = 0; i < T64Q6_MBOX_BYTES; ++i) record[i] = 0;

    t64q6mb_put32(record, 0, 0x5436344Du); /* T64M */
    t64q6mb_put32(record, 1, 0x424F5831u); /* BOX1 */
    t64q6mb_put32(record, 2, T64Q6_MBOX_VERSION);
    t64q6mb_put32(record, 3, T64Q6_MBOX_SEQUENCE);
    t64q6mb_put32(record, 4, target);
    t64q6mb_put32(record, 5, T64Q6_MBOX_BYTES);
    t64q6mb_put32(record, 6, summary->cp0_count);
    t64q6mb_put32(record, 7, 0xA5A55A5Au);
    t64q6mb_put32(record, 8, 0x13579BDFu);
    t64q6mb_put32(record, 9, 0x2468ACE0u);
    t64q6mb_put32(record, 10, T64Q6_MBOX_SEQUENCE ^ 0xC0DEC0DEu);
    t64q6mb_put32(record, 11, 0xFFFFFFFFu - T64Q6_MBOX_SEQUENCE);
    t64q6mb_put32(record, 12, (summary->status_flags & 0x0Fu) |
                  ((summary->sample_count & 0xFFu) << 4) |
                  ((summary->failure_code & 0xFFu) << 12));
    t64q6mb_put32(record, 13, 0xFFFFFFFFu); /* USB status unavailable on guest write. */
    t64q6mb_put32(record, 14, 0x53435632u); /* SCv2 */
    t64q6mb_put32(record, 15, 0x54424C32u); /* TBL2 four-row envelope */

    for (unsigned i = 0; i < 4; ++i) {
        const unsigned base = 16u + i * 7u;
        t64q6mb_put32(record, base, m_values[i]);
        t64q6mb_put32(record, base + 1u, summary->median_ticks[i][0]);
        t64q6mb_put32(record, base + 2u, summary->median_ticks[i][1]);
        t64q6mb_put32(record, base + 3u, summary->median_ticks[i][2]);
        t64q6mb_put32(record, base + 4u, summary->output_digest[i][0]);
        t64q6mb_put32(record, base + 5u, summary->output_digest[i][1]);
        t64q6mb_put32(record, base + 6u, summary->output_digest[i][2]);
    }
    t64q6mb_put32(record, 44, 4u);
    t64q6mb_put32(record, 45, 1u); /* raw CP0 Count ticks */
    t64q6mb_put32(record, 46, 0x51364D31u); /* Q6M1 payload schema */
    t64q6mb_put32(record, 47, t64q6mb_fnv1a(record, T64Q6_MBOX_BYTES - 4u));
}

#endif
