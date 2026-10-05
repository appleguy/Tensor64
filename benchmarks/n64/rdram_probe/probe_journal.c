#include "probe_journal.h"

#include <libdragon.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define JOURNAL_CART_ADDR (UINT32_C(0x08000000) + UINT32_C(0x00007CE0))
/* 0x7CE0 is the shared Tensor64 probe-journal trailer slot. */
#define JOURNAL_BYTES 64u
#define JOURNAL_MAGIC UINT32_C(0x5436524A) /* T6RJ */
#define JOURNAL_VERSION UINT32_C(1)

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t sequence;
    uint32_t stage;
    uint32_t baseline_latency_reg;
    uint32_t candidate_latency_reg;
    uint32_t candidate_index;
    uint32_t candidate_count;
    uint32_t detail0;
    uint32_t detail1;
    uint32_t ticks;
    uint32_t crc32;
    uint8_t reserved[JOURNAL_BYTES - 48u];
} t64_rdram_journal_wire_t;

static uint32_t journal_sequence;

static uint32_t crc32_bytes(const uint8_t *data, size_t size)
{
    uint32_t crc = UINT32_MAX;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (UINT32_C(0xEDB88320) &
                (uint32_t)-(int32_t)(crc & 1u));
    }
    return ~crc;
}

void t64_rdram_journal_init(void)
{
    journal_sequence = 0;
}

bool t64_rdram_journal_write(const t64_rdram_journal_entry_t *entry)
{
    if (!entry)
        return false;

    t64_rdram_journal_wire_t wire __attribute__((aligned(16)));
    memset(&wire, 0, sizeof(wire));
    wire.magic = JOURNAL_MAGIC;
    wire.version = JOURNAL_VERSION;
    wire.sequence = ++journal_sequence;
    wire.stage = (uint32_t)entry->stage;
    wire.baseline_latency_reg = entry->baseline_latency_reg;
    wire.candidate_latency_reg = entry->candidate_latency_reg;
    wire.candidate_index = entry->candidate_index;
    wire.candidate_count = entry->candidate_count;
    wire.detail0 = entry->detail0;
    wire.detail1 = entry->detail1;
    wire.ticks = TICKS_READ();
    wire.crc32 = crc32_bytes((const uint8_t *)&wire,
        offsetof(t64_rdram_journal_wire_t, crc32));

    data_cache_hit_writeback(&wire, sizeof(wire));
    dma_write_raw_async(&wire, JOURNAL_CART_ADDR, sizeof(wire));
    dma_wait();
    return true;
}
