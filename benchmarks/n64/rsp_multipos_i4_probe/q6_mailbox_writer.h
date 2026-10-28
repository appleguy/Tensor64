#ifndef T64_RSP_MULTIPOS_Q6_MAILBOX_WRITER_H
#define T64_RSP_MULTIPOS_Q6_MAILBOX_WRITER_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <libdragon.h>
#include "q6_mailbox_wire.h"
#include "../sc64aux.h"

enum {
    T64Q6_SC64_SCR = 0x1FFF0000u,
    T64Q6_SC64_DATA0 = 0x1FFF0004u,
    T64Q6_SC64_DATA1 = 0x1FFF0008u,
    T64Q6_SC64_KEY = 0x1FFF0010u,
    T64Q6_SC64_KEY_UNLOCK_1 = 0x5F554E4Cu,
    T64Q6_SC64_KEY_UNLOCK_2 = 0x4F434B5Fu,
    T64Q6_SC64_CONFIG_SET = 'C',
    T64Q6_SC64_CFG_ROM_WRITE_ENABLE = 1u,
    T64Q6_SC64_CMD_BUSY = 1u << 31,
    T64Q6_SC64_CMD_ERROR = 1u << 30,
};

static uint8_t t64q6_mailbox_record[T64Q6_MBOX_BYTES] __attribute__((aligned(16)));
static uint8_t t64q6_previous_sram_record[T64Q6_MBOX_BYTES] __attribute__((aligned(16)));
static uint8_t t64q6_previous_sdram_record[T64Q6_MBOX_BYTES] __attribute__((aligned(16)));
static uint8_t t64q6_readback_sram_record[T64Q6_MBOX_BYTES] __attribute__((aligned(16)));
static uint8_t t64q6_readback_sdram_record[T64Q6_MBOX_BYTES] __attribute__((aligned(16)));

static bool t64q6mb_set_rom_write(bool enabled, uint32_t *previous)
{
    io_write(T64Q6_SC64_KEY, 0u);
    io_write(T64Q6_SC64_KEY, T64Q6_SC64_KEY_UNLOCK_1);
    io_write(T64Q6_SC64_KEY, T64Q6_SC64_KEY_UNLOCK_2);
    io_write(T64Q6_SC64_DATA0, T64Q6_SC64_CFG_ROM_WRITE_ENABLE);
    io_write(T64Q6_SC64_DATA1, enabled ? 1u : 0u);
    io_write(T64Q6_SC64_SCR, T64Q6_SC64_CONFIG_SET);

    const uint32_t start = TICKS_READ();
    uint32_t status;
    do {
        status = io_read(T64Q6_SC64_SCR);
        if (!(status & T64Q6_SC64_CMD_BUSY)) break;
        sc64aux_poll();
    } while ((uint32_t)(TICKS_READ() - start) < TICKS_FROM_MS(250));

    if (status & (T64Q6_SC64_CMD_BUSY | T64Q6_SC64_CMD_ERROR)) return false;
    if (previous) *previous = io_read(T64Q6_SC64_DATA1) & 1u;
    return true;
}

static bool t64q6mb_write_sram(const uint8_t record[T64Q6_MBOX_BYTES])
{
    data_cache_hit_writeback((void *)record, T64Q6_MBOX_BYTES);
    dma_write_raw_async((void *)record, T64Q6_MBOX_SRAM, T64Q6_MBOX_BYTES);
    dma_wait();
    return true;
}

static bool t64q6mb_write_sdram(const uint8_t record[T64Q6_MBOX_BYTES])
{
    uint32_t previous = 0;
    if (!t64q6mb_set_rom_write(true, &previous)) return false;

    data_cache_hit_writeback((void *)record, T64Q6_MBOX_BYTES);
    dma_write((void *)record, T64Q6_MBOX_SDRAM, T64Q6_MBOX_BYTES);
    dma_wait();
    return t64q6mb_set_rom_write(previous != 0, NULL);
}

static void t64q6mb_read_sram(uint8_t record[T64Q6_MBOX_BYTES])
{
    data_cache_hit_writeback_invalidate(record, T64Q6_MBOX_BYTES);
    dma_read_raw_async(record, T64Q6_MBOX_SRAM, T64Q6_MBOX_BYTES);
    dma_wait();
    data_cache_hit_invalidate(record, T64Q6_MBOX_BYTES);
}

static void t64q6mb_read_sdram(uint8_t record[T64Q6_MBOX_BYTES])
{
    data_cache_hit_writeback_invalidate(record, T64Q6_MBOX_BYTES);
    dma_read(record, T64Q6_MBOX_SDRAM, T64Q6_MBOX_BYTES);
    dma_wait();
    data_cache_hit_invalidate(record, T64Q6_MBOX_BYTES);
}

static bool t64q6mb_write_both(const t64q6_mailbox_summary_t *summary)
{
    t64q6mb_build(t64q6_mailbox_record, T64Q6_MBOX_SRAM, summary);
    if (!t64q6mb_write_sram(t64q6_mailbox_record)) return false;
    t64q6mb_build(t64q6_mailbox_record, T64Q6_MBOX_SDRAM, summary);
    if (!t64q6mb_write_sdram(t64q6_mailbox_record)) return false;

    t64q6mb_read_sram(t64q6_readback_sram_record);
    t64q6mb_read_sdram(t64q6_readback_sdram_record);
    t64q6mb_build(t64q6_mailbox_record, T64Q6_MBOX_SRAM, summary);
    if (memcmp(t64q6_readback_sram_record, t64q6_mailbox_record,
               T64Q6_MBOX_BYTES) != 0)
        return false;
    t64q6mb_build(t64q6_mailbox_record, T64Q6_MBOX_SDRAM, summary);
    return memcmp(t64q6_readback_sdram_record, t64q6_mailbox_record,
                  T64Q6_MBOX_BYTES) == 0;
}

static bool t64q6mb_begin_run(t64q6_mailbox_summary_t *summary)
{
    t64q6mb_read_sram(t64q6_previous_sram_record);
    t64q6mb_read_sdram(t64q6_previous_sdram_record);

    if (!t64q6mb_next_run_token(t64q6_previous_sram_record,
                                t64q6_previous_sdram_record,
                                &summary->run_token))
        return false;
    summary->sample_count = 0;
    summary->status_flags = 0;
    summary->failure_code = T64Q6_MBOX_FAIL_INCOMPLETE;
    /* Advance past both saved copies and prove the incomplete generation is
       present in both targets before any probe work or START record. */
    return t64q6mb_write_both(summary);
}

static bool t64q6mb_write_sram_failure(const t64q6_mailbox_summary_t *summary,
                                       uint32_t failure_code)
{
    t64q6_mailbox_summary_t failed = *summary;
    failed.status_flags = 0;
    failed.failure_code = failure_code;
    t64q6mb_build(t64q6_mailbox_record, T64Q6_MBOX_SRAM, &failed);
    return t64q6mb_write_sram(t64q6_mailbox_record);
}

#endif
