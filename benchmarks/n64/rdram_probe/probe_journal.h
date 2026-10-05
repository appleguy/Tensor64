#ifndef T64_RDRAM_PROBE_JOURNAL_H
#define T64_RDRAM_PROBE_JOURNAL_H

#include <stdbool.h>
#include <stdint.h>

typedef enum {
    T64_RDRAM_JOURNAL_NONE = 0,
    T64_RDRAM_JOURNAL_BOOT = 1,
    T64_RDRAM_JOURNAL_BASELINE_BEGIN = 2,
    T64_RDRAM_JOURNAL_BASELINE_PASS = 3,
    T64_RDRAM_JOURNAL_BASELINE_FAIL = 4,
    T64_RDRAM_JOURNAL_ARMED = 5,
    T64_RDRAM_JOURNAL_CANDIDATE_BEGIN = 6,
    T64_RDRAM_JOURNAL_CANDIDATE_PASS = 7,
    T64_RDRAM_JOURNAL_CANDIDATE_FAIL = 8,
    T64_RDRAM_JOURNAL_RESTORE_FAIL = 9,
    T64_RDRAM_JOURNAL_DONE = 10,
} t64_rdram_journal_stage_t;

typedef struct {
    uint32_t sequence;
    t64_rdram_journal_stage_t stage;
    uint32_t baseline_latency_reg;
    uint32_t candidate_latency_reg;
    uint32_t candidate_index;
    uint32_t candidate_count;
    uint32_t detail0;
    uint32_t detail1;
} t64_rdram_journal_entry_t;

void t64_rdram_journal_init(void);
bool t64_rdram_journal_write(const t64_rdram_journal_entry_t *entry);

#endif
