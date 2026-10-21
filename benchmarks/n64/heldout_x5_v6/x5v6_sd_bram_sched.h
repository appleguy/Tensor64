/* Pure CDB3 SD->BRAM prefetch schedule. One sector per weight-DMA gap.
 * N+1 Engram rows are prefetched while token N streams >=8 weight DMAs.
 * SD register writes and BRAM copies happen only in gap, not in a PI DMA.
 * Gap 0: issue sector 0 before load 0. Gap g=1..7: copy sector g-1,
 * then issue sector g. Gap 8: copy sector 7. Consumer is token N+1 pass 1.
 * Physical source: docs/research_notes/2026-10-21_sd_pi_overlap_physical_results_v1.md */
#ifndef X5V6_SD_BRAM_SCHED_H
#define X5V6_SD_BRAM_SCHED_H
#include <stdbool.h>
#include <stdint.h>
enum { X5B_READS=8, X5B_MIN_LOADS=8 };
static inline bool x5b_schedule_valid(unsigned loads_per_token) {
    return loads_per_token >= X5B_MIN_LOADS;
}
static inline unsigned x5b_issue_gap(unsigned j) { return j; }
static inline unsigned x5b_copy_gap(unsigned j) { return j+1u; }
static inline bool x5b_gap_consistent(unsigned completed, unsigned copied, unsigned issued) {
    return completed <= X5B_READS && copied <= issued && issued <= X5B_READS &&
           (copied == completed || (completed && copied + 1u == completed)) &&
           (issued == copied || issued == copied + 1u);
}
#endif
