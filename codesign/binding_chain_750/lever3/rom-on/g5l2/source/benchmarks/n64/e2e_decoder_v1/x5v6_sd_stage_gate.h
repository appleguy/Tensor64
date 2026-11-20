/* SOL10 experimental stage-boundary SD gate: also exercised by host C tests. */
#ifndef X5V6_SD_STAGE_GATE_H
#define X5V6_SD_STAGE_GATE_H
#include <stdbool.h>
static inline bool x5v6_stage_can_service(bool begin, bool scheduled, bool pending,
                                          bool held, bool dma_pending, bool failed) {
    return begin && scheduled && pending && held && !dma_pending && !failed;
}
#endif
