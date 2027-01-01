#ifndef T64_Q8_PLAIN_RSP_H
#define T64_Q8_PLAIN_RSP_H

#include <libdragon.h>

static inline void t64_q8_rsp_start(void)
{
    *SP_PC = 0;
    MEMORY_BARRIER();
    *SP_STATUS = SP_WSTATUS_CLEAR_HALT | SP_WSTATUS_CLEAR_BROKE |
                 SP_WSTATUS_CLEAR_INTR | SP_WSTATUS_CLEAR_INTR_BREAK;
}

static inline bool t64_q8_rsp_wait(void)
{
    const unsigned mask = SP_STATUS_HALTED | SP_STATUS_BROKE |
                          SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL;
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    const uint64_t start = get_ticks();
    while ((*SP_STATUS & mask) != done) {
        if (get_ticks() - start > TICKS_FROM_MS(250)) {
            *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR |
                         SP_WSTATUS_CLEAR_INTR_BREAK;
            return false;
        }
    }
    MEMORY_BARRIER();
    return true;
}

#endif
