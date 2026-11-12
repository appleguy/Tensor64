/* Planner-audition SRAM result record, linked only into SCORE=planner ROMs. */
#include <libdragon.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "t64s.h"

#ifndef NC_AUDITION_SEED
#define NC_AUDITION_SEED 0
#endif
#ifndef NC_AUDITION_BARS
#define NC_AUDITION_BARS 0
#endif

static void put32_be(uint8_t *ptr, uint32_t value)
{
    ptr[0] = (uint8_t)(value >> 24);
    ptr[1] = (uint8_t)(value >> 16);
    ptr[2] = (uint8_t)(value >> 8);
    ptr[3] = (uint8_t)value;
}

/* Host re-derives this from the same T64S rows in audition.py. */
void nc_audition_evidence(const t64s_view_t *score)
{
    static uint8_t save[1024] __attribute__((aligned(16)));
    uint32_t checksum = 2166136261u;
    uint32_t events = 0;
    for (uint32_t step = 0; step < score->nsteps; ++step) {
        const uint8_t *row = t64s_row(score, step);
        for (unsigned voice = 0; voice < T64S_VOICES; ++voice) {
            uint8_t code = row[voice];
            if (code == 0) continue;
            events++;
            uint8_t bytes[6] = {(uint8_t)step, (uint8_t)(step >> 8),
                                (uint8_t)(step >> 16), (uint8_t)(step >> 24),
                                (uint8_t)voice, code};
            for (unsigned i = 0; i < 6; ++i)
                checksum = (checksum ^ bytes[i]) * 16777619u;
        }
    }
    memset(save, 0, sizeof(save));
    memcpy(save, "T64NCA1\0", 8);
    put32_be(save + 8, (uint32_t)NC_AUDITION_SEED);
    put32_be(save + 12, (uint32_t)NC_AUDITION_BARS);
    put32_be(save + 16, events);
    put32_be(save + 20, checksum);
    data_cache_hit_writeback(save, sizeof(save));
    dma_write_raw_async(save, 0x08000000u, sizeof(save));
    dma_wait();
    debugf("T64COMPOSER,SAVE_DMA_COMPLETE,seed=%u,bars=%u,events=%lu,checksum=%08lx\n",
           (unsigned)NC_AUDITION_SEED, (unsigned)NC_AUDITION_BARS,
           (unsigned long)events, (unsigned long)checksum);
    fflush(stderr);
}
