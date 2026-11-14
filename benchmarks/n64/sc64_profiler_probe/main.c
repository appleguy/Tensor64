#include <libdragon.h>
#include <stdint.h>
#include <stdio.h>
#include <inttypes.h>
#include "crash_recovery.h"
#include "sc64aux.h"
#include "common/t64_status.h"
#include "t64_fpga_prof.h"

#define REG16W(o) (*(volatile uint16_t *)(0xBFFF0100u + (o)))
/* Read through the 32-bit PI word the CPU really fetches, then pick the halfword. */
static inline uint16_t reg16_read(unsigned o) {
    uint32_t w = *(volatile uint32_t *)(0xBFFF0100u + (o & ~3u));
    return (o & 2u) ? (uint16_t)w : (uint16_t)(w >> 16);
}

/* A posted CPU write to cart space can still be in flight when the next PI read issues; the read then
 * returns the written value from the floating AD bus (status 0001 echo). Drain the PI before reading. */
/* A halfword store is replicated onto both PI halves (0x100 and 0x102), so an index write would also hit the status
 * register. Use 32-bit stores: upper half = reg 0x100 (status), lower half = reg 0x102 (record index). */
static inline void reg16_write(unsigned o, uint16_t v) {
    *(volatile uint32_t *)0xBFFF0100u = o == 0 ? (uint32_t)v << 16 : (uint32_t)v;
    while (*(volatile uint32_t *)0xA4600010u & 3u) {}
}
#define PARAM_ADDR 0x10200000u
#define DATA_ADDR 0x10210000u
static uint8_t buf[65536] __attribute__((aligned(16)));
static uint32_t param[4] __attribute__((aligned(16)));

static unsigned wait_idle(void) {
    for (unsigned i = 0; i < 100000; ++i) if (!(reg16_read(0) & 12)) return 1;
    return 0;
}
static uint32_t reg32(unsigned off) {
    uint32_t lo = reg16_read(off), hi = reg16_read(off+2);
    return lo | (hi << 16);
}
static uint64_t reg64(unsigned off) {
    uint64_t lo = reg32(off), hi = reg32(off+4);
    return lo | (hi << 32);
}
int main(void) {
    t64_crash_recovery_install();
    t64_status_init("profiler", T64_BUILD_SHA);
    t64_status_data screen_status = {.phase = "LOAD"};
    t64_status_update(&screen_status);
    debug_init_usblog();
    sc64aux_init(NULL);
    wait_ms(3000);
    data_cache_hit_writeback_invalidate(param, sizeof(param));
    dma_read(param, PARAM_ADDR, sizeof(param));
    data_cache_hit_invalidate(param, sizeof(param));
    unsigned mode = param[0] == 0x54363450u && param[1] <= 7 ? param[1] : 0;
    unsigned len = mode == 5 ? 65536 : mode >= 3 ? 65536 : mode == 1 ? 65536 : mode == 2 ? 64 : 4096;
    unsigned count = mode >= 3 ? 16 : mode == 2 ? 8 : 1;
    if (mode == 6) {
        /* DP clock bridge: pair DPC_CLOCK (24-bit, RCP clock) with CPU Count over chained ~50 ms intervals,
         * summing wrap-safe deltas for ~4 s. The ratio dpc/count * 46.875 MHz is the physical DP clock rate. */
        volatile uint32_t *dpc = (volatile uint32_t *)0xA4100010u;
        uint64_t dsum = 0, csum = 0;
        uint32_t d0 = *dpc, c0 = get_ticks();
        for (unsigned i = 0; i < 80; ++i) {
            uint32_t cw = c0 + 2343750u; /* 50 ms of Count */
            while ((int32_t)(get_ticks() - cw) < 0) {}
            uint32_t d1 = *dpc, c1 = get_ticks();
            uint32_t dd = (d1 - d0) & 0x00ffffffu, cd = c1 - c0;
            dsum += dd; csum += cd;
            if (i < 4 || i == 79) debugf("T64CLK,SAMPLE,i=%u,dpc_delta=%" PRIu32 ",count_delta=%" PRIu32 "\n", i, dd, cd);
            d0 = d1; c0 = c1;
        }
        debugf("T64CLK,TOTAL,dpc=%" PRIu64 ",count=%" PRIu64 ",dp_hz_x1000=%" PRIu64 "\n", dsum, csum, dsum * 46875000000ull / csum);
        screen_status.phase = "DONE"; screen_status.reason = ""; t64_status_update(&screen_status);
        debugf("T64PROF,DONE\n");
        goto done;
    }
    data_cache_hit_writeback_invalidate(buf, sizeof(buf));
    io_write(0x1fff0010, 0); io_write(0x1fff0010, 0x5f554e4c); io_write(0x1fff0010, 0x4f434b5f);
    unsigned id = io_read(0x1fff000c);
    if (id != 0x53437632u || !wait_idle()) {
        debugf("T64PROF,ERROR,id=%08x,reason=unlock_or_busy\n", id);
        screen_status.phase = "FAILED"; screen_status.reason = "UNLOCK"; t64_status_update(&screen_status);
        goto done;
    }
    screen_status.phase = "DECODE"; screen_status.reason = "DMA"; t64_status_update(&screen_status);
    /* Modes 3/4 mimic the decoder token path: the fast DOM1 timing (5,4,15,0) and back-to-back large DMA reads.
     * Mode 3 arms the profiler; mode 4 leaves it off so the Count-timed throughput shows its cost. */
    if (mode >= 3) {
        *(volatile uint32_t *)0xA4600014u = 5; *(volatile uint32_t *)0xA4600018u = 4;
        *(volatile uint32_t *)0xA460001Cu = 15; *(volatile uint32_t *)0xA4600020u = 0;
    }
    if (mode == 4) {
        uint32_t t0 = TICKS_READ();
        for (unsigned i = 0; i < count; ++i) dma_read(buf, DATA_ADDR + i * 65536, len);
        uint32_t t1 = TICKS_READ();
        debugf("T64PROF,TIME,mode=4,bytes=%u,ticks=%" PRIu32 ",ticks_per_sec=%u\n", len * count, t1 - t0, (unsigned)TICKS_PER_SECOND);
        screen_status.phase = "DONE"; screen_status.reason = ""; t64_status_update(&screen_status);
        debugf("T64PROF,DONE\n");
        goto done;
    }

    if (mode == 7) {
        /* Arm-after-DMA settle: PI reports idle after a DMA, but the combined fast read path may still be
         * finishing; arm after a delay and count successes. 40 trials per delay, 64 KiB DMA before each. */
        static const unsigned delays[] = {0, 5, 20, 100, 500, 2000, 10000};
        *(volatile uint32_t *)0xA4600014u = 5; *(volatile uint32_t *)0xA4600018u = 4;
        *(volatile uint32_t *)0xA460001Cu = 15; *(volatile uint32_t *)0xA4600020u = 0;
        for (unsigned di = 0; di < sizeof(delays) / sizeof(delays[0]); ++di) {
            unsigned ok = 0, stopok = 0, clean = 0;
            for (unsigned t = 0; t < 40; ++t) {
                dma_read(buf, DATA_ADDR + (t & 3) * 65536, 65536);
                while (*(volatile uint32_t *)0xA4600010u & 3u) {}
                uint32_t c0 = TICKS_READ();
                while ((uint32_t)(TICKS_READ() - c0) < delays[di]) {}
                int armed = t64prof_arm();
                ok += armed;
                dma_read(buf, DATA_ADDR, 4096);
                while (*(volatile uint32_t *)0xA4600010u & 3u) {}
                stopok += t64prof_stop();
                unsigned st = t64prof_rd(0), cnt = t64prof_rd(6);
                clean += !(st & 14u) && cnt <= 4u;
            }
            debugf("T64PROF,ARMSETTLE,delay_ticks=%u,arm_ok=%u/40,stop_ok=%u/40,clean=%u/40\n", delays[di], ok, stopok, clean);
        }
        screen_status.phase = "DONE"; screen_status.reason = ""; t64_status_update(&screen_status);
        debugf("T64PROF,DONE\n");
        goto done;
    }
    if (mode == 5) {
        /* Arm-under-load: the profiler MMIO lives in cart space; test it while a PI DMA is in flight.
         * Cases: 0 arm write issued mid-DMA, 1 no arm (control), 2 idle arm then reads mid-DMA. */
        volatile uint32_t *pi = (volatile uint32_t *)0xA4600000u;
        *(volatile uint32_t *)0xA4600014u = 5; *(volatile uint32_t *)0xA4600018u = 4;
        *(volatile uint32_t *)0xA460001Cu = 15; *(volatile uint32_t *)0xA4600020u = 0;
        for (unsigned c = 0; c < 3; ++c) {
            reg16_write(0, 2); wait_idle();
            if (c == 2) reg16_write(0, 1);
            unsigned pre = reg16_read(0);
            data_cache_hit_writeback_invalidate(buf, sizeof(buf));
            pi[0] = (uint32_t)buf & 0x1fffffffu; pi[1] = DATA_ADDR & 0x1fffffffu; pi[3] = len - 1;
            unsigned busy = 0;
            uint32_t mid[8];
            for (unsigned k = 0; k < 8; ++k) {
                uint32_t pis = pi[4];
                if (c == 0 && k == 2) *(volatile uint32_t *)0xBFFF0100u = (uint32_t)1 << 16; /* undrained arm write mid-DMA */
                mid[k] = ((uint32_t)reg16_read(0) << 16) | (pis & 0xffffu);
                busy += (pis & 1u);
            }
            while (pi[4] & 3u) {}
            unsigned post = reg16_read(0), cnt = reg16_read(6);
            debugf("T64PROF,ARMLOAD,case=%u,pre=%04x,busy_samples=%u,post=%04x,records=%u,mid=%08x/%08x/%08x/%08x/%08x/%08x/%08x/%08x\n",
                   c, pre, busy, post, cnt, (unsigned)mid[0], (unsigned)mid[1], (unsigned)mid[2], (unsigned)mid[3], (unsigned)mid[4], (unsigned)mid[5], (unsigned)mid[6], (unsigned)mid[7]);
        }
        reg16_write(0, 2); wait_idle();
        screen_status.phase = "DONE"; screen_status.reason = ""; t64_status_update(&screen_status);
        debugf("T64PROF,DONE\n");
        goto done;
    }
    /* Schema 2 aggregates every ALEL..end_op PI window for one 4 KiB DMA.
     * A 16-cycle raw-record serializer cannot guarantee lossless capture. */
    const unsigned summary_4k = mode == 0;
    reg16_write(0, summary_4k ? 5 : 1);
    unsigned armed = reg16_read(0);
    if (!(armed & 2)) { debugf("T64PROF,ERROR,reason=arm,status=%04x\n", armed); screen_status.phase="FAILED"; screen_status.reason="ARM"; t64_status_update(&screen_status); goto done; }
    uint32_t t0 = TICKS_READ();
    for (unsigned i = 0; i < count; ++i) dma_read(buf, DATA_ADDR + (mode >= 3 ? i * 65536 : i * 64), len);
    uint32_t t1 = TICKS_READ();
    debugf("T64PROF,TIME,mode=%u,bytes=%u,ticks=%" PRIu32 ",ticks_per_sec=%u\n", mode, len * count, t1 - t0, (unsigned)TICKS_PER_SECOND);
    reg16_write(0, 2);
    if (!wait_idle()) { debugf("T64PROF,ERROR,reason=drain_busy\n"); screen_status.phase="FAILED"; screen_status.reason="DRAIN"; t64_status_update(&screen_status); goto done; }
    unsigned status = reg16_read(0), raw_records = reg16_read(6);
    /* Physical 64 KiB captures have read records=loss=124 on a four-slot
     * image: this second halfword is not reliable. Schema-2 mode always
     * emits one record after disarm; verify its header and full byte count. */
    unsigned records = summary_4k ? 1 : raw_records;
    uint32_t loss = reg32(8), waits = reg32(12), failures = reg32(16);
    uint64_t first_loss = reg64(0x20), last_loss = reg64(0x28);
    debugf("T64PROF,META,mode=%u,len=%u,count=%u,status=%u,records=%u,raw_records=%u,loss=%" PRIu32 ",waits=%" PRIu32 ",failures=%" PRIu32 ",first_loss=%" PRIu64 ",last_loss=%" PRIu64 "\n", mode, len, count, status, records, raw_records, loss, waits, failures, first_loss, last_loss);
    if (records > 4 || (status & 14) || (summary_4k && loss != 0)) { debugf("T64PROF,ERROR,reason=invalid_status\n"); screen_status.phase="FAILED"; screen_status.reason="STATUS"; t64_status_update(&screen_status); goto done; }
    for (unsigned i = 0; i < records; ++i) {
        uint16_t w[16];
        for (unsigned j = 0; j < 16; ++j) {
            reg16_write(2, i * 16 + j);
            /* The PI transaction itself gives the synchronous RAM time to settle. */
            w[j] = reg16_read(4);
        }
        if (summary_4k) {
            uint32_t windows = (uint32_t)w[2] | ((uint32_t)w[3] << 16);
            uint32_t bytes = (uint32_t)w[14] | ((uint32_t)w[15] << 16);
            if ((w[0] & 0xffu) != 2 || windows == 0 || bytes != len) {
                debugf("T64PROF,ERROR,reason=summary_schema,header=%04x,windows=%" PRIu32 ",bytes=%" PRIu32 "\n", w[0], windows, bytes);
                screen_status.phase="FAILED"; screen_status.reason="SCHEMA";
                t64_status_update(&screen_status); goto done;
            }
        }
        char line[128];
        int pos = snprintf(line, sizeof(line), "T64PROF,REC,%u", i);
        for (unsigned j = 0; j < 16; ++j)
            pos += snprintf(line + pos, sizeof(line) - pos, ",%04x", w[j]);
        debugf("%s\n", line);
    }
    screen_status.phase = "DONE"; screen_status.reason = ""; t64_status_update(&screen_status);
    debugf("T64PROF,DONE\n");
done:
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
