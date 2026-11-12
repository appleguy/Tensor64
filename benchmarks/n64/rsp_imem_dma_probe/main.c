#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"

DEFINE_RSP_UCODE(rsp_loader);

enum {
    PAGE_MAX_SIZE = 4096,
    DMEM_SIZE = 4096,
    N_WARMUPS = 8,
    N_TRIALS = 32
};

static uint8_t dmem[DMEM_SIZE] __attribute__((aligned(16)));
static uint8_t page_buf[PAGE_MAX_SIZE] __attribute__((aligned(16)));
static uint8_t verify_buf[PAGE_MAX_SIZE] __attribute__((aligned(16)));
static uint8_t dmem_traffic[1024] __attribute__((aligned(16)));
static uint8_t pi_traffic_dst[1024] __attribute__((aligned(16)));

static void be32(unsigned off, uint32_t v) {
    dmem[off] = (uint8_t)(v >> 24);
    dmem[off + 1] = (uint8_t)(v >> 16);
    dmem[off + 2] = (uint8_t)(v >> 8);
    dmem[off + 3] = (uint8_t)v;
}

static uint32_t get_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

/* Generate page binary with marker write and break */
static void make_page(uint8_t *dst, unsigned size, uint32_t marker) {
    memset(dst, 0, size);
    uint32_t *code = (uint32_t*)dst;
    if (size == 8) {
        code[0] = 0xAC000020u; /* sw $zero, 0x20($zero) */
        code[1] = 0x0000000Du; /* break */
    } else {
        code[0] = 0x3C080000u | ((marker >> 16) & 0xFFFFu); /* lui $t0, hi */
        code[1] = 0x35080000u | (marker & 0xFFFFu);         /* ori $t0, $t0, lo */
        code[2] = 0xAC080020u;                             /* sw $t0, 0x20($zero) */
        code[3] = 0x0000000Du;                             /* break */
    }
}

/* 1. Empty control */
static void test_empty_control(void) {
    for (unsigned t = 0; t < N_WARMUPS + N_TRIALS; ++t) {
        uint32_t t0 = TICKS_READ();
        uint32_t t1 = TICKS_READ();
        if (t >= N_WARMUPS) {
            debugf("T64IMEM,SAMPLE,cell=empty_control,size=0,trial=%u,ticks=%" PRIu32 ",ok=1\n",
                   t - N_WARMUPS, t1 - t0);
        }
    }
}

/* This baseline includes interrupt masking and two idle polls, but no DMA. */
static void halted_control(void) {
    disable_interrupts();
    while (*SP_STATUS & (SP_STATUS_DMA_BUSY | SP_STATUS_IO_BUSY)) { }
    while (*SP_STATUS & (SP_STATUS_DMA_BUSY | SP_STATUS_IO_BUSY)) { }
    enable_interrupts();
}

/* 2. Halted upload: CPU transfers to IMEM while SP is halted */
static int test_halted_upload(unsigned size) {
    int ok = 1;
    /* Fill source buffer with test pattern */
    for (unsigned i = 0; i < size; ++i) page_buf[i] = (uint8_t)(i * 31u + 7u);
    data_cache_hit_writeback(page_buf, size);

    for (unsigned t = 0; t < N_WARMUPS + N_TRIALS; ++t) {
      for (unsigned order = 0; order < 2; ++order) {
        int control = (order ^ (t & 1)) == 0;
        /* Ensure SP is halted */
        *SP_STATUS = SP_WSTATUS_SET_HALT;
        uint32_t t0 = TICKS_READ();
        if (control) halted_control();
        else rsp_load_code(page_buf, size, 0);
        uint32_t t1 = TICKS_READ();

        /* Verify content on last trial */
        if (!control && t == N_WARMUPS + N_TRIALS - 1) {
            memset(verify_buf, 0, size);
            rsp_read_code(verify_buf, size, 0);
            if (memcmp(verify_buf, page_buf, size) != 0) ok = 0;
        }

        if (t >= N_WARMUPS) {
            debugf("T64IMEM,SAMPLE,cell=%s,size=%u,trial=%u,order=%u,ticks=%" PRIu32 ",ok=%d\n",
                   control ? "halted_control" : "halted_upload", size, t - N_WARMUPS, order, t1 - t0, ok);
        }
      }
    }
    return ok;
}

/* Sweep source and destination low bits independently. The entire 256-byte
 * destination including guards is compared, not just the requested span. */
static int test_unaligned(void) {
    int ok = 1;
    static const unsigned lengths[] = {7, 8, 9};
    for (unsigned i = 0; i < 256; ++i) page_buf[i] = (uint8_t)(i * 31u + 7u);
    data_cache_hit_writeback(page_buf, 256);
    for (unsigned axis = 0; axis < 2; ++axis) {
      for (unsigned off = 0; off < 8; ++off) {
       for (unsigned l = 0; l < 3; ++l) {
        unsigned src_off = axis == 0 ? off : 0;
        unsigned dst_off = axis == 1 ? off : 0;
        unsigned len = lengths[l];
        unsigned effective = (len + 7u) & ~7u;
        for (unsigned t = 0; t < N_WARMUPS + N_TRIALS; ++t) {
            memset(verify_buf, 0xa5, 256);
            data_cache_hit_writeback(verify_buf, 256);
            rsp_load_code(verify_buf, 256, 0x100);
            *SP_STATUS = SP_WSTATUS_SET_HALT;
            uint32_t t0 = TICKS_READ();
            *SP_DMA_SPADDR = 0x1100 + dst_off;
            *SP_DMA_RAMADDR = PhysicalAddr(page_buf + src_off);
            *SP_DMA_RDLEN = len - 1;
            while (*SP_STATUS & (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL)) {
                if ((uint32_t)(TICKS_READ() - t0) > TICKS_PER_SECOND / 2) return 0;
            }
            uint32_t t1 = TICKS_READ();
            rsp_read_code(verify_buf, 256, 0x100);
            int trial_ok = 1;
            for (unsigned i = 0; i < 256; ++i)
                if (verify_buf[i] != (i < effective ? page_buf[i] : 0xa5)) trial_ok = 0;
            ok &= trial_ok;
            if (t >= N_WARMUPS)
                debugf("T64IMEM,SAMPLE,cell=unaligned,axis=%u,src_off=%u,dst_off=%u,size=%u,effective=%u,trial=%u,ticks=%" PRIu32 ",ok=%d\n",
                       axis, src_off, dst_off, len, effective, t - N_WARMUPS, t1 - t0, trial_ok);
        }
        sc64aux_poll();
       }
      }
    }
    return ok;
}

/* Each invocation clears the marker, executes a page and checks its signature.
 * The control preloads that page outside the interval and takes the no-DMA path. */
static int run_page(unsigned size, uint32_t marker, int control, uint32_t *ticks) {
    make_page(page_buf, size, marker);
    data_cache_hit_writeback(page_buf, size);
    rsp_load(&rsp_loader);
    if (control) rsp_load_code(page_buf, size, 0x100);
    memset(dmem, 0, sizeof(dmem));
    be32(0, PhysicalAddr(page_buf));
    be32(4, control ? UINT32_MAX : size - 1);
    be32(0x20, 0xdeadbeefu);
    data_cache_hit_writeback(dmem, sizeof(dmem));
    rsp_load_data(dmem, 40, 0);
    uint32_t t0 = TICKS_READ();
    rsp_run_async();
    rsp_wait();
    uint32_t t1 = TICKS_READ();
    uint8_t out_marker[8] __attribute__((aligned(16))) = {0};
    rsp_read_data(out_marker, sizeof(out_marker), 0x20);
    *ticks = t1 - t0;
    return get_be32(out_marker) == (size == 8 ? 0 : marker);
}

static int test_running_loader(unsigned size, uint32_t marker) {
    int ok = 1;
    for (unsigned t = 0; t < N_WARMUPS + N_TRIALS; ++t) {
        uint32_t ticks;
        int trial_ok = run_page(size, marker, 0, &ticks);
        ok &= trial_ok;
        if (t >= N_WARMUPS)
            debugf("T64IMEM,SAMPLE,cell=running_loader,size=%u,trial=%u,ticks=%" PRIu32 ",ok=%d\n",
                   size, t - N_WARMUPS, ticks, trial_ok);
    }
    return ok;
}

/* Interleave launch/poll-only and DMA paths, reversing order on odd trials. */
static int test_launch_control(unsigned size) {
    int ok = 1;
    for (unsigned t = 0; t < N_WARMUPS + N_TRIALS; ++t) {
        for (unsigned i = 0; i < 2; ++i) {
            int control = (i ^ (t & 1)) == 0;
            uint32_t ticks;
            int trial_ok = run_page(size, 0x13579bdfu, control, &ticks);
            ok &= trial_ok;
            if (t >= N_WARMUPS)
                debugf("T64IMEM,SAMPLE,cell=%s,size=%u,trial=%u,order=%u,ticks=%" PRIu32 ",ok=%d\n",
                       control ? "launch_control" : "launch_dma", size,
                       t - N_WARMUPS, i, ticks, trial_ok);
        }
        sc64aux_poll();
    }
    return ok;
}

/* 4. DMEM competition: simultaneous/queued DMEM and IMEM transfer */
static int test_dmem_competition(unsigned size) {
    int ok = 1;
    for (unsigned i = 0; i < size; ++i) page_buf[i] = (uint8_t)(i * 17u + 3u);
    for (unsigned i = 0; i < sizeof(dmem_traffic); ++i) dmem_traffic[i] = (uint8_t)(i * 13u + 1u);
    data_cache_hit_writeback(page_buf, size);
    data_cache_hit_writeback(dmem_traffic, sizeof(dmem_traffic));

    for (unsigned t = 0; t < N_WARMUPS + N_TRIALS; ++t) {
      for (unsigned order = 0; order < 2; ++order) {
        int imem_first = (order ^ (t & 1)) != 0;
        /* Poison both destinations so readback detects a missed transfer. */
        for (unsigned i = 0; i < size; ++i) verify_buf[i] = (uint8_t)~page_buf[i];
        data_cache_hit_writeback(verify_buf, size);
        rsp_load_code(verify_buf, size, 0);
        for (unsigned i = 0; i < sizeof(dmem_traffic); ++i) verify_buf[i] = (uint8_t)~dmem_traffic[i];
        data_cache_hit_writeback(verify_buf, sizeof(dmem_traffic));
        rsp_load_data(verify_buf, sizeof(dmem_traffic), 0);
        *SP_STATUS = SP_WSTATUS_SET_HALT;
        uint32_t t0 = TICKS_READ();
        for (unsigned j = 0; j < 2; ++j) {
            int imem = (j == 0) == imem_first;
            *SP_DMA_SPADDR = imem ? 0x1000 : 0;
            *SP_DMA_RAMADDR = imem ? PhysicalAddr(page_buf) : PhysicalAddr(dmem_traffic);
            *SP_DMA_RDLEN = (imem ? size : sizeof(dmem_traffic)) - 1;
        }
        while (*SP_STATUS & (SP_STATUS_DMA_BUSY | SP_STATUS_DMA_FULL)) {
            if ((uint32_t)(TICKS_READ() - t0) > TICKS_PER_SECOND / 2) return 0;
        }
        uint32_t t1 = TICKS_READ();

        rsp_read_code(verify_buf, size, 0);
        int trial_ok = memcmp(verify_buf, page_buf, size) == 0;
        rsp_read_data(verify_buf, sizeof(dmem_traffic), 0);
        trial_ok &= memcmp(verify_buf, dmem_traffic, sizeof(dmem_traffic)) == 0;
        ok &= trial_ok;

        if (t >= N_WARMUPS) {
            debugf("T64IMEM,SAMPLE,cell=dmem_competition,size=%u,trial=%u,order=%u,first=%s,ticks=%" PRIu32 ",ok=%d\n",
                   size, t - N_WARMUPS, order, imem_first ? "imem" : "dmem", t1 - t0, trial_ok);
        }
      }
      sc64aux_poll();
    }
    return ok;
}

/* 5. PI competition: Cartridge PI transfer concurrent with IMEM transfer */
static int test_pi_competition(unsigned size) {
    int ok = 1;
    for (unsigned i = 0; i < size; ++i) page_buf[i] = (uint8_t)(i * 19u + 5u);
    data_cache_hit_writeback(page_buf, size);
    data_cache_hit_writeback_invalidate(pi_traffic_dst, sizeof(pi_traffic_dst));

    for (unsigned t = 0; t < N_WARMUPS + N_TRIALS; ++t) {
        *SP_STATUS = SP_WSTATUS_SET_HALT;
        uint32_t t0 = TICKS_READ();
        /* Issue Cartridge read via DMA from ROM header (address 0x10000000) */
        dma_read_async(pi_traffic_dst, 0x10000000, sizeof(pi_traffic_dst));
        /* Issue IMEM load */
        rsp_load_code(page_buf, size, 0);
        uint32_t t1 = TICKS_READ();
        dma_wait();

        if (t == N_WARMUPS + N_TRIALS - 1) {
            memset(verify_buf, 0, size);
            rsp_read_code(verify_buf, size, 0);
            if (memcmp(verify_buf, page_buf, size) != 0) ok = 0;
        }

        if (t >= N_WARMUPS) {
            debugf("T64IMEM,SAMPLE,cell=pi_competition,size=%u,trial=%u,ticks=%" PRIu32 ",ok=%d\n",
                   size, t - N_WARMUPS, t1 - t0, ok);
        }
    }
    return ok;
}

/* Exercise A/B/A consecutively at the same entry for every trial. */
static int test_page_protocol_aba(void) {
    int ok = 1;
    static const uint32_t markers[] = {0x0a123456u, 0x0b654321u, 0x0a123456u};
    for (unsigned t = 0; t < N_WARMUPS + N_TRIALS; ++t) {
        for (unsigned phase = 0; phase < 3; ++phase) {
            uint32_t ticks;
            int trial_ok = run_page(2304, markers[phase], 0, &ticks);
            ok &= trial_ok;
            if (t >= N_WARMUPS)
                debugf("T64IMEM,SAMPLE,cell=page_aba,size=2304,trial=%u,phase=%u,ticks=%" PRIu32 ",ok=%d\n",
                       t - N_WARMUPS, phase, ticks, trial_ok);
        }
        sc64aux_poll();
    }
    return ok;
}

int main(void) {
    t64_crash_recovery_install(); /* Mandatory first executable line */
    t64_status_init("rsp_imem_dma_probe", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);

    int all_ok = 1;
    test_empty_control();

    /* Halted upload matrix: 8..4096 B + actual suffix sizes (80, 2304 B) */
    static const unsigned halted_sizes[] = {8, 16, 32, 64, 80, 128, 256, 512, 1024, 2048, 2304, 4096};
    for (unsigned i = 0; i < sizeof(halted_sizes)/sizeof(halted_sizes[0]); ++i) {
        if (!test_halted_upload(halted_sizes[i])) all_ok = 0;
        sc64aux_poll();
    }

    if (!test_unaligned()) all_ok = 0;

    /* Running resident loader: sizes up to 3840 B */
    static const unsigned running_sizes[] = {8, 32, 80, 256, 512, 1024, 2048, 2304, 3840};
    for (unsigned i = 0; i < sizeof(running_sizes)/sizeof(running_sizes[0]); ++i) {
        if (!test_running_loader(running_sizes[i], 0x0A000000u | running_sizes[i])) all_ok = 0;
        sc64aux_poll();
    }

    if (!test_launch_control(2304)) all_ok = 0;
    sc64aux_poll();

    /* DMEM and PI competition cells */
    if (!test_dmem_competition(512)) all_ok = 0;
    sc64aux_poll();
    if (!test_dmem_competition(2048)) all_ok = 0;
    sc64aux_poll();

    if (!test_pi_competition(512)) all_ok = 0;
    sc64aux_poll();
    if (!test_pi_competition(2048)) all_ok = 0;
    sc64aux_poll();

    /* Page protocol A/B/A */
    if (!test_page_protocol_aba()) all_ok = 0;
    sc64aux_poll();

    debugf("T64IMEM,DONE,ok=%d\n", all_ok);
    for (;;) {
        sc64aux_poll();
        wait_ms(10);
    }
}
