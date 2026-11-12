/* Functional paging probe. Ares verifies bytes, never physical timing. */
#include <libdragon.h>
#include <inttypes.h>
#include <stdint.h>
#include <string.h>
#include "abi.h"
#include "generated.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"
#include "../common/t64_status.h"

#ifndef T64_BUILD_SHA
#define T64_BUILD_SHA "unknown"
#endif
#define DISPATCHES 1200u
#define PG_DP_CLOCK (*(volatile uint32_t *)0xa4100010u)
#define PG_DP_STATUS (*(volatile uint32_t *)0xa410000cu)
/* Nominal Count/RCP ratio; a conservative wrap-validity screen, not calibration. */
#define DPC_WRAP_COUNT ((1u << 24) * 3u / 4u)
_Static_assert(PAGING_PAGE_COUNT == PG_PAGE_COUNT, "page ABI count");
_Static_assert(PAGING_WINDOW_OFFSET == PG_WINDOW_OFFSET, "window ABI");
_Static_assert(PAGING_WINDOW_SIZE == PG_WINDOW_SIZE, "window capacity");
_Static_assert(PAGING_ABI_VERSION == PG_ABI_VERSION, "descriptor ABI");
_Static_assert(PAGING_DESCRIPTOR_BYTES == 16, "descriptor stride");
static uint8_t dmem[PG_DMEM_BYTES] __attribute__((aligned(16)));
static uint8_t result[PG_DMEM_BYTES] __attribute__((aligned(16)));
static uint8_t bad_table[PG_PAGE_COUNT * 16] __attribute__((aligned(16)));
static uint32_t expected[PG_WORDS];
static uint32_t rng = 0x6d2b79f5u;

static uint32_t random_word(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}
static void put32(uint8_t *p, uint32_t v) {
    p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v;
}
static uint32_t get32(const uint8_t *p) {
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}
static unsigned get16(const uint8_t *p) { return (unsigned)p[0] << 8 | p[1]; }

static void prepare(unsigned index, unsigned page, uint32_t key) {
    for (unsigned i = 0; i < sizeof(dmem); ++i) dmem[i] = (i * 37u + index * 13u) ^ 0xa5u;
    put32(dmem + PG_BLOB_BASE, PhysicalAddr(paging_blob));
    put32(dmem + PG_TABLE_BASE, PhysicalAddr(paging_descriptors));
    put32(dmem + PG_PAGE_INDEX, page);
    put32(dmem + PG_KEY, key);
    put32(dmem + PG_BLOB_BYTES, PAGING_BLOB_SIZE);
    memset(dmem + PG_ISSUE_CLOCK, 0, 20);
    static const uint32_t edges[] = {0, 0xffffffffu, 0x80000000u, 0x7fffffffu};
    for (unsigned i = 0; i < PG_WORDS; ++i) {
        uint32_t value = i < 4 ? edges[(i + index) & 3u] : random_word();
        put32(dmem + PG_INPUT + 4 * i, value);
    }
    /* Independent CPU reference uses defined modulo-32-bit arithmetic. */
    uint32_t prefix = key, previous = key;
    for (unsigned i = 0; i < PG_WORDS; ++i) {
        uint32_t x = get32(dmem + PG_INPUT + 4 * i);
        if (page == 0) expected[i] = x * 3u + key + i;
        else if (page == 1) {
            uint32_t z = x ^ key;
            expected[i] = ((z << 5) | (z >> 27)) + previous;
            previous = x;
        } else {
            prefix += x;
            expected[i] = prefix ^ (key + i);
        }
    }
}

static uint32_t dispatch(void) {
    data_cache_hit_writeback(dmem, sizeof(dmem));
    rsp_load_data(dmem, sizeof(dmem), 0);
    uint32_t start = TICKS_READ();
    rsp_run_async();
    rsp_wait(); /* Bounded HALT plus DMA-idle fence; abort routes to recovery. */
    uint32_t wall = TICKS_READ() - start;
    rsp_read_data(result, sizeof(result), 0);
    data_cache_hit_invalidate(result, sizeof(result));
    return wall;
}

static unsigned verify_guards(void) {
    unsigned bad = 0;
    for (unsigned i = 0; i < sizeof(result); ++i) {
        bool changed = (i >= PG_DESCRIPTOR && i < PG_DESCRIPTOR + 16) ||
                       (i >= PG_ISSUE_CLOCK && i < PG_STATUS + 4) ||
                       (i >= PG_OUTPUT && i < PG_OUTPUT + PG_WORDS * 4);
        if (!changed && result[i] != dmem[i]) ++bad;
    }
    return bad;
}

/* Deliberately invalid requests prove resident rejection before code entry.
 * The compiled immutable table is never modified; each test uses a scratch copy. */
static unsigned rejection_checks(void) {
    unsigned errors = 0;
    for (unsigned which = 0; which < 6; ++which) {
        prepare(which, 0, 0x13579bdfu);
        memcpy(bad_table, paging_descriptors, sizeof(bad_table));
        put32(dmem + PG_TABLE_BASE, PhysicalAddr(bad_table));
        if (which == 0) put32(dmem + PG_PAGE_INDEX, PG_PAGE_COUNT);
        if (which == 1) { bad_table[4] = 0x10; bad_table[5] = 0; } /* live resident */
        if (which == 2) { bad_table[6] = 0x0f; bad_table[7] = 0xff; } /* overflow */
        if (which == 3) bad_table[11] ^= 1; /* ABI */
        if (which == 4) put32(bad_table, PAGING_BLOB_SIZE); /* source end */
        if (which == 5) bad_table[9] ^= 4; /* unexpected entry */
        data_cache_hit_writeback(bad_table, sizeof(bad_table));
        dispatch();
        unsigned bad = get32(result + PG_STATUS) != (which == 0 ? 2u : 3u);
        for (unsigned i = 0; i < sizeof(result); ++i) {
            if ((i >= PG_DESCRIPTOR && i < PG_DESCRIPTOR + 16) ||
                (i >= PG_STATUS && i < PG_STATUS + 4)) continue;
            if (result[i] != dmem[i]) ++bad;
        }
        errors += bad;
        debugf("T64PAGE,REJECT,case=%u,status=%" PRIu32 ",errors=%u\n",
               which, get32(result + PG_STATUS), bad);
    }
    return errors;
}

int main(void) {
    t64_crash_recovery_install();
    t64_status_init("rsp_imem_paging", T64_BUILD_SHA);
    debug_init_usblog();
    debug_init_emulog();
    sc64aux_init(NULL);
    rsp_init();
    rsp_wait();
    data_cache_hit_writeback((void *)paging_resident, sizeof(paging_resident));
    data_cache_hit_writeback((void *)paging_blob, sizeof(paging_blob));
    data_cache_hit_writeback((void *)paging_descriptors, sizeof(paging_descriptors));
    rsp_load_code((void *)paging_resident, sizeof(paging_resident), 0);
    wait_ms(3000); /* Listener attach; outside all measured intervals. */
    uint32_t clock_before = PG_DP_CLOCK, count_before = TICKS_READ();
    for (volatile unsigned i = 0; i < 1024; ++i) { __asm__ volatile("nop"); }
    uint32_t clock_delta = (PG_DP_CLOCK - clock_before) & 0x00ffffffu;
    uint32_t count_delta = TICKS_READ() - count_before;
    debugf("T64PAGE,START,version=1,dispatches=%u,pages=%u\n", DISPATCHES, PG_PAGE_COUNT);
    debugf("T64PAGE,CLOCK,dp_status=%" PRIu32 ",dpc_delta=%" PRIu32 ",count_delta=%" PRIu32
           ",nominal_count_hz=46875000,nominal_rcp_hz=62500000,scope=uncalibrated\n",
           PG_DP_STATUS, clock_delta, count_delta);
    unsigned mismatches = 0, guards = 0, completed = 0, timing_invalid = 0;
    unsigned page_counts[PG_PAGE_COUNT] = {0};
    uint32_t digest = 2166136261u;
    for (unsigned i = 0; i < DISPATCHES; ++i) {
        unsigned page = i < PG_PAGE_COUNT ? i : random_word() % PG_PAGE_COUNT;
        prepare(i, page, random_word() ^ digest);
        uint32_t wall = dispatch();
        unsigned bad = 0;
        for (unsigned j = 0; j < PG_WORDS; ++j) {
            uint32_t actual = get32(result + PG_OUTPUT + 4 * j);
            if (actual != expected[j]) ++bad;
            digest = (digest ^ actual) * 16777619u;
        }
        if (get32(result + PG_STATUS) != 1 || get32(result + PG_SIGNATURE) != page + 1) ++bad;
        if (memcmp(result + PG_DESCRIPTOR, paging_descriptors + page * 16, 16)) ++bad;
        unsigned guard_bad = verify_guards();
        uint32_t load = get32(result + PG_LOAD_TICKS);
        uint32_t issue = get32(result + PG_ISSUE_CLOCK), entry = get32(result + PG_ENTRY_CLOCK);
        if (((entry - issue) & 0x00ffffffu) != load) ++bad;
        bool timing_valid = clock_delta != 0 && load != 0 && wall < DPC_WRAP_COUNT;
        if (!timing_valid) ++timing_invalid;
        mismatches += bad; guards += guard_bad; ++completed; ++page_counts[page];
        debugf("T64PAGE,SAMPLE,index=%u,page=%u,bytes=%u,load_dpc=%" PRIu32
               ",wall_count=%" PRIu32 ",errors=%u,guard_errors=%u,signature=%" PRIu32
               ",issue_dpc=%" PRIu32 ",entry_dpc=%" PRIu32 ",timing_valid=%u,checksum=%" PRIu32 "\n",
               i, page + 1, get16(paging_descriptors + page * 16 + 6) + 1, load, wall,
               bad, guard_bad, get32(result + PG_SIGNATURE), issue, entry, timing_valid, digest);
        if (bad || guard_bad) break;
        if ((i & 63u) == 63u) sc64aux_progress();
    }
    unsigned reject_errors = rejection_checks();
    mismatches += reject_errors;
    bool ok = completed == DISPATCHES && mismatches == 0 && guards == 0;
    debugf("T64PAGE,DONE,ok=%u,dispatches=%u,mismatches=%u,guard_errors=%u,"
           "reject_cases=6,reject_errors=%u,timing_invalid=%u,page1=%u,page2=%u,page3=%u,checksum=%" PRIu32 "\n",
           ok, completed, mismatches, guards, reject_errors, timing_invalid,
           page_counts[0], page_counts[1], page_counts[2], digest);
    sc64aux_finish(ok);
    t64_status_idle("pending console session teardown", "rsp_imem_paging", T64_BUILD_SHA,
                    ok ? "PASS: exact page dispatches" : "FAIL: page mismatch");
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
