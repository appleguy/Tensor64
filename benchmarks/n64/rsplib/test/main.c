/* rsplib bit-exactness ROM.
 *
 * One mixed-width call list is run under every sequencer plan and every rspq
 * plan, each call into its own output buffer, and compared with the reference
 * outputs of pebble25_rsp_v2/gen_v2_fixture.py.  Under Ares this is
 * functional evidence only.
 */
#include <libdragon.h>
#include <rspq.h>
#include <string.h>

#include "crash_recovery.h"
#include "common/t64_status.h"
#include "sc64aux.h"

#include "pebble_v2_coef.h"
#include "pebble_v2_fixture.h"
#include "rsplib_rspq.h"

/* fixture indices: repeats (page already there) and every width change */
static const uint8_t calls[] = {0, 1, 2, 2, 0, 2, 1, 1, 0};
#define NCALLS ((int)(sizeof calls))
#define MAX_GROUPS 2
#define OUT_BYTES (MAX_GROUPS * 7 * 32)

static uint8_t blocks[PEBBLE_V2_FIXTURE_COUNT][PEBBLE_V2_FIXTURE_MAX_BYTES] __attribute__((aligned(16)));
static uint8_t coef[PEBBLE_V2_FIXTURE_COUNT][MAX_GROUPS * PEBBLE_V2_COEF_BYTES] __attribute__((aligned(16)));
static uint8_t out[NCALLS][OUT_BYTES] __attribute__((aligned(16)));
static rsplib_rec_t list[NCALLS] __attribute__((aligned(16)));

static int unit_of(const pebble_v2_fixture_t *f)
{
    return f->bits == 4 ? RSPLIB_GEMV_TIL03_I4 : f->bits == 5 ? RSPLIB_GEMV_TIL03_I5 : RSPLIB_GEMV_TIL03_I6;
}

static void args_for(int call, uint32_t a[6])
{
    const pebble_v2_fixture_t *f = &pebble_v2_fixtures[calls[call]];
    a[0] = PhysicalAddr(blocks[calls[call]]);
    a[1] = f->nblocks;
    a[2] = f->ngroups;
    a[3] = PhysicalAddr(coef[calls[call]]);
    a[4] = PhysicalAddr(out[call]);
    a[5] = 0;
}

/* Output is split planes per 8-row block: [lo x8][hi x8], big-endian u16. */
static unsigned mismatches_all_calls(void)
{
    unsigned bad = 0;
    data_cache_hit_invalidate(out, sizeof out);
    for (int c = 0; c < NCALLS; ++c) {
        const pebble_v2_fixture_t *f = &pebble_v2_fixtures[calls[c]];
        for (uint32_t b = 0; b < f->nblocks * f->ngroups; ++b) {
            const uint16_t *p = (const uint16_t *)(out[c] + 32 * b);
            for (int r = 0; r < 8; ++r) {
                const int32_t v = (int32_t)(((uint32_t)p[8 + r] << 16) | p[r]);
                bad += v != f->expected[8 * b + r];
            }
        }
    }
    return bad;
}

static void clear_out(void)
{
    memset(out, 0, sizeof out);
    data_cache_hit_writeback_invalidate(out, sizeof out);
}

int main(void)
{
    debug_init_usblog();
    debug_init_emulog();
    t64_crash_recovery_install();
    t64_status_init("rsplib", "");
    sc64aux_init(NULL);

    for (int i = 0; i < PEBBLE_V2_FIXTURE_COUNT; ++i) {
        const pebble_v2_fixture_t *f = &pebble_v2_fixtures[i];
        assertf(f->ngroups <= MAX_GROUPS && f->nblocks <= 7, "fixture too large");
        const size_t bytes = (size_t)f->nblocks * f->ngroups * (8 * (f->bits == 4 ? 32 : f->bits == 5 ? 40 : 48) + 16);
        memcpy(blocks[i], f->blocks, bytes);
        for (uint32_t g = 0; g < f->ngroups; ++g)
            assertf(!pebble_v2_coef_table(f->bits, f->x + 64 * g, coef[i] + PEBBLE_V2_COEF_BYTES * g), "coef");
    }
    data_cache_hit_writeback(blocks, sizeof blocks);
    data_cache_hit_writeback(coef, sizeof coef);

    unsigned failed = 0;
    for (int p = 0; p < RSPLIB_PLAN_COUNT; ++p) {
        const rsplib_plan_t *plan = &rsplib_plans[p];
        int expect_loads = 0, cur = -1;
        for (int c = 0; c < NCALLS; ++c) {
            list[c].word0 = plan->word0[unit_of(&pebble_v2_fixtures[calls[c]])];
            args_for(c, list[c].arg);
            const int page = (int)(list[c].word0 >> 16);
            expect_loads += page != cur;
            cur = page;
        }
        clear_out();
        const int loads = rsplib_seq_run(plan, list, NCALLS);
        const unsigned bad = mismatches_all_calls();
        debugf("T64LIB,SEQ,plan=%s,pages=%u,calls=%d,loads=%d,expected_loads=%d,mismatches=%u\n",
               plan->name, (unsigned)plan->page_count, NCALLS, loads, expect_loads, bad);
        failed += bad != 0 || loads != expect_loads;
    }

    rspq_init();
    uint32_t id[RSPLIB_OVL_COUNT];
    for (int i = 0; i < RSPLIB_OVL_COUNT; ++i)
        id[i] = rspq_overlay_register(rsplib_ovl[i]);
    for (int p = 0; p < RSPLIB_RSPQ_PLAN_COUNT; ++p) {
        clear_out();
        for (int c = 0; c < NCALLS; ++c) {
            const int8_t *cmd = rsplib_rspq_cmd[p][unit_of(&pebble_v2_fixtures[calls[c]])];
            uint32_t a[6];
            args_for(c, a);
            rspq_write(id[cmd[0]], cmd[1], a[0], a[1], a[2], a[3], a[4], a[5]);
        }
        rspq_flush();
        rspq_wait();
        const unsigned bad = mismatches_all_calls();
        debugf("T64LIB,RSPQ,plan=%s,calls=%d,mismatches=%u\n", rsplib_rspq_plan_name[p], NCALLS, bad);
        failed += bad != 0;
    }

    debugf("T64LIB,DONE,ok=%d\n", failed == 0);
    for (;;)
        wait_ms(1000);
}
