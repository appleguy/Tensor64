/* Pebble-25M RSP tile GEMV v2 test ROM.
 *
 * Runs three matrices (4/5/6-bit) through the v2 RSPQ overlay, one command per
 * matrix slice, and prints a per-matrix output hash plus PASS/FAIL against the
 * reference outputs embedded by gen_v2_fixture.py.  EMU evidence only.
 */
#include <inttypes.h>
#include <libdragon.h>
#include <rspq.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "../crash_recovery.h"
#include "../common/t64_status.h"
#include "../sc64aux.h"
#include "pebble_v2_fixture.h"
#include "pebble_v2_wrap.h"

static uint8_t blocks_buf[PEBBLE_V2_FIXTURE_MAX_BYTES] __attribute__((aligned(16)));
static int32_t out_buf[PEBBLE_V2_FIXTURE_MAX_OUT] __attribute__((aligned(16)));

static uint32_t fnv1a(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 16777619u;
    }
    return h;
}

int main(void)
{
    debug_init_usblog();
    debug_init_emulog(); /* Ares IS-Viewer channel; EMU evidence only. */
    debugf("T64PB,BOOT,stage=debug_ready\n");
    t64_crash_recovery_install(); /* First executable line, mandatory. */
    debugf("T64PB,BOOT,stage=crash_recovery_ready\n");
    t64_status_init("pebble rsp v2", "");
    debugf("T64PB,BOOT,stage=status_ready\n");
    sc64aux_init(NULL);
    debugf("T64PB,BOOT,stage=sc64aux_ready\n");

    pebble_v2_init();
    debugf("T64PB,BOOT,version=2,fixtures=%d,layout=T64TIL03\n",
           PEBBLE_V2_FIXTURE_COUNT);
    debugf("T64PB,OVL,ids=%08x,%08x,%08x\n",
           (unsigned)overlay_id[0], (unsigned)overlay_id[1],
           (unsigned)overlay_id[2]);

    bool ok = true;
    for (int i = 0; i < PEBBLE_V2_FIXTURE_COUNT; ++i) {
        const pebble_v2_fixture_t *f = &pebble_v2_fixtures[i];
        const size_t in_bytes = (size_t)f->nblocks * f->ngroups *
                                (size_t)(8 * (f->bits == 4 ? 32 : f->bits == 5 ? 40 : 48) + 16);
        const size_t out_count = (size_t)f->nblocks * f->ngroups * 8;
        memcpy(blocks_buf, f->blocks, in_bytes);
        memset(out_buf, 0, out_count * sizeof(int32_t));

        const int rc = pebble_v2_run(f->bits, blocks_buf, f->nblocks, f->ngroups,
                                     f->x, out_buf);
        if (rc != 0) {
            debugf("T64PB,FAIL,reason=run_rc,name=%s,rc=%d\n", f->name, rc);
            ok = false;
            continue;
        }

        size_t mismatches = 0;
        for (size_t k = 0; k < out_count; ++k)
            if (out_buf[k] != f->expected[k])
                ++mismatches;

        const uint32_t h = fnv1a(out_buf, out_count * sizeof(int32_t));
        const uint32_t he = fnv1a(f->expected, out_count * sizeof(int32_t));
        debugf("T64PB,MATRIX,name=%s,bits=%d,rows=%" PRIu32 ",cols=%" PRIu32
               ",groups=%" PRIu32 ",blocks=%" PRIu32 ",values=%u,"
               "hash=%08" PRIx32 ",expected=%08" PRIx32 ",mismatches=%u,"
               "out0=%" PRId32 ",out1=%" PRId32 ",out2=%" PRId32 ",out3=%" PRId32 "\n",
               f->name, f->bits, f->rows, f->cols, f->ngroups, f->nblocks,
               (unsigned)out_count, h, he, (unsigned)mismatches,
               out_buf[0], out_buf[1], out_buf[2], out_buf[3]);
        if (mismatches != 0)
            ok = false;

    }

    debugf("T64PB,DONE,ok=%d\n", ok ? 1 : 0);
    for (;;)
        wait_ms(1000);
}
