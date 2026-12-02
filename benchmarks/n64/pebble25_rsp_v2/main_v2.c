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
    debugf("T64PB,PHYS,raw=%06x,coef=%06x\n",
           (unsigned)((uint32_t)(uintptr_t)pebble_v2_last_raw() & 0xFFFFFFu), 0u);
    debugf("T64PB,OVL,ids=%08x,%08x,%08x\n",
           (unsigned)pebble_v2_overlay_id(0), (unsigned)pebble_v2_overlay_id(1),
           (unsigned)pebble_v2_overlay_id(2));
    {
        extern uint8_t rsp_pebble_tile_v2_b4_data_start[];
        extern uint32_t rsp_pebble_tile_v2_b4[];
        const volatile uint32_t *h =
            (const volatile uint32_t *)(rsp_pebble_tile_v2_b4_data_start + 0x200);
        debugf("T64PB,HDR,state=%04x/%04x,rdram=%08x,text=%08x,tsize=%04x,base=%04x\n",
               (unsigned)(h[0] & 0xFFFFu), (unsigned)(h[0] >> 16),
               (unsigned)h[1], (unsigned)h[2],
               (unsigned)(h[3] & 0xFFFFu), (unsigned)(h[3] >> 16));
        debugf("T64PB,UC,%08x,%08x,%08x,%08x,%08x,%08x\n",
               (unsigned)rsp_pebble_tile_v2_b4[0], (unsigned)rsp_pebble_tile_v2_b4[1],
               (unsigned)rsp_pebble_tile_v2_b4[2], (unsigned)rsp_pebble_tile_v2_b4[3],
               (unsigned)rsp_pebble_tile_v2_b4[4], (unsigned)rsp_pebble_tile_v2_b4[5]);
    }

    bool ok = true;
    for (int i = 0; i < PEBBLE_V2_FIXTURE_COUNT; ++i) {
        const pebble_v2_fixture_t *f = &pebble_v2_fixtures[i];
        const size_t in_bytes = (size_t)f->nblocks * f->ngroups *
                                (size_t)(8 * (f->bits == 4 ? 32 : f->bits == 5 ? 40 : 48) + 16);
        const size_t out_count = (size_t)f->nblocks * f->ngroups * 8;
        memcpy(blocks_buf, f->blocks, in_bytes);
        memset(out_buf, 0, out_count * sizeof(int32_t));

        const uint32_t phys_blocks = (uint32_t)(uintptr_t)blocks_buf & 0xFFFFFFu;
        const int rc = pebble_v2_run(f->bits, blocks_buf, f->nblocks, f->ngroups,
                                     f->x, out_buf);
        if (rc != 0) {
            debugf("T64PB,FAIL,reason=run_rc,name=%s,rc=%d\n", f->name, rc);
            ok = false;
            continue;
        }

        debugf("T64PB,CMD,phys_blocks=%06x,words=%u,w0=%08x,w1=%08x,w2=%08x,"
               "w3=%08x,w4=%08x,w5=%08x,w6=%08x\n",
               (unsigned)phys_blocks, (unsigned)dbg_words,
               (unsigned)dbg_cmd[0], (unsigned)dbg_cmd[1], (unsigned)dbg_cmd[2],
               (unsigned)dbg_cmd[3], (unsigned)dbg_cmd[4], (unsigned)dbg_cmd[5],
               (unsigned)dbg_cmd[6]);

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

        /* TEMP diagnostic: print the DMEM image the overlay copied over the
         * out buffer (base DMEM 0x200) for the first matrix only. */
        if (i == 0) {
            const uint32_t *d0 = (const uint32_t *)(const void *)pebble_v2_last_raw();
            const uint32_t *d1 = d0 + 136; /* second dump: +544 B */
            debugf("T64PB,DIN,hdr200=%08x,%08x,magic2f0=%08x,%08x\n",
                   (unsigned)d0[0], (unsigned)d0[1],
                   (unsigned)d0[60], (unsigned)d0[61]);
            debugf("T64PB,DMEM,magic2f0=%08x,%08x\n",
                   (unsigned)d1[60], (unsigned)d1[61]);
            debugf("T64PB,DIN,out300=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
                   (unsigned)d0[64], (unsigned)d0[65], (unsigned)d0[66], (unsigned)d0[67],
                   (unsigned)d0[68], (unsigned)d0[69], (unsigned)d0[70], (unsigned)d0[71]);
            debugf("T64PB,DIN,vars400=%08x,%08x,%08x,%08x,%08x,%08x\n",
                   (unsigned)d0[128], (unsigned)d0[129], (unsigned)d0[130],
                   (unsigned)d0[131], (unsigned)d0[132], (unsigned)d0[133]);
            debugf("T64PB,DMEM,coef220=%08x,%08x,%08x,%08x\n",
                   (unsigned)d1[8], (unsigned)d1[9], (unsigned)d1[10], (unsigned)d1[11]);
            debugf("T64PB,DMEM,coef2e0=%08x,%08x,%08x,%08x\n",
                   (unsigned)d1[56], (unsigned)d1[57], (unsigned)d1[58], (unsigned)d1[59]);
            debugf("T64PB,DMEM,out300=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
                   (unsigned)d1[64], (unsigned)d1[65], (unsigned)d1[66], (unsigned)d1[67],
                   (unsigned)d1[68], (unsigned)d1[69], (unsigned)d1[70], (unsigned)d1[71]);
            debugf("T64PB,DMEM,out320=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
                   (unsigned)d1[72], (unsigned)d1[73], (unsigned)d1[74], (unsigned)d1[75],
                   (unsigned)d1[76], (unsigned)d1[77], (unsigned)d1[78], (unsigned)d1[79]);
            debugf("T64PB,DMEM,out3e0=%08x,%08x,%08x,%08x\n",
                   (unsigned)d1[120], (unsigned)d1[121], (unsigned)d1[122], (unsigned)d1[123]);
            debugf("T64PB,DMEM,vars400=%08x,%08x,%08x,%08x,%08x,%08x\n",
                   (unsigned)d1[128], (unsigned)d1[129], (unsigned)d1[130],
                   (unsigned)d1[131], (unsigned)d1[132], (unsigned)d1[133]);
        }
    }

    /* TEMP diagnostic: re-read the DMEM image after a delay, to tell a
     * sync/race apart from a command that never ran. */
    wait_ms(3000);
    data_cache_hit_invalidate((void *)(const void *)pebble_v2_last_raw(), 1088);
    {
        const uint32_t *d1 = (const uint32_t *)(const void *)pebble_v2_last_raw() + 136;
        debugf("T64PB,LATE,coef220=%08x,%08x,%08x,%08x\n",
               (unsigned)d1[8], (unsigned)d1[9], (unsigned)d1[10], (unsigned)d1[11]);
        debugf("T64PB,LATE,out300=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
               (unsigned)d1[64], (unsigned)d1[65], (unsigned)d1[66], (unsigned)d1[67],
               (unsigned)d1[68], (unsigned)d1[69], (unsigned)d1[70], (unsigned)d1[71]);
        debugf("T64PB,LATE,vars400=%08x,%08x,%08x,%08x,%08x,%08x\n",
               (unsigned)d1[128], (unsigned)d1[129], (unsigned)d1[130],
               (unsigned)d1[131], (unsigned)d1[132], (unsigned)d1[133]);
    }
    debugf("T64PB,DONE,ok=%d\n", ok ? 1 : 0);
    for (;;)
        wait_ms(1000);
}
