/* Stage A: the real RSP kernel on three real bands against host_tile.c. */
#include "q4_fold.c"
#include "../sc64aux.h"
#include "bands.h"

static uint32_t fnv(uint32_t h, uint32_t v) { return (h ^ v) * 16777619u; }

static unsigned one(const char *name, const uint32_t *bits, unsigned cols, const uint8_t *band,
                    const int32_t *pc_sum, uint32_t pc_raw, uint32_t pc_out)
{
    static struct tb_pk_input in;
    static struct tb_pk_sp sp;
    static _Alignas(16) float x[768], out[64];
    const size_t bytes = cols / 256 * 8 * 1184;
    memcpy(x, bits, cols * 4);
    data_cache_hit_writeback_invalidate((void *)band, bytes);
    if (!tb_pk_prepare(&in, TB_PK_Q4, x, cols) || !tb_pk_q4f_start(&sp, &in, band, bytes, 0) ||
        !tb_pk_q4f_join(&sp, 0)) goto fail;   /* loads the microcode */
    const uint32_t t0 = TICKS_READ();
    if (!tb_pk_q4f_start(&sp, &in, band, bytes, 0) || !tb_pk_q4f_join(&sp, 0)) goto fail;
    const uint32_t ticks = TICKS_READ() - t0;
    tb_pk_q4f_convert(0, out);
    uint32_t raw = 2166136261u, res = 2166136261u;
    unsigned differ = 0;
    for (int k = 0; k < 64; k++) {
        raw = fnv(raw, (uint32_t)q4f_return[0].sum[k]);
        differ += q4f_return[0].sum[k] != pc_sum[k];
    }
    for (int k = 0; k < 8; k++) raw = fnv(raw, q4f_return[0].last[k]);
    for (int k = 0; k < 64; k++) { uint32_t u; memcpy(&u, &out[k], 4); res = fnv(res, u); }
    debugf("HDA,%s,raw=%08lx,pc_raw=%08lx,out=%08lx,pc_out=%08lx,sums_differ=%u,rsp_us=%lu\n", name,
           (unsigned long)raw, (unsigned long)pc_raw, (unsigned long)res, (unsigned long)pc_out, differ,
           (unsigned long)TICKS_TO_US(ticks));
    return raw != pc_raw || res != pc_out || differ;
fail:
    debugf("HDA,%s,kernel_failed\n", name);
    return 1;
}

int main(void)
{
    debug_init_isviewer();
    unsigned bad = one("qkv", in0, 512, band0, pc_sum0, pc_raw0, pc_out0);
    bad += one("gate_up", in1, 512, band1, pc_sum1, pc_raw1, pc_out1);
    bad += one("down768", in2, 768, band2, pc_sum2, pc_raw2, pc_out2);
    debugf("HDA,END,bad=%u\n", bad);
    for (;;) sc64aux_poll();
}
