/* Stage A, PC side. Appended after q4_fold.c and host_tile.c, linked with the
 * HD_TRACE model object. Writes bands.h: three layer-0 bands from the console
 * file, their real inputs (first token of prompt 0) and the PC kernel's sums. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "haidass_fixed.h"

static uint8_t *pc, *con;
static float in_qkv[512], in_gate[512], in_down[1792];
static unsigned got;

static uint32_t be(const uint8_t *p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

const void *hd_need(unsigned block, size_t bytes)
{
    uint32_t sector;
    memcpy(&sector, pc + 512 + 32 * (size_t)block + 20, 4);
    (void)bytes;
    return pc + (size_t)sector * 512;
}

void hd_trace(int kind, int layer, const float *in, const float *out)
{
    (void)out;
    if (layer) return;
    if (kind == 1) { memcpy(in_qkv, in, sizeof in_qkv); got |= 1; }
    if (kind == 9) { memcpy(in_gate, in, sizeof in_gate); got |= 2; }
    if (kind == 10) { memcpy(in_down, in, sizeof in_down); got |= 4; }
}

static uint8_t *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    const size_t size = (size_t)ftell(f);
    rewind(f);
    uint8_t *p = aligned_alloc(4096, (size + 4095) / 4096 * 4096);
    if (!p || fread(p, 1, size, f) != size) { perror(path); exit(1); }
    fclose(f);
    return p;
}

static uint32_t fnv(uint32_t h, uint32_t v) { return (h ^ v) * 16777619u; }

int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    pc = slurp(argv[1]);
    con = slurp(argv[2]);
    static HdState st;
    hd_init(&st, HD_ALL8);
    if (hd_step(&st, atoi(argv[3]), NULL) < 0 || got != 7) return 1;
    static const struct { const char *name; unsigned block, cols; } band[3] = {
        {"qkv", HD_B_LAYER + HD_L_QKV, 512},
        {"gate_up", HD_B_LAYER + HD_L_GATE, 512},
        {"down768", HD_B_LAYER + HD_L_DOWN + 2, 768},
    };
    const float *input[3] = {in_qkv, in_gate, in_down + 1024};
    for (int i = 0; i < 3; i++) {
        const unsigned bytes = band[i].cols / 256 * 8 * 1184;
        const uint32_t sector = be(con + 512 + 32 * (size_t)band[i].block + 20);
        const uint8_t *data = con + (size_t)sector * 512;
        const int same = !memcmp(data, hd_need(band[i].block, bytes), bytes);
        static struct tb_pk_input in;
        static struct tb_pk_sp sp;
        static float out[64];
        if (!tb_pk_prepare(&in, TB_PK_Q4, input[i], band[i].cols) ||
            !tb_pk_project_q4_fold(&sp, &in, data, bytes, 64, out)) return 1;
        uint32_t raw = 2166136261u, res = 2166136261u;
        for (int k = 0; k < 64; k++) raw = fnv(raw, (uint32_t)q4f_return[0].sum[k]);
        for (int k = 0; k < 8; k++) raw = fnv(raw, q4f_return[0].last[k]);
        for (int k = 0; k < 64; k++) { uint32_t u; memcpy(&u, &out[k], 4); res = fnv(res, u); }
        fprintf(stderr, "PC %s raw=%08x out=%08x sum0=%d console_bytes_equal=%d\n",
                band[i].name, raw, res, (int)q4f_return[0].sum[0], same);
        printf("static const uint32_t in%d[%u] = {", i, band[i].cols);
        for (unsigned k = 0; k < band[i].cols; k++) { uint32_t u; memcpy(&u, &input[i][k], 4); printf("0x%08x,", u); }
        printf("};\nstatic _Alignas(16) uint8_t band%d[%u] = {", i, bytes);
        for (unsigned k = 0; k < bytes; k++) printf("%u,", data[k]);
        printf("};\nstatic const int32_t pc_sum%d[64] = {", i);
        for (int k = 0; k < 64; k++) printf("%d,", (int)q4f_return[0].sum[k]);
        printf("};\nstatic const uint32_t pc_raw%d = 0x%08xu, pc_out%d = 0x%08xu;\n", i, raw, i, res);
    }
    return 0;
}
