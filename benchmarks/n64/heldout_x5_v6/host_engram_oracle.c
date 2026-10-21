/* Host cross-check of the Engram stand-in: the ROM's dequantize -> t64_quantize_act -> t64_gemv_i4_q6 on real kernels.
 * usage: host_engram_oracle proj.bin sectors.bin(8x512) e0,...,e7  -> prints scratch CRC32 (BE int32 bytes). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "x5v6_engram.h"
#include "t64_kernels.h"

static uint8_t *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)z); if (!b || fread(b, 1, (size_t)z, f) != (size_t)z) return NULL;
    fclose(f); *n = (size_t)z; return b;
}
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    size_t pn = 0, sn = 0; uint8_t *proj = slurp(argv[1], &pn), *sec = slurp(argv[2], &sn);
    if (!proj || !sec || pn != 512 * 512 / 2 + 512 * 512 / 256 || sn != 8 * 512) return 3;
    unsigned ent[8]; const char *p = argv[3];
    for (unsigned j = 0; j < 8; ++j) { ent[j] = (unsigned)strtoul(p, (char **)&p, 10); if (*p == ',') ++p; }
    static float x[512]; static int16_t act[512] __attribute__((aligned(16))); static int32_t sums[8], dots[512];
    for (unsigned j = 0; j < 8; ++j) x5e_decode_row(sec + j * 512, ent[j], x + j * 64);
    t64_quant q = {act, sums, 0.0f, 512};
    t64_mat m = {512, 512, proj, proj + 512 * 512 / 2};
    if (!t64_quantize_act(x, 512, &q) || !t64_gemv_i4_q6(&m, &q, dots)) return 4;
    printf("%08x\n", x5e_crc32_i32be(dots, 512));
    return 0;
}
