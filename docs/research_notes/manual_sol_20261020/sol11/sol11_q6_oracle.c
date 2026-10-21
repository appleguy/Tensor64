/* SOL11 task-local host Q6 oracle (read-only Tensor64 kernel source).
 * CLI: sol11_q6_oracle fused_1024x512.bin mem512_f32be.bin q6_1024_i32be.bin
 * Output bytes are bitwise-comparable with the N64 RSP's unpacked Q6 values.
 * Does NOT yet compute CPU gate/residual: intentionally smallest next increment.
 */
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "t64_kernels.h"
enum { D = 512, ROWS = 1024, CODES = ROWS * D / 2,
       SCALES = ROWS * D / 256, INPUT_BYTES = CODES + SCALES };
static uint8_t weights[INPUT_BYTES];
static float mem[D];
static int16_t acts[D] __attribute__((aligned(16)));
static int32_t sums[D / 64], q6[ROWS];
static uint32_t rdbe32(const uint8_t *p) {
    return ((uint32_t)p[0]<<24) | ((uint32_t)p[1]<<16)
         | ((uint32_t)p[2]<<8) | (uint32_t)p[3];
}
static bool read_exact(const char *path, void *dst, size_t len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }
    size_t got = fread(dst, 1, len, f);
    int extra = fgetc(f);
    bool ok = got == len && extra == EOF && !ferror(f);
    fclose(f);
    if (!ok) fprintf(stderr, "unexpected input size: %s\n", path);
    return ok;
}
int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s fused.bin mem_f32be.bin q6_i32be.bin\n", argv[0]);
        return 2;
    }
    if (!read_exact(argv[1], weights, sizeof weights)) return 3;
    uint8_t raw[D * 4];
    if (!read_exact(argv[2], raw, sizeof raw)) return 4;
    for (int i = 0; i < D; ++i) {
        uint32_t bits = rdbe32(raw + 4 * i);
        memcpy(mem + i, &bits, sizeof bits);
        if (!isfinite(mem[i])) return 5;
    }
    t64_quant q = {acts, sums, 0.0f, D};
    t64_mat w = {ROWS, D, weights, weights + CODES};
    if (!t64_quantize_act(mem, D, &q)) return 6;
    if (!t64_gemv_i4_q6(&w, &q, q6)) return 7;
    FILE *out = fopen(argv[3], "wb");
    if (!out) { perror(argv[3]); return 8; }
    for (int i = 0; i < ROWS; ++i) {
        uint32_t x = (uint32_t)q6[i];
        uint8_t be[4] = {(uint8_t)(x>>24), (uint8_t)(x>>16),
                         (uint8_t)(x>>8), (uint8_t)x};
        if (fwrite(be, 1, 4, out) != 4) { fclose(out); return 9; }
    }
    if (fclose(out)) return 10;
    fprintf(stdout, "PASS: quantized fused GEMV, 1024 Q6 values, act_scale=%.9g\n", q.scale);
    return 0;
}
