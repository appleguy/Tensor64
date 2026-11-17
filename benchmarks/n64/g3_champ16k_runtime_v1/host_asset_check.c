/* Independent row comparison and rank-factor arithmetic against SOL5 kernels. */
#include "input_row.h"
#include "t64_kernels.h"
#include "rank_head.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *read_file(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f || fseek(f, 0, SEEK_END)) return NULL;
    long n = ftell(f);
    if (n <= 0 || fseek(f, 0, SEEK_SET)) { fclose(f); return NULL; }
    uint8_t *p = malloc((size_t)n);
    if (!p || fread(p, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(p); return NULL; }
    fclose(f); *size = (size_t)n; return p;
}
static uint32_t u32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static bool host_gemv(void *ctx, const e_mat *m, const e_quant *q, int32_t *out) {
    (void)ctx;
    t64_quant tq = {(int16_t *)q->act, (int32_t *)q->sums, q->scale, m->cols};
    return t64_gemv_i4_q6_exp((const t64_mat *)m, &tq, m->scale_exp, out);
}
static int check_head(const char *acp, const char *asp, const char *bcp, const char *bsp) {
    size_t n = 0; uint8_t *ac = read_file(acp, &n), *as = read_file(asp, &n);
    uint8_t *bc = read_file(bcp, &n), *bs = read_file(bsp, &n);
    if (!ac || !as || !bc || !bs) return 0;
    e_mat a = {128, 512, ac, as, 0}, b = {16384, 128, bc, bs, 0};
    e_backend be = {.gemv = host_gemv};
    e_quant q = {0}, refq = {0};
    float input[512], rank[128], reference_rank[128], logits[16384];
    int32_t out[16384], ref[16384];
    for (unsigned i = 0; i < 512; ++i) input[i] = ((int)(i * 17 % 97) - 48) / 23.0f;
    t64_quant tq = {q.act, q.sums, 0.0f, 512};
    if (!t64_quantize_act(input, 512, &tq)) return 0;
    q.scale = tq.scale; refq = q;
    if (!host_gemv(NULL, &a, &refq, ref)) return 0;
    for (unsigned i = 0; i < 128; ++i) reference_rank[i] = (float)ref[i] * (refq.scale / 64.0f);
    t64_quant rtq = {refq.act, refq.sums, 0.0f, 128};
    if (!t64_quantize_act(reference_rank, 128, &rtq)) return 0;
    refq.scale = rtq.scale;
    if (!host_gemv(NULL, &b, &refq, ref)) return 0;
    int best = 0;
    for (int i = 1; i < 16384; ++i) if (ref[i] > ref[best]) best = i;
    int actual = g3_rank_head(&be, NULL, &a, &b, &q, out, rank, logits);
    if (actual != best || memcmp(rank, reference_rank, sizeof(rank)) || memcmp(out, ref, sizeof(ref))) return 0;
    for (unsigned i = 0; i < 16384; ++i)
        if (logits[i] != (float)ref[i] * (refq.scale / 64.0f)) return 0;
    free(ac); free(as); free(bc); free(bs); return 1;
}
static int check_matrix(const char *cp, const char *sp, unsigned rows, unsigned cols) {
    size_t cn = 0, sn = 0; uint8_t *c = read_file(cp, &cn), *s = read_file(sp, &sn);
    if (!c || !s || cn != (size_t)rows * cols / 2 || sn != (size_t)rows * cols / 256) return 0;
    t64_mat m = {rows, cols, c, s};
    int16_t act[512]; int32_t sums[8] = {0};
    for (unsigned i = 0; i < cols; i++) { act[i] = (int16_t)((int)(i * 37 % 127) - 63); sums[i / 64] += act[i]; }
    t64_quant q = {act, sums, 1.0f, cols};
    int32_t *out = malloc((size_t)rows * sizeof(*out));
    if (!out || !t64_gemv_i4_q6(&m, &q, out)) return 0;
    for (unsigned r = 0; r < rows; r++) {
        int64_t accum = 0;
        for (unsigned g = 0; g < cols / 64; g++) {
            int32_t dot = 0;
            for (unsigned j = 0; j < 64; j++) {
                unsigned col = g * 64 + j;
                size_t tile = (size_t)g * (rows / 8) + r / 8;
                size_t p = tile * 256 + ((col % 64) / 4) * 16 + (r % 8) * 2;
                unsigned word = ((unsigned)c[p] << 8) | c[p + 1];
                dot += ((int)((word >> (4 * (col % 4))) & 15) - 8) * act[col];
            }
            size_t k = 2 * ((size_t)g * (rows / 8) + r / 8);
            int64_t prod = (int64_t)dot * (((unsigned)s[k] << 8) | s[k + 1]);
            accum += prod >= 0 ? prod / 512 : -((-prod + 511) / 512);
        }
        if (accum != out[r]) { fprintf(stderr, "factor mismatch row=%u\n", r); return 0; }
    }
    free(out); free(c); free(s); return 1;
}
int main(int argc, char **argv) {
    if (argc != 7) return 2;
    size_t n = 0, rn = 0; uint8_t *b = read_file(argv[1], &n), *rows = read_file(argv[2], &rn);
    if (!b || !rows || n < 64 || memcmp(b, "T64X5R01", 8) || u32(b + 8) != 5 ||
        rn != (size_t)16384 * G3_INPUT_ROW_BYTES) return 3;
    uint32_t co = u32(b + 16), cs = u32(b + 20), so = u32(b + 24), ss = u32(b + 28);
    if ((uint64_t)co + cs > n || (uint64_t)so + ss > n || cs != 16384u * 256u || ss != 16384u * 2u) return 4;
    t64_mat m = {16384, 512, b + co, b + so};
    for (unsigned r = 0; r < 16384; r++) {
        const uint8_t *row = rows + (size_t)r * G3_INPUT_ROW_BYTES;
        float decoded[G3_INPUT_DIM]; g3_input_decode(row, decoded);
        for (unsigned col = 0; col < 512; col++) {
            int code = t64_mat_get_code(&m, r, col);
            unsigned scale = t64_mat_get_scale_q15(&m, r, col / 64);
            if (code != g3_input_code(row, col) || scale != g3_input_scale(row, col / 64) ||
                decoded[col] != (float)code * ((float)scale / 32768.0f)) {
                fprintf(stderr, "row mismatch row=%u col=%u\n", r, col); return 5;
            }
        }
    }
    if (!check_matrix(argv[3], argv[4], 128, 512) || !check_matrix(argv[5], argv[6], 16384, 128)) return 6;
    if (!check_head(argv[3], argv[4], argv[5], argv[6])) return 7;
    puts("PASS: 16384 input rows; A/B q6 independent arithmetic; composed rank-128 head");
    free(rows); free(b); return 0;
}
