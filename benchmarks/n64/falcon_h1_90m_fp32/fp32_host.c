/* host driver: fp32_host BANK PROMPT_TOKENS N_NEW -> one line per generated token: "n id hidden_crc" */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fp32_falcon.h"
static int rd(void *u, uint64_t off, void *dst, uint32_t len) {
    FILE *f = u;
    return fseeko(f, (off_t)off, SEEK_SET) || fread(dst, 1, len, f) != len;
}
static float *g_kv[FALCON_LAYERS];
static int kv_load(void *u, int l, int n, float *dst) { (void)u; memcpy(dst, g_kv[l], (size_t)n * 256 * sizeof(float)); return 0; }
static int kv_store(void *u, int l, int pos, const float *src) { (void)u; memcpy(g_kv[l] + (size_t)pos * 256, src, 256 * sizeof(float)); return 0; }
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    static FalconCtx c;
    FILE *f = fopen(argv[1], "rb"), *pf = fopen(argv[2], "r");
    int n_new = atoi(argv[3]), prompt[512], np = 0;
    if (!f || !pf) return 2;
    while (fscanf(pf, "%d", &prompt[np]) == 1) ++np;
    c.rd = rd; c.user = f; c.kv_load = kv_load; c.kv_store = kv_store;
    int maxp = np + n_new;
    for (int l = 0; l < FALCON_LAYERS; ++l) g_kv[l] = calloc((size_t)maxp * 256, sizeof(float));
    c.kv = calloc((size_t)maxp * 256, sizeof(float));
    c.ssm = calloc((size_t)FALCON_LAYERS * 24 * 32 * 64, sizeof(float));
    c.conv = calloc((size_t)FALCON_LAYERS * 896 * 3, sizeof(float));
    float h[512]; int tok = prompt[0], id = 0;
    for (int pos = 0; pos < np + n_new - 1; ++pos) {
        if (pos < np) tok = prompt[pos];
        if (falcon_step(&c, tok, pos, h)) { fprintf(stderr, "step fail %d\n", pos); return 1; }
        if (pos >= np - 1) {
            if (falcon_argmax(&c, h, &id)) return 1;
            printf("%d %d %08x\n", pos - np + 1, id, falcon_crc(0, h, sizeof h));
            fflush(stdout);
            tok = id;
        }
    }
    return 0;
}
