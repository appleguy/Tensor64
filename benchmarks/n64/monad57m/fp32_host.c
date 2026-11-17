/* host driver: fp32_host BANK PROMPT_TOKENS N_NEW [WINDOW [ext]]  (ext = external-KV path as on the console, window 0) -> one line per generated token: "n id hidden_crc" */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fp32_monad.h"
static unsigned char *kvmem;
static int kvrd(void *u, uint64_t o, void *d, uint32_t n) { (void)u; memcpy(d, kvmem + o, n); return 0; }
static int kvwr(void *u, uint64_t o, const void *s, uint32_t n) { (void)u; memcpy(kvmem + o, s, n); return 0; }
static int rd(void *u, uint64_t off, void *dst, uint32_t len) {
    FILE *f = u;
    return fseeko(f, (off_t)off, SEEK_SET) || fread(dst, 1, len, f) != len;
}
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    static MonadCtx c;
    FILE *f = fopen(argv[1], "rb"), *pf = fopen(argv[2], "r");
    int n_new = atoi(argv[3]), window = argc > 4 ? atoi(argv[4]) : 0, prompt[512], np = 0;
    if (!f || !pf) return 2;
    while (fscanf(pf, "%d", &prompt[np]) == 1) ++np;
    c.rd = rd; c.user = f; c.window = window;
    c.cache = malloc((size_t)(window ? window : np + n_new) * 64 * 2 * 256 * sizeof(float));
    if (argc > 5) {
        kvmem = malloc((size_t)MONAD_MAXPOS * 64 * 2 * 256 * sizeof(float));
        c.kv_rd = kvrd; c.kv_wr = kvwr; c.kvbuf = malloc((size_t)MONAD_MAXPOS * 2 * 256 * sizeof(float));
    }
    float h[256]; int tok = prompt[0], id = 0;
    for (int pos = 0; pos < np + n_new - 1; ++pos) {
        if (pos < np) tok = prompt[pos];
        if (monad_step(&c, tok, pos, h)) { fprintf(stderr, "step fail %d\n", pos); return 1; }
        if (pos >= np - 1) {
            if (monad_argmax(&c, h, &id)) return 1;
            printf("%d %d %08x\n", pos - np + 1, id, monad_crc(0, h, sizeof h));
            fflush(stdout);
            tok = id;
        }
    }
    return 0;
}
