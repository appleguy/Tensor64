/* host driver: fp32_host BANK PROMPT_TOKENS N_NEW [WINDOW] -> one line per generated token: "n id hidden_crc" */
#include <stdio.h>
#include <stdlib.h>
#include "fp32_monad.h"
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
