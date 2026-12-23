/* host_state IMAGEDIR OUT: the state after all but the last token of each built-in prompt, for mkrom.py --state. Format: n1_state.h */
#include <stdio.h>
#include <stdlib.h>
#define N1_TOKEN
#include "n1.h"
#include "vocab.h"
#define N1_STATE_HOST
#include "n1_state.h"
#ifdef N1_THINK
#include "n1_think.h"
#endif
static FILE *cart, *sd, *out;
static void rd(FILE *f, void *d, uint64_t o, uint32_t n) { if (fseeko(f, o, 0) || fread(d, 1, n, f) != n) { puts("read"); exit(2); } }
static void n1_read(void *d, uint32_t o, uint32_t n) { rd(cart, d, o, n); }
static void n1_row(uint8_t *d, uint32_t r) { rd(sd, d, n1_row_at(r), N1_ROW_BYTES); }
static void w32(const void *p, int n) { for (int i = 0; i < n; i++) { uint32_t u; memcpy(&u, (const char *)p + 4 * i, 4); u = __builtin_bswap32(u); fwrite(&u, 4, 1, out); } }
/* prompt q as the demo will read it; prompt NPROMPT stands for a typed question, of which only the start is known */
static int prompt(int q, const uint16_t **ids) {
    static const uint16_t ask[] = { 49, 85, 394, 290, 26, 0 };     /* "Question:" */
    _Static_assert(sizeof ask / sizeof *ask == N1_ST_ASK + 1, "ask");
    if (q == NPROMPT) { *ids = ask; return N1_ST_ASK + 1; }
    *ids = prompts[q].ids;
#ifdef N1_THINK
    static uint16_t t[N1_WIN]; int m = strncmp(prompts[q].text, "Question", 8) ? 0 : n1_think_prompt(prompts[q].ids, prompts[q].n, t); if (m) { *ids = t; return m; }
#endif
    return prompts[q].n;
}
int main(int c, char **v) {
    char p[999]; snprintf(p, 999, "%s/cart.bin", v[1]); cart = fopen(p, "rb"); snprintf(p, 999, "%s/engram_rows.bin", v[1]); sd = fopen(p, "rb"); snprintf(p, 999, "%s/resident.bin", v[1]); FILE *f = fopen(p, "rb"); out = fopen(v[2], "wb");
    if (!cart || !sd || !f || !out) { puts("open"); return 2; } n1_res = malloc(N1_RESIDENT_BYTES); n1_buf = malloc(700000); rd(f, n1_res, 0, N1_RESIDENT_BYTES);
    static uint32_t h[64]; static const char im[64] = N1_IMAGE; uint32_t at = 256; h[2] = NPROMPT + 1;
    for (int q = 0; q <= NPROMPT; q++) { const uint16_t *ids; int n = prompt(q, &ids) - 1; if (n < 1 || n > N1_ST_POS) { puts("prompt length"); return 2; } h[20 + 2 * q] = at; h[21 + 2 * q] = n; at += N1_ST_HEAD + N1_ST_BLKS(n); }
    fwrite("N1STATE1", 1, 8, out); w32(h + 2, 2); fwrite(im, 1, 64, out); w32(h + 20, 44);
    static n1_state s; static n1_kvb kb[N1_WIN / 16 * N1_KVN]; static float y[2048] __attribute__((aligned(16)));
    for (int q = 0; q <= NPROMPT; q++) { const uint16_t *ids; int n = prompt(q, &ids) - 1; memset(&s, 0, sizeof s); memset(kb, 0, sizeof kb); n1_kv_init(s.kv, N1_KVN, kb); for (int i = 0; i < n; i++) n1_step(&s, ids[i], y);
        for (int i = 0; i < 128; i++) { uint16_t u = __builtin_bswap16(i < n ? ids[i] : 0); fwrite(&u, 2, 1, out); } w32(s.raw, 4 * N1_FEAT);
        for (int i = 0; i < N1_KVN; i++) { for (int k = 0; k < 4; k++) w32(s.kv[i].ks[k], N1_ST_POS); for (int k = 0; k < 4; k++) w32(s.kv[i].vs[k], N1_ST_POS); } fwrite(kb, 1, N1_ST_BLKS(n), out); }
    printf("%u bytes, %d prompts, err %s\n", at, NPROMPT, n1_err ? n1_err : "none"); return n1_err || fclose(out) != 0;
}
