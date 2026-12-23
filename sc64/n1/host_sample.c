/* host_sample IMAGEDIR temp rep top_p top_k seed ngen id id ...
 * repo/sc64/n1/host_token.c with n1_sample on the generated tokens. Prints "T pos token logit_crc" per generated token.
 * cc -O3 -std=gnu11 -ffp-contract=off -I<dir with n1.h and n1_map.h> host_sample.c -lm */
#include <stdio.h>
#include <stdlib.h>
#define N1_TOKEN
#include "n1.h"
#include "sampler.h"
#define N1_FACT_HOST
#define N1_STATE_HOST
#include "n1_state.h"
#include "n1_fact.h"
#include "n1_think.h"
static FILE *cart, *sd, *rowlog;              /* ROWLOG=file: rows in request order, for the emulator ROM */
static void rd(FILE *f, void *d, uint64_t o, uint32_t n) { if (fseeko(f, o, 0) || fread(d, 1, n, f) != n) { puts("read"); exit(2); } }
static void n1_read(void *d, uint32_t o, uint32_t n) { rd(cart, d, o, n); }
static void n1_row(uint8_t *d, uint32_t r) { rd(sd, d, n1_row_at(r), N1_ROW_BYTES); if (rowlog) { uint8_t h[8] = { r >> 24, r >> 16, r >> 8, r }, x[N1_ROW_LOG - 8] = { 0 }; memcpy(x, d, N1_ROW_BYTES); fwrite(h, 1, 8, rowlog); fwrite(x, 1, sizeof x, rowlog); } }
int main(int c, char **v) {
    if (c < 9) return 2;
    char p[999]; snprintf(p, 999, "%s/cart.bin", v[1]); cart = fopen(p, "rb"); snprintf(p, 999, "%s/engram_rows.bin", v[1]); sd = fopen(p, "rb"); snprintf(p, 999, "%s/resident.bin", v[1]); FILE *f = fopen(p, "rb");
    if (getenv("ROWLOG")) rowlog = fopen(getenv("ROWLOG"), "ab");
    n1_res = malloc(N1_RESIDENT_BYTES); n1_buf = malloc(700000); rd(f, n1_res, 0, N1_RESIDENT_BYTES);
    n1_samp s = { strtof(v[2], 0), strtof(v[3], 0), strtof(v[4], 0), atoi(v[5]), (uint32_t)strtoul(v[6], 0, 10) };
    static n1_state st; static n1_kvb kb[N1_WIN / 16 * N1_KVN]; n1_kv_init(st.kv, N1_KVN, kb); static float y[2048]; int ngen = atoi(v[7]), n = c - 8, t = 0;
    int stop[64], nstop = 0; for (char *e = getenv("N1_STOP"); e && *e && nstop < 64; e += *e == ',') stop[nstop++] = strtol(e, &e, 10);   /* pieces with a newline */
    int nf = getenv("N1_NF") ? atoi(getenv("N1_NF")) : 0; static uint16_t all[N1_WIN]; for (int i = 0; i < n && i < N1_WIN; i++) all[i] = atoi(v[8 + i]);   /* N1_NF: the first ids are a fact's */
    n1_think th = { 0 }; static uint16_t tp[N1_WIN];      /* N1_THINK in the environment: as demo.c built with -DN1_THINK */
    if (getenv("N1_THINK")) { int m = n1_think_prompt(all, n, tp); th.phase = m ? N1_THOUGHT : N1_ANSWER; if (m) { memcpy(all, tp, 2 * m); n = m; } }
    int start = n;
    for (int i = 0; i < N1_WIN && i < n - 1 + ngen; i++) {
        int fed = i < n ? all[i] : t; if (th.phase == N1_CUE) fed = n1_think_next(&th);
        t = n1_step(&st, fed, y);
        if (i < n - 1) continue;
        uint32_t crc = n1_crcf(y, 2048); int greedy = t;
        if (th.phase == N1_CUE) { if (n1_think_cued(&th)) { printf("T %d %d %08x\n", i, t, crc); continue; } start = i + 1; }
        if (nf && th.phase != N1_THOUGHT) n1_fact_bias(y, all, nf, all + nf, n - nf, getenv("N1_BIAS") ? atof(getenv("N1_BIAS")) : N1_FACT_BIAS_HAND);   /* N1_BIAS: a searched card's */
        if (nf) { greedy = 0; for (int k = 1; k < 2048; k++) if (y[k] > y[greedy]) greedy = k; }
        t = n1_sample(y, st.ids + start, i - start + 1, &s);
        if (!(s.temp > 0.f) && t != greedy) { fputs("greedy mismatch\n", stderr); return 3; }
        printf("T %d %d %08x\n", i, t, crc);
        if (th.phase) { n1_think_take(&th, t); if (th.phase == N1_OVER) break; continue; }
        if (!t) break;
        int cut = 0; for (int k = 0; k < nstop; k++) cut |= t == stop[k]; if (cut && i > n - 1) break;
    }
    fprintf(stderr, "err %s, clips %u\n", n1_err ? n1_err : "none", n1_sat); return n1_err != 0;
}
