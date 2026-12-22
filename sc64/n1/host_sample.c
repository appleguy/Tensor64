/* host_sample IMAGEDIR temp rep top_p top_k seed ngen id id ...
 * repo/sc64/n1/host_token.c with n1_sample on the generated tokens. Prints "T pos token logit_crc" per generated token.
 * cc -O3 -std=gnu11 -ffp-contract=off -I<dir with n1.h and n1_map.h> host_sample.c -lm */
#include <stdio.h>
#include <stdlib.h>
#define N1_TOKEN
#include "n1.h"
#include "sampler.h"
static FILE *cart, *sd;
static void rd(FILE *f, void *d, uint64_t o, uint32_t n) { if (fseeko(f, o, 0) || fread(d, 1, n, f) != n) { puts("read"); exit(2); } }
static void n1_read(void *d, uint32_t o, uint32_t n) { rd(cart, d, o, n); }
static void n1_row(uint8_t *d, uint32_t r) { rd(sd, d, n1_row_at(r), N1_ROW_BYTES); }
int main(int c, char **v) {
    if (c < 9) return 2;
    char p[999]; snprintf(p, 999, "%s/cart.bin", v[1]); cart = fopen(p, "rb"); snprintf(p, 999, "%s/engram_rows.bin", v[1]); sd = fopen(p, "rb"); snprintf(p, 999, "%s/resident.bin", v[1]); FILE *f = fopen(p, "rb");
    n1_res = malloc(N1_RESIDENT_BYTES); n1_buf = malloc(700000); rd(f, n1_res, 0, N1_RESIDENT_BYTES);
    n1_samp s = { strtof(v[2], 0), strtof(v[3], 0), strtof(v[4], 0), atoi(v[5]), (uint32_t)strtoul(v[6], 0, 10) };
    static n1_state st; static n1_kvb kb[N1_WIN / 16 * N1_KVN]; n1_kv_init(st.kv, N1_KVN, kb); static float y[2048]; int ngen = atoi(v[7]), n = c - 8, t = 0;
    for (int i = 0; i < N1_WIN && i < n - 1 + ngen; i++) {
        t = n1_step(&st, i < n ? atoi(v[8 + i]) : t, y);
        if (i < n - 1) continue;
        uint32_t crc = n1_crcf(y, 2048); int greedy = t;
        t = n1_sample(y, st.ids + n, i - n + 1, &s);
        if (!(s.temp > 0.f) && t != greedy) { fputs("greedy mismatch\n", stderr); return 3; }
        printf("T %d %d %08x\n", i, t, crc); if (!t) break;
    }
    fprintf(stderr, "err %s, clips %u\n", n1_err ? n1_err : "none", n1_sat); return n1_err != 0;
}
