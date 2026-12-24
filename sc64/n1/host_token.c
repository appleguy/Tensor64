/* host_token IMAGEDIR NEW id id ...: greedy tokens from the C decoder. Prints "T pos next logit_crc" per step */
#include <stdio.h>
#include <stdlib.h>
#define N1_TOKEN
static int g_site, g_pos;
#ifdef TRACE
#define N1_TRACE(n, c) printf("%d %d %s %08x\n", g_site, g_pos, n, c)
#define N1_SITE(i) (g_site = (i))
#endif
#include "n1.h"
static FILE *cart, *sd;
static void rd(FILE *f, void *d, uint64_t o, uint32_t n) { if (fseeko(f, o, 0) || fread(d, 1, n, f) != n) { puts("read"); exit(2); } }
static void n1_read(void *d, uint32_t o, uint32_t n) { rd(cart, d, o, n); }
static FILE *rowlog;                          /* ROWLOG=file: rows in request order, for the emulator ROM */
static void n1_row(uint8_t *d, uint32_t r) { rd(sd, d, n1_row_at(r), N1_ROW_BYTES); if (rowlog) { uint8_t h[8] = { r >> 24, r >> 16, r >> 8, r }, x[N1_ROW_LOG - 8] = { 0 }; memcpy(x, d, N1_ROW_BYTES); fwrite(h, 1, 8, rowlog); fwrite(x, 1, N1_ROW_LOG - 8, rowlog); } }
int main(int c, char **v) {
    char p[999]; snprintf(p, 999, "%s/cart.bin", v[1]); cart = fopen(p, "rb"); snprintf(p, 999, "%s/engram_rows.bin", v[1]); sd = fopen(p, "rb"); snprintf(p, 999, "%s/resident.bin", v[1]); FILE *f = fopen(p, "rb");
    if (getenv("ROWLOG")) rowlog = fopen(getenv("ROWLOG"), "ab");
    n1_res = malloc(N1_RESIDENT_BYTES); n1_buf = malloc(700000); rd(f, n1_res, 0, N1_RESIDENT_BYTES);
    static n1_state s; static n1_kvb kb[N1_WIN / 16 * N1_KVN]; n1_kv_init(s.kv, N1_KVN, kb); static float y[2048] __attribute__((aligned(16))); int n = c - 3, k = atoi(v[2]), t = 0;
    for (int i = 0; i < n + k && i < 128; i++) { g_pos = i; 
#ifdef N1_QUIET
        n1_quiet = i < n - 1;
#endif
        t = n1_step(&s, i < n ? atoi(v[3 + i]) : t, y); printf("T %d %d %08x\n", i, t, n1_crcf(y, 2048)); if (i >= n - 1 && !t) break; }
    fprintf(stderr, "err %s, clips %u\n", n1_err ? n1_err : "none", n1_sat); return n1_err != 0;
}
