/* host check: host_layer IMAGEDIR inputs.bin; prints "site pos op crc" for the caller to compare */
#include <stdio.h>
#include <stdlib.h>
static int g_site, g_pos;
#define N1_TRACE(n, c) printf("%d %d %s %08x\n", g_site, g_pos, n, c)
#include "n1.h"
static FILE *cart;
static void n1_read(void *d, uint32_t o, uint32_t n) { if (fseek(cart, o, 0) || fread(d, 1, n, cart) != n) { puts("read"); exit(2); } }
int main(int c, char **v) {
    char p[999]; snprintf(p, 999, "%s/cart.bin", v[1]); cart = fopen(p, "rb"); snprintf(p, 999, "%s/resident.bin", v[1]); FILE *f = fopen(p, "rb");
    n1_res = malloc(N1_RESIDENT_BYTES); n1_buf = malloc(400000); if (fread(n1_res, 1, N1_RESIDENT_BYTES, f) != N1_RESIDENT_BYTES) return 2;
    f = fopen(v[2], "rb"); uint32_t h[2]; static n1_kv kv[15]; static n1_kvb kb[N1_WIN / 16 * N1_KVN]; n1_kv_init(kv, 15, kb); static float x[512]; if (fread(h, 4, 2, f) != 2) return 2;
    for (uint32_t s = 0; s < BE32(h[0]); s++) for (uint32_t q = 0; q < BE32(h[1]); q++) { uint32_t site; if (fread(&site, 4, 1, f) != 1 || fread(x, 4, 512, f) != 512) return 2;
        for (int i = 0; i < 512; i++) { uint32_t u; memcpy(&u, x + i, 4); u = BE32(u); memcpy(x + i, &u, 4); }
        g_site = BE32(site); g_pos = q; n1_core(x, g_site % 5, g_site / 5, &kv[g_site], q); }
    fprintf(stderr, "err %s, content clips %u\n", n1_err ? n1_err : "none", n1_sat); return n1_err != 0;
}
