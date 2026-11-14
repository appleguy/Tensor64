/* t-train.17.7 edge probe: runs the real host-C attention() (q quant, KV store, softmax, weight quant) and g3_trained_route()
 * on synthetic inputs. build: cc <FLAGS of dump/build_dump.py> -I<patched src e2e_decoder_v1> edge_probe.c -lm. usage: edge_probe attn|route in out */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "e2e_core.c"
#include "g3_trained_router.h"
static e_state S;
static int rd(const char *p, void *b, size_t n) { FILE *f = fopen(p, "rb"); if (!f) return 0; size_t r = fread(b, 1, n, f); fclose(f); return r == n; }
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    FILE *o = fopen(argv[3], "wb"); if (!o) return 3;
    if (!strcmp(argv[1], "attn")) {
        FILE *f = fopen(argv[2], "rb"); uint32_t n; if (!f || fread(&n, 4, 1, f) != 1 || n < 1 || n > E_CTX) return 4;
        for (unsigned p = 0; p < n; p++) {
            if (fread(S.k, 4, 128, f) != 128 || fread(S.v, 4, 128, f) != 128) return 4;
            S.pos = p; store_kv(&S, &e_cpu_backend, 0);
        }
        if (fread(S.q, 4, E_D, f) != E_D) return 4;
        S.pos = n - 1; bool ok = attention(&S, &e_cpu_backend, 0);
        uint32_t rc = ok; fwrite(&rc, 4, 1, o); fwrite(S.a, 4, E_D, o); fwrite(S.qcodes, 2, E_NH * E_HD, o); fwrite(S.qscale, 4, E_NH, o);
        fwrite(S.wscale, 4, E_NH, o); fwrite(S.wcodes, 2, E_NH * E_CTX, o);
    } else {
        size_t an = 2 * 512 + 10 * 10 * 512; float *asset = malloc(an * 4), src[512]; uint32_t init;
        FILE *f = fopen(argv[2], "rb"); if (!f || fread(&init, 4, 1, f) != 1 || fread(src, 4, 512, f) != 512 || fread(asset, 4, an, f) != an) return 4;
        float scratch[512], gates[10]; uint8_t ids[16] = {0};
        uint32_t rc = g3_trained_route(asset, 512, 10, 10, src, init, 1e-6f, scratch, ids, gates);
        fwrite(&rc, 4, 1, o); fwrite(ids, 1, 16, o); fwrite(gates, 4, 10, o);
    }
    fclose(o); return 0;
}
