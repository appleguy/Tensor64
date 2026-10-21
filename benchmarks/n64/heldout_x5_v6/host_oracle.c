#include "e2e_core.h"
#ifndef X5V6_G
#define X5V6_G 3
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rd32be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static uint8_t *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return NULL; }
    long z = ftell(f); if (z <= 0 || fseek(f, 0, SEEK_SET)) { fclose(f); return NULL; }
    uint8_t *p = aligned_alloc(64, ((size_t)z + 63u) & ~63u);
    if (!p || fread(p, 1, (size_t)z, f) != (size_t)z) { free(p); fclose(f); return NULL; }
    fclose(f); *n = (size_t)z; return p;
}
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    size_t wn = 0, pn = 0; uint8_t *weights = read_file(argv[1], &wn), *prompts = read_file(argv[2], &pn);
    if (!weights || !prompts || pn < 276 || memcmp(prompts, "T64PRM01", 8) ||
        rd32be(prompts + 8) != 1 || rd32be(prompts + 12) != 1 || rd32be(prompts + 16) != 128) return 3;
    static e_model m; static e_state s;
    if (!e_model_load(&m, weights, wn) || (m.n_layers != 3 && m.n_layers != 2 * X5V6_G)) return 4;
    e_state_reset(&s);
    const uint8_t *ids = prompts + 20; int token = 0;
    /* Prefill positions 0..123 untimed, without logits (same as v4 prefill) */
    for (unsigned i = 0; i < 124; ++i) {
        unsigned id = ((unsigned)ids[2*i] << 8) | ids[2*i+1];
        token = e_step(&m, &s, &e_cpu_backend, id, false); if (token < 0) return 5;
    }
    /* Timed steady-state window positions 124..127 with logits */
    for (unsigned i = 124; i < 128; ++i) {
        unsigned id = ((unsigned)ids[2*i] << 8) | ids[2*i+1];
        token = e_step(&m, &s, &e_cpu_backend, id, true);
        if (token < 0) return 6;
        printf("%u %08x\n", (unsigned)token, e_crc32_be_floats(s.logits, E_VOCAB));
    }
    if (s.pos != 128) return 7;
    free(weights); free(prompts); return 0;
}
