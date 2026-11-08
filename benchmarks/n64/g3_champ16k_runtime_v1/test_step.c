/* Exercise the actual staged e_step boundary on CPU, without fabricating layers. */
#include "e2e_core.h"
#include "g3_rank_head.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static e_model m;
static e_state s;
static unsigned calls;
static bool row(void *ctx, unsigned token, float *out) {
    (void)ctx; ++calls;
    if (token == 2) return false;
    for (unsigned i = 0; i < E_D; ++i) out[i] = (float)((int)(i % 17) - 8) / 16.0f;
    return true;
}
int main(void) {
    m.n_groups = 1; m.g3_read_input = row;
    for (unsigned i = 0; i < E_D; ++i) m.final_norm[i] = 1.0f;
    static unsigned char ac[128 * 512 / 2], as[128 * 512 / 256];
    static unsigned char bc[E_VOCAB * 128 / 2], bs[E_VOCAB * 128 / 256];
    memset(ac, 0x99, sizeof(ac)); memset(bc, 0x99, sizeof(bc));
    for (unsigned i = 0; i < sizeof(as); i += 2) { as[i] = 0x40; as[i+1] = 0; }
    for (unsigned i = 0; i < sizeof(bs); i += 2) { bs[i] = 0x40; bs[i+1] = 0; }
    m.g3_head_a = (e_mat){128, 512, ac, as};
    m.g3_head_b = (e_mat){E_VOCAB, 128, bc, bs};
    if (e_step(&m, &s, &e_cpu_backend, 2, true) != -1 || s.pos != 0 || calls != 1) return 1;
    int got = e_step(&m, &s, &e_cpu_backend, 1, true);
    if (got != 0 || s.pos != 1 || calls != 2) return 2;
    for (unsigned i = 1; i < E_VOCAB; ++i) if (s.logits[i] != s.logits[0]) return 3;
    m.g3_head_b.rows = 1;
    if (e_step(&m, &s, &e_cpu_backend, 1, true) != -1) return 4;
    puts("e_step streamed input and rank head CPU boundary: PASS");
    return 0;
}
