/* Host-only differential checks for both compile-time CPU attention capacities. */
#include "e2e_core.c"
#include <assert.h>
#include <stdlib.h>

int main(void) {
    e_state *s = calloc(1, sizeof(*s));
    assert(s);
    for (unsigned bank = 0; bank < E_NKV; bank++) {
        for (unsigned t = 0; t < E_CTX; t++) {
            s->ks[0][bank][t] = 1.0f;
            s->vs[0][bank][t] = 1.0f;
            for (unsigned d = 0; d < E_HD; d++) {
                s->kc[0][bank][((t >> 3) * E_HD + d) * 8 + (t & 7)] = (int8_t)((int)((t + d + bank) % 11) - 5);
                s->vc[0][bank][t * E_HD + d] = (int8_t)(bank + 1 + (t >= 128));
            }
        }
    }
    for (unsigned h = 0; h < E_NH; h++)
        for (unsigned d = 0; d < E_HD; d++) s->qcodes[h * E_HD + d] = (int16_t)((int)d - 32);
    assert(cpu_key(s, 0, s->qcodes, s->kdots));
    for (unsigned h = 0; h < E_NH; h++) for (unsigned t = 0; t < E_CTX; t++) {
        int32_t expected = 0;
        for (unsigned d = 0; d < E_HD; d++)
            expected += ((int)((t + d + h / 4) % 11) - 5) * ((int)d - 32);
        assert(s->kdots[h * E_CTX + t] == expected);
    }
    for (unsigned h = 0; h < E_NH; h++) for (unsigned t = 0; t < E_CTX; t++)
        s->wcodes[h * E_CTX + t] = (int16_t)(t % 17);
    assert(cpu_val(s, 0, s->wcodes, s->vdots));
    for (unsigned h = 0; h < E_NH; h++) {
        int32_t expected = 0;
        for (unsigned t = 0; t < E_CTX; t++)
            expected += (int32_t)(h / 4 + 1 + (t >= 128)) * (int32_t)(t % 17);
        for (unsigned d = 0; d < E_HD; d++) assert(s->vdots[h * E_HD + d] == expected);
    }
    const unsigned positions[] = {0, 127, E_CTX - 1};
    for (unsigned i = 0; i < sizeof(positions) / sizeof(positions[0]); i++) {
        unsigned p = positions[i];
        s->pos = p;
        assert(attention(s, &e_cpu_backend, 0)); /* zero queries give uniform weights */
        for (unsigned h = 0; h < E_NH; h++) for (unsigned d = 0; d < E_HD; d++) {
            float expected = (float)(h / 4 + 1) + (p >= 128 ? (float)(p - 127) / (float)(p + 1) : 0.0f);
            assert(fabsf(s->a[h * E_HD + d] - expected) < 0.001f);
        }
        for (unsigned h = 0; h < E_NH; h++)
            for (unsigned t = p + 1; t < E_CTX; t++) assert(s->wcodes[h * E_CTX + t] == 0);
    }
#if E_CTX_CFG == 256
    s->pos = 128;
    assert(attention(s, &e_cpu_backend, 0));
    assert(s->a[0] > 1.0f && s->a[0] < 1.01f);
#endif
    free(s);
    return 0;
}
