#include "t64_kernels.h"
#include "student_v1_oracle.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, sizeof u); return u; }
int main(void) {
    uint32_t state = 0x12345678u;
    for (unsigned n = 0; n < 1000000; ++n) {
        float x[3] = {0.0f, 0.0f, 0.0f}, a[3], b[3], ga, gb;
        uint32_t ia, ib;
        for (unsigned i = 1; i < 3; ++i) {
            state = state * 1664525u + 1013904223u;
            x[i] = -(float)(state & 0xffffffu) / 1048576.0f;
        }
        if (t64_router_softmax(x, 3, a, &ia, &ga) != T64_STATUS_OK ||
            !oracle_router_softmax(x, 3, b, &ib, &gb)) return 2;
        if (bits(ga) != bits(gb)) {
            printf("case=%u logits=%08x,%08x,%08x packed=%08x,%08x,%08x oracle=%08x,%08x,%08x ids=%u,%u gates=%08x,%08x\n",
                n, bits(x[0]), bits(x[1]), bits(x[2]), bits(a[0]), bits(a[1]), bits(a[2]),
                bits(b[0]), bits(b[1]), bits(b[2]), ia, ib, bits(ga), bits(gb));
            return 0;
        }
    }
    puts("no mismatch in 1000000 cases");
    return 0;
}
