#pragma STDC FENV_ACCESS ON
#include <fenv.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "t64_kernels.h"

static float frombits(uint32_t u) { float x; memcpy(&x, &u, sizeof x); return x; }
static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, sizeof u); return u; }

int main(void) {
    const uint32_t input[] = {0x00000000, 0xc036a384, 0xbe4b3300};
    float logits[3], probabilities[3], gate;
    uint32_t expert, gates[2];
    int modes[] = {FE_TONEAREST, FE_UPWARD};
    int original = fegetround();
    if (original == -1) return 2;
    for (unsigned i = 0; i < 3; ++i) logits[i] = frombits(input[i]);
    for (unsigned m = 0; m < 2; ++m) {
        if (fesetround(modes[m])) return 3;
        t64_status status = t64_router_softmax(logits, 3, probabilities, &expert, &gate);
        printf("mode=%s status=%d expert=%u gate=%08x probabilities=%08x,%08x,%08x\n",
               m ? "upward" : "nearest", status, expert, bits(gate),
               bits(probabilities[0]), bits(probabilities[1]), bits(probabilities[2]));
        if (status != T64_STATUS_OK || expert != 0) return 4;
        gates[m] = bits(gate);
    }
    if (fesetround(original)) return 5;
    return gates[0] != gates[1] ? 0 : 6;
}
