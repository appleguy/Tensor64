#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static float frombits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    const uint32_t in[] = {0x00000000, 0xc036a384, 0xbe4b3300};
    float a[3], b[3], sa = 0.0f, sb = 0.0f;
    for (unsigned i = 0; i < 3; ++i) {
        volatile float x = frombits(in[i]);
        volatile float af = expf(x);
        volatile double wide = exp((double)x);
        volatile float bf = (float)wide;
        a[i] = af; b[i] = bf;
        volatile float na = sa + a[i], nb = sb + b[i];
        sa = na; sb = nb;
        printf("%u expf=%08x exp_cast=%08x sum_a=%08x sum_b=%08x\n", i, bits(a[i]), bits(b[i]), bits(sa), bits(sb));
    }
    for (unsigned i = 0; i < 3; ++i) {
        volatile float pa = a[i] / sa, pb = b[i] / sb;
        printf("%u prob_a=%08x prob_b=%08x\n", i, bits(pa), bits(pb));
    }
    return 0;
}
