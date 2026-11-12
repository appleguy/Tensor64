/* Independent C oracle for exact one-command 256-position ValueDot sum.
 * Test vectors are synthetic, NOT actual trained T75 heads and NOT RSP replay.
 * The RSP overlay must independently be checked in a simulator before ABBA. */
#include <stdint.h>
#include <stdbool.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

enum { CONTEXT=256, DIM=64, SAMPLES=128 };
static uint32_t seed = 0x750c0de1U;
static uint32_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }
static int16_t w[CONTEXT];
static int8_t v[CONTEXT][DIM];

static bool one(unsigned sample, uint32_t *fingerprint) {
    for (unsigned t=0;t<CONTEXT;t++) {
        w[t] = sample == 0 ? 32767 : sample == 1 ? 0 : (int16_t)(rnd() % 32768);
        for (unsigned d=0;d<DIM;d++)
            v[t][d] = sample == 0 ? -128 : sample == 1 ? 127 : (int8_t)(rnd() & 255);
    }
    for (unsigned d=0;d<DIM;d++) {
        int64_t half[2]={0,0}, total=0;
        for (unsigned t=0;t<CONTEXT;t++) {
            half[t / 128] += (int32_t)w[t] * v[t][d];
            total += (int32_t)w[t] * v[t][d];
        }
        if (half[0]<INT32_MIN || half[0]>INT32_MAX ||
            half[1]<INT32_MIN || half[1]>INT32_MAX ||
            total<INT32_MIN || total>INT32_MAX)
            return false;
        /* Old: two separate int32 SP outputs plus CPU int64 checked sum.
         * New: one int32 SP output with the same 256 additions mod 2^32.
         * Exact because worst-case magnitude is <= 1073709056. */
        int32_t old=(int32_t)(half[0]+half[1]);
        uint32_t acc=0;
        for (unsigned t=0;t<CONTEXT;t++)
            acc+=(uint32_t)((int32_t)w[t] * v[t][d]);
        int32_t newer=(int32_t)acc;
        if (old!=newer || (int64_t)newer!=total) return false;
        *fingerprint=(*fingerprint ^ (uint32_t)newer)*16777619U;
    }
    return true;
}
int main(void) {
    uint32_t hash=2166136261U;
    for (unsigned k=0;k<SAMPLES;k++) {
        if (!one(k,&hash)) {
            fprintf(stderr,"FAIL sample=%u\n",k);
            return EXIT_FAILURE;
        }
    }
    printf("PASS %u/%u synthetic heads; exact C two-half vs 256-dot; FNV1a=%08x; max_abs=1073709056\n",
           SAMPLES,SAMPLES,hash);
    return EXIT_SUCCESS;
}
