#include "mamba2_scan_ref.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc != 2) return 2;
    char *end = NULL;
    long rows = strtol(argv[1], &end, 10);
    if (!end || *end || rows < 1 || rows > 100000) return 2;
    for (long r = 0; r < rows; ++r) {
        int rv, cv;
        int16_t state[T64_MAMBA2_STATE_DIM];
        int16_t b[T64_MAMBA2_STATE_DIM];
        int16_t c[T64_MAMBA2_STATE_DIM];
        if (scanf("%d %d", &rv, &cv) != 2 || rv < -32768 || rv > 32767 ||
            cv < -32768 || cv > 32767) return 3;
        for (int n = 0; n < T64_MAMBA2_STATE_DIM; ++n) {
            int sv, bv, cvn;
            if (scanf("%d %d %d", &sv, &bv, &cvn) != 3 ||
                sv < -32768 || sv > 32767 || bv < -32768 || bv > 32767 ||
                cvn < -32768 || cvn > 32767) return 3;
            state[n] = (int16_t)sv;
            b[n] = (int16_t)bv;
            c[n] = (int16_t)cvn;
        }
        int64_t dot = t64_mamba2_scan_row_q15(state, b, c, (int16_t)rv, (int16_t)cv);
        printf("%" PRId64 "\n", dot);
        for (int n = 0; n < T64_MAMBA2_STATE_DIM; ++n)
            printf(n ? " %d" : "%d", state[n]);
        putchar('\n');
    }
    return 0;
}
