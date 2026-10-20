#include "t64s.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    uint8_t data[9+4*3] = {'T','6','4','S',1,3,0,0,0,60,64,48,35,61,0,48,0,62,67,0,42};
    t64s_view_t score;
    assert(t64s_open(&score, data, sizeof(data)));
    assert(score.nsteps == 3);
    assert(t64s_step_at(&score, 0, 32000) == 0);
    assert(t64s_step_at(&score, 1333, 32000) == 0);
    assert(t64s_step_at(&score, 1334, 32000) == 1);
    assert(t64s_step_at(&score, 2667, 32000) == 2);
    assert(t64s_step_at(&score, UINT64_MAX, 32000) == 2);
    assert(t64s_row(&score, 1)[0] == 61);
    assert(t64s_row(&score, 3) == NULL);
    data[9] = 0x80;
    assert(!t64s_open(&score, data, sizeof(data)));
    data[9] = 60;
    assert(!t64s_open(&score, data, sizeof(data)-1));
    data[0] = '?';
    assert(!t64s_open(&score, data, sizeof(data)));
    if (argc > 1) {
        FILE *f = fopen(argv[1], "rb");
        assert(f);
        assert(fseek(f, 0, SEEK_END) == 0);
        long size = ftell(f);
        assert(size > 0 && size <= 9+4*T64S_MAX_STEPS);
        rewind(f);
        uint8_t *blob = malloc((size_t)size);
        assert(blob && fread(blob, 1, (size_t)size, f) == (size_t)size);
        fclose(f);
        assert(t64s_open(&score, blob, (size_t)size));
        assert(score.nsteps == 768); /* generated original 16-bar test */
        assert(t64s_row(&score, 0) && t64s_row(&score, 767));
        printf("PASS Python T64S fixture read by native C: steps=%u\n", score.nsteps);
        free(blob);
    }
    printf("PASS t64s native parser and sample clock\n");
    return 0;
}
