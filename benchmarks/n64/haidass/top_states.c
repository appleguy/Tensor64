/* Output states of the PC model for the first-pass test: the fixed model runs
 * free on each prompt line and every output layer call writes a record of
 * int32 winner of the full 8-bit scan, int32 answer flag, float x[512].
 * Usage: top_states fixed.bin prompts.txt states.bin */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "haidass_fixed.h"

static const uint8_t *fixed_file;
static uint32_t sectors[HD_BLOCKS], sizes[HD_BLOCKS];
static FILE *states;
static int32_t answer, calls;

const void *hd_need(unsigned block, size_t bytes)
{
    if (block >= HD_BLOCKS || bytes > sizes[block]) {
        fprintf(stderr, "bad block %u want %zu\n", block, bytes);
        exit(1);
    }
    return fixed_file + (size_t)sectors[block] * 512;
}

void hd_trace(int kind, int layer, const float *in, const float *out)
{
    (void)kind; (void)layer; (void)in; (void)out;
}

void hd_head_hook(const float *x, int best)
{
    const int32_t head[2] = {best, answer};
    fwrite(head, 4, 2, states);
    fwrite(x, 4, HD_HIDDEN, states);
    calls++;
}

int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    const size_t n = (size_t)ftell(f);
    rewind(f);
    uint8_t *p = aligned_alloc(4096, (n + 4095) / 4096 * 4096);
    if (!p || fread(p, 1, n, f) != n) return 1;
    fclose(f);
    fixed_file = p;
    for (unsigned i = 0; i < HD_BLOCKS; i++) {
        memcpy(&sectors[i], p + 512 + 32 * (size_t)i + 20, 4);
        memcpy(&sizes[i], p + 512 + 32 * (size_t)i + 24, 4);
    }
    states = fopen(argv[3], "wb");
    FILE *pf = fopen(argv[2], "r");
    if (!states || !pf) return 1;
    static HdState st;
    char line[8192];
    while (fgets(line, sizeof line, pf)) {
        int prompt[128], count = 0, best = -1;
        for (char *tok = strtok(line, " \n"); tok && count < 96; tok = strtok(NULL, " \n")) prompt[count++] = atoi(tok);
        hd_init(&st, HD_ALL8);
        for (int i = 0; i < count; i++) { answer = i == count - 1; best = hd_step(&st, prompt[i], NULL); }
        answer = 1;
        for (int g = 0; g < 31 && best > 0 && best != 36801 && best != 36802; g++) best = hd_step(&st, best, NULL);
        fprintf(stderr, "prompt done, %d states\n", calls);
        fflush(states);
    }
    return fclose(states) != 0;
}
