/* Opt-in host probe. The native TB_ROUTE hook runs after all 24 router dots
 * and top-four normalization, but before the expert dispatch and combine. */
#include <stdio.h>
#include <stdlib.h>
#include "tinybrain.h"

static void capture(int pos, int layer, int *ids, float *prob);
#define TB_ROUTE capture
#include "tinybrain.c"
#define main original_host_main
#include "host.c"
#undef main

enum { NATIVE = 4, MASS95 = 95 };
static int policy, start_position;
static int selections, bundles;
static unsigned seen[(TB_CONTEXT + TILE - 1) / TILE][LAYERS];
static int routes[TB_CONTEXT][LAYERS][SELECTED];

static int retained(int mode, const float *prob) {
    if (mode != MASS95) return mode;
    return (prob[0] + prob[1] + prob[2]) >= .95f ? 3 : 4;
}

static void capture(int pos, int layer, int *ids, float *prob) {
    int count = retained(policy, prob);
    if (count < SELECTED) {
        float mass = 0;
        for (int r = 0; r < count; ++r) mass += prob[r];
        for (int r = 0; r < count; ++r) prob[r] /= mass;
        /* No native expert has ID -1. Defined zero outputs for skipped
         * ranks preserve the existing ordered combine without stale data. */
        struct token_state *s = &tile[(pos - start_position) % TILE];
        for (int r = count; r < SELECTED; ++r) {
            ids[r] = -1;
            prob[r] = 0;
            memset(s->ffn.result[r], 0, sizeof(s->ffn.result[r]));
        }
    }
    unsigned *mask = &seen[(pos - start_position) / TILE][layer];
    selections += count;
    for (int r = 0; r < count; ++r) {
        unsigned bit = 1u << ids[r];
        bundles += !(*mask & bit);
        *mask |= bit;
    }
    if (policy == NATIVE) memcpy(routes[pos][layer], ids, sizeof(routes[pos][layer]));
}

static int read_ids(int *ids, int capacity) {
    int n;
    if (scanf("%d", &n) != 1 || n < 1 || n > capacity) return -1;
    for (int i = 0; i < n; ++i)
        if (scanf("%d", &ids[i]) != 1 || ids[i] < 0 || ids[i] >= TB_VOCAB) return -1;
    return n;
}

static int run(const int *prompt, int count, const int *gold, int steps) {
    int input = prompt[count - 1];
    for (int step = 0; step < steps && position < TB_CONTEXT; ++step) {
        start_position = position;
        selections = bundles = 0;
        memset(seen, 0, sizeof(seen));
        bytes = transfer_bytes = 0;
        calls = transfers = 0;
        int next = step ? tb_step(input) : tb_prompt_step(prompt, count);
        if (next < 0) return -1;
        printf("%d\t%d\t%d\t%d\t%d\t%llu\t%u\t%llu\t%u\t", input, next,
               position-start_position, selections, bundles, bytes, calls, transfer_bytes, transfers);
        if (policy == NATIVE)
            for (int t = start_position; t < position; ++t)
                for (int l = 0; l < LAYERS; ++l)
                    for (int r = 0; r < SELECTED; ++r)
                        printf("%s%d", t == start_position && !l && !r ? "" : ",", routes[t][l][r]);
        putchar('\t');
        if (!gold && !TB_IS_STOP(next)) {
            char piece[96];
            int n = tb_piece(next, piece, sizeof(piece));
            if (n < 0) return -1;
            for (int i = 0; i < n; ++i) printf("%02x", (unsigned char)piece[i]);
        }
        putchar('\n');
        if (!gold && TB_IS_STOP(next)) break;
        input = gold ? gold[step] : next;
    }
    return ferror(stdout) ? -1 : 0;
}

#ifndef ACTIVE_EXPERTS_TEST
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    policy = atoi(argv[2]);
    if (policy != 2 && policy != 3 && policy != NATIVE && policy != MASS95) return 2;
    int matched = !strcmp(argv[3], "matched");
    if (!matched && strcmp(argv[3], "free")) return 2;
    int prompt[TB_CONTEXT], gold[256];
    int count = read_ids(prompt, TB_CONTEXT);
    int steps = matched ? read_ids(gold, 256) : 256;
    if (count < 1 || steps < 1 || (matched && count + steps - 1 > TB_CONTEXT)) return 2;
    model = fopen(argv[1], "rb");
    if (!model || fseek(model, 0, SEEK_END) || ftell(model) != TB_GGUF_BYTES || tb_init(read_card)) {
        fprintf(stderr, "Cannot bind original v6 GGUF: %s\n", tb_error());
        return 1;
    }
    int err = run(prompt, count, matched ? gold : NULL, steps);
    fclose(model);
    if (err) fprintf(stderr, "Probe failed: %s\n", tb_error());
    return err != 0;
}
#endif

/* Author: tensor64-console-active-experts, Codex GPT-6,
 * 01a2b940-b277-7f71-b448-cd0915ad0de2, trial-dlq.12.45.11.17. */
