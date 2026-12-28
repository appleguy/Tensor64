/* Host-only route capture from the same Q8_0 decoder and sector reader.
 * stdin: one whitespace-separated name and prompt IDs per line.
 * stdout: a stream of STEP rows, with the prompt included in step zero. */
#include <stdio.h>
#include <stdlib.h>
#include "tinybrain.h"

static int selected[TB_CONTEXT][12][4];
static void capture(int pos, int layer, const int *ids, const float *prob) {
    (void)prob;
    for (int i = 0; i < 4; ++i) selected[pos][layer][i] = ids[i];
}
#define TB_ROUTE capture
#include "tinybrain.c"
static unsigned chunks[17];
static void observe(unsigned sectors) {
    chunks[16] += sectors / 16;
    if (sectors % 16) ++chunks[sectors % 16];
}
#define TB_SECTORS observe
#define main original_host_main
#include "host.c"
#undef main

static int trace(char *name, int *ids, int n) {
    tb_reset();
    int input = ids[n-1];
    const int limit = tb_reply_budget(n);
    if (!limit) return -1;
    for (int step = 0; step < limit; ++step) {
        int start = position;
        bytes = transfer_bytes = 0;
        calls = transfers = 0;
        memset(chunks, 0, sizeof(chunks));
        int next = step ? tb_step(input) : tb_prompt_step(ids, n);
        if (next < 0) return -1;
        printf("STEP\t%s\t8\tfree\t%d\t%d\t%d\t", name, step, input, next);
        for (int t = start; t < position; ++t)
            for (int l = 0; l < LAYERS; ++l)
                for (int k = 0; k < SELECTED; ++k)
                    printf("%s%d", t == start && !l && !k ? "" : ",", selected[t][l][k]);
        printf("\t%llu\t%u\t%llu\t%u\t", bytes, calls, transfer_bytes, transfers);
        for (int i = 1; i <= 16; ++i) printf("%u%c", chunks[i], i == 16 ? '\n' : ',');
        if (TB_IS_STOP(next)) break;
        char piece[32];
        if (tb_piece(next, piece, sizeof(piece)) < 0) return -1;
        input = next;
    }
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    model = fopen(argv[1], "rb");
    if (!model || fseek(model, 0, SEEK_END) || ftell(model) != TB_GGUF_BYTES ||
        tb_init(read_card)) {
        fprintf(stderr, "Cannot open v6 Q8_0 GGUF: %s\n", tb_error());
        return 1;
    }
    char line[8192];
    while (fgets(line, sizeof(line), stdin)) {
        char *name = strtok(line, " \t\r\n");
        if (!name) continue;
        int ids[TB_CONTEXT], count = 0;
        for (char *s = strtok(NULL, " \t\r\n"); s; s = strtok(NULL, " \t\r\n")) {
            char *end;
            long id = strtol(s, &end, 10);
            if (*end || id < 0 || id >= TB_VOCAB || count >= TB_CONTEXT) return 2;
            ids[count++] = (int)id;
        }
        if (!count || trace(name, ids, count)) {
            fprintf(stderr, "Invalid prompt or decode failure: %s\n", tb_error());
            return 1;
        }
    }
    fclose(model);
    return ferror(stdin) || ferror(stdout);
}
