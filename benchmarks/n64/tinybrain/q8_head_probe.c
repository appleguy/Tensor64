/* Host-only, read-only TinyBrainBot v6 head comparison. Keep the decoder and
 * its native winner untouched. Only the token fed into the next step varies. */
#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <float.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "q8_head_dot.h"

static void record_route(int pos, int layer, const int *ids, const float *prob);
#define TB_ROUTE record_route
#include "tinybrain.c"

enum { TOP = 4 };
struct candidate { int id; float score; };
static const uint8_t *model_bytes;
static int selected[TB_CONTEXT][LAYERS][SELECTED];

static int read_model(uint32_t offset, void *dst, size_t bytes)
{
    memcpy(dst, model_bytes + offset, bytes);
    return 0;
}

static void record_route(int pos, int layer, const int *ids, const float *prob)
{
    (void)prob;
    memcpy(selected[pos][layer], ids, sizeof(selected[pos][layer]));
}

/* The existing trace includes every prefill route in its first STEP. */
static int match_trace(FILE *trace, const char *label, int step, int input, int native, int start)
{
    char name[64];
    int index, previous, next, at = 0;
    static char *line;
    static size_t size;
    if (getline(&line, &size, trace) < 0 ||
        sscanf(line, "STEP\t%63s\t8\tfree\t%d\t%d\t%d\t%n",
               name, &index, &previous, &next, &at) != 4 || !at ||
        strcmp(name, label) || step != index || previous != input || next != native)
        return -1;
    char *p = line + at;
    for (int t = start; t < position; ++t)
        for (int l = 0; l < LAYERS; ++l)
            for (int k = 0; k < SELECTED; ++k) {
                char *end;
                long id = strtol(p, &end, 10);
                int last = t + 1 == position && l + 1 == LAYERS && k + 1 == SELECTED;
                if (end == p || id != selected[t][l][k] || *end != (last ? '\t' : ','))
                    return -1;
                p = end + 1;
            }
    return 0;
}

static int better(struct candidate a, struct candidate b)
{
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

static void insert(struct candidate *top, int k, struct candidate item)
{
    if (!better(item, top[k - 1])) return;
    int i = k - 1;
    while (i && better(item, top[i - 1])) {
        top[i] = top[i - 1];
        --i;
    }
    top[i] = item;
}

static const uint8_t *head_row(int id)
{
    return model_bytes + table + (size_t)id * Q8_HEAD_ROW_BYTES;
}

static int evaluate_head(const char *label, int step, int input, int native, int start,
                         int matched, int rescue, float threshold)
{
    /* forward() finished the native scan. Its normalized input is still live. */
    const float *x = tile[0].x;
    int8_t codes[Q8_HEAD_COLUMNS];
    float scales[Q8_HEAD_BLOCK_COUNT];
    struct candidate exact[2] = {{-1, -INFINITY}, {-1, -INFINITY}}, quant[TOP];
    for (int k = 0; k < TOP; ++k) quant[k] = exact[0];
    for (int i = 0; i < D; ++i) if (!isfinite(x[i])) return -1;
    q8_head_prepare(x, codes, scales);
    /* The host byte fallback for an underflowing nonzero activation must
     * never silently stand in for the benchmark's wider input. */
    for (int b = 0; b < Q8_HEAD_BLOCK_COUNT; ++b)
        if (scales[b] < FLT_MIN)
            for (int j = 0; j < GROUP; ++j)
                if (x[b * GROUP + j] != 0.0f) return fail("Activation scale underflow");

    double squared = 0;
    float peak = 0;
    int rank = 1;
    struct candidate original = {native, q8_head_dot(head_row(native), codes, scales)};
    for (int id = 0; id < TB_VOCAB; ++id) {
        const uint8_t *row = head_row(id);
        struct candidate q = {id, q8_head_dot(row, codes, scales)};
        if (!isfinite(q.score)) return -1;
        insert(quant, TOP, q);
        if (matched) {
            struct candidate f = {id, dot(row, x, D)};
            if (!isfinite(f.score)) return -1;
            insert(exact, 2, f);
            rank += better(q, original);
            double error = (double)q.score - f.score;
            squared += error * error;
            if (fabs(error) > peak) peak = (float)fabs(error);
        }
    }
    if (matched && exact[0].id != native) return -1;
    float gap = quant[0].score - quant[1].score;
    int count = matched ? TOP : (gap <= threshold ? rescue : 0);
    struct candidate best = {-1, -INFINITY};
    int two = -1;
    for (int i = 0; i < count; ++i) {
        int id = quant[i].id;
        struct candidate f = {id, dot(head_row(id), x, D)};
        if (better(f, best)) best = f;
        if (i == 1) two = best.id;
    }
    int chosen = matched ? native : (count ? best.id : quant[0].id);
    char piece[32];
    int bytes = TB_IS_STOP(chosen) ? 0 : tb_piece(chosen, piece, sizeof(piece));
    if (bytes < 0) return -1;
    printf("{\"name\":\"%s\",\"step\":%d,\"input\":%d,\"native_id\":%d,"
           "\"ids\":[%d,%d,%d,%d],\"gap\":%.9g,\"q8_top\":%.9g,\"chosen_id\":%d,",
           label, step, input, native, quant[0].id, quant[1].id, quant[2].id, quant[3].id,
           gap, quant[0].score, chosen);
    if (matched) {
        printf("\"mode\":\"matched\",\"positions\":%d,\"native_second\":%d,"
               "\"native_top\":%.9g,\"native_gap\":%.9g,\"native_rank\":%d,"
               "\"rescore2_id\":%d,\"rescore4_id\":%d,\"max_error\":%.9g,\"rms\":%.9g,",
               position - start, exact[1].id, exact[0].score, exact[0].score - exact[1].score,
               rank, two, best.id, peak, sqrt(squared / TB_VOCAB));
    } else {
        printf("\"mode\":\"free\",\"rescored\":%d,", count);
    }
    printf("\"piece_hex\":\"");
    for (int i = 0; i < bytes; ++i) printf("%02x", (unsigned char)piece[i]);
    puts("\"}");
    return chosen;
}

static int generate(const char *name, const int *ids, int n, FILE *trace,
                    int rescue, float threshold)
{
    tb_reset();
    int input = ids[n - 1];
    const int limit = tb_reply_budget(n);
    if (!limit) return -1;
    for (int step = 0; step < limit; ++step) {
        int start = position;
        int native = step ? tb_step(input) : tb_prompt_step(ids, n);
        if (native < 0) return -1;
        if (trace && match_trace(trace, name, step, input, native, start)) {
            fprintf(stderr, "Native trace mismatch at %s step %d\n", name, step);
            return -1;
        }
        input = evaluate_head(name, step, input, native, start, trace != NULL, rescue, threshold);
        if (input < 0) return -1;
        if (TB_IS_STOP(input)) break;
    }
    return fflush(stdout);
}

#ifndef Q8_HEAD_TEST
int main(int argc, char **argv)
{
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: %s MODEL matched TRACE.tsv | MODEL free [2|4 [GAP]]\n", argv[0]);
        return 2;
    }
    FILE *trace = NULL;
    int rescue = 0;
    float threshold = INFINITY;
    if (!strcmp(argv[2], "matched") && argc == 4) {
        trace = fopen(argv[3], "r");
        if (!trace) { perror(argv[3]); return 1; }
    } else if (!strcmp(argv[2], "free")) {
        if (argc >= 4) {
            if (strcmp(argv[3], "2") && strcmp(argv[3], "4")) return 2;
            rescue = argv[3][0] - '0';
        }
        if (argc == 5) {
            char *end;
            threshold = strtof(argv[4], &end);
            if (end == argv[4] || *end || !isfinite(threshold) || threshold < 0) return 2;
        }
    } else return 2;

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror(argv[1]); return 1; }
    struct stat info;
    if (fstat(fd, &info) || info.st_size != TB_GGUF_BYTES) return 1;
    model_bytes = mmap(NULL, TB_GGUF_BYTES, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (model_bytes == MAP_FAILED || tb_init(read_model)) return 1;
    char line[8192];
    int prompts = 0;
    while (fgets(line, sizeof(line), stdin)) {
        char *label = strtok(line, " \t\r\n");
        if (!label) continue;
        if (strlen(label) >= 64 || strspn(label, "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != strlen(label)) return 2;
        int ids[TB_CONTEXT], n = 0;
        for (char *word = strtok(NULL, " \t\r\n"); word; word = strtok(NULL, " \t\r\n")) {
            char *end;
            long id = strtol(word, &end, 10);
            if (*end || id < 0 || id >= TB_VOCAB || n == TB_CONTEXT) return 2;
            ids[n++] = (int)id;
        }
        if (!n || generate(label, ids, n, trace, rescue, threshold)) {
            fprintf(stderr, "Head comparison failed on %s: %s\n", label, tb_error());
            return 1;
        }
        ++prompts;
    }
    if (trace && (getc(trace) != EOF || ferror(trace))) return 1;
    if (trace) fclose(trace);
    munmap((void *)model_bytes, TB_GGUF_BYTES);
    return !prompts || ferror(stdin) || ferror(stdout);
}
#endif
