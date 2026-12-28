/* Host-only expert weight quality probe. The publisher GGUF stays read-only.
 * Build with vocab.c and -lm, without a separate tinybrain.c object. */
#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "prompts.h"

static void capture_route(int pos, int layer, const int *ids, const float *prob);
#define TB_ROUTE capture_route
#include "tinybrain.c"

static uint8_t *image;
static int routes[TB_CONTEXT][LAYERS][SELECTED];
static int route_counts[TB_CONTEXT];
static int calibrating;
static unsigned samples[LAYERS][EXPERTS];
static float moments[LAYERS][EXPERTS][D];
/* Separate publisher-template prefix: What causes tides, and how do
 * coastlines affect them? */
static const int calibration[] = {
    31899, 4, 25, 3276, 4826, 271, 1441, 31921, 306, 638, 415, 6893, 6833,
    2709, 568, 31957, 25, 7, 25, 5, 25,
};
enum { CALIBRATION_COUNT = sizeof(calibration) / sizeof(calibration[0]) };
static void capture_route(int pos, int layer, const int *ids, const float *prob)
{
    (void)prob;
    memcpy(routes[pos][layer], ids, sizeof(routes[pos][layer]));
    ++route_counts[pos];
    if (calibrating) {
        const float *x = tile[pos - position].x;
        for (int r = 0; r < SELECTED; ++r) {
            ++samples[layer][ids[r]];
            float *row = moments[layer][ids[r]];
            for (int i = 0; i < D; ++i) row[i] += x[i] * x[i];
        }
    }
}

static int read_model(uint32_t offset, void *dst, size_t size)
{
    memcpy(dst, image + offset, size);
    return 0;
}

/* Re-encode in the host's Q8_0 byte layout to exercise the same math and
 * accumulation. Only the integer range and the FP16 block scale change. */
static int quant_code(float value, int limit)
{
    int q = (int)lrintf(value);
    if (q > limit) return limit;
    if (q < -limit) return -limit;
    return q;
}

static void requantize(uint8_t *block, int limit, const float *importance)
{
    const int8_t *weights = (const int8_t *)(block + 2);
    int maximum = 0;
    for (int j = 0; j < GROUP; ++j)
        if (abs(weights[j]) > maximum) maximum = abs(weights[j]);
    if (!maximum) return;
    float source_scale = scale_of(block);
    uint16_t half = to_half(fabsf(source_scale) * maximum / limit);
    float scale = from_half(half);
    float ratio = scale ? source_scale / scale : 0;
    if (importance && scale && source_scale) {
        float numerator = 0, denominator = 0;
        for (int j = 0; j < GROUP; ++j) {
            int q = quant_code(weights[j] * ratio, limit);
            numerator += importance[j] * q * weights[j];
            denominator += importance[j] * q * q;
        }
        if (denominator > 0) {
            uint16_t candidate = to_half(source_scale * numerator / denominator);
            float fitted = from_half(candidate);
            if (fitted > 0) {
                float fitted_ratio = source_scale / fitted;
                float delta = 0;
                for (int j = 0; j < GROUP; ++j) {
                    float w = source_scale * weights[j];
                    float a = w - scale * quant_code(weights[j] * ratio, limit);
                    float b = w - fitted * quant_code(weights[j] * fitted_ratio, limit);
                    delta += importance[j] * (b * b - a * a);
                }
                if (delta < 0) {
                    half = candidate;
                    ratio = fitted_ratio;
                }
            }
        }
    }
    for (int j = 0; j < GROUP; ++j) {
        block[2 + j] = (uint8_t)quant_code(weights[j] * ratio, limit);
    }
    block[0] = (uint8_t)half;
    block[1] = (uint8_t)(half >> 8);
}

static void quantize_experts(int bits, int weighted, int keep_down)
{
    const int blocks = EXPERTS * D * HIDDEN / GROUP;
    const int limit = (1 << (bits - 1)) - 1;
    for (int layer = 0; layer < LAYERS; ++layer) {
        const struct layer *l = &layers[layer];
        uint32_t starts[] = {l->gate, l->up, l->down};
        for (int m = 0; m < 3 - keep_down; ++m) {
            for (int i = 0; i < blocks; ++i) {
                int e = i / (blocks / EXPERTS);
                int group = i % (D / GROUP);
                const float *importance = weighted && m < 2 && samples[layer][e]
                    ? &moments[layer][e][group * GROUP] : NULL;
                requantize(image + starts[m] + i * BLOCK, limit, importance);
            }
        }
    }
    size_t packed = (size_t)LAYERS * blocks *
        ((3 - keep_down) * (2 + GROUP * bits / 8) + keep_down * BLOCK);
    size_t prior = (size_t)LAYERS * 3 * blocks * BLOCK;
    printf("BYTES\t%d\t%zu\t%zu\n", bits, packed, TB_GGUF_BYTES - prior + packed);
}

struct prompt {
    char name[32];
    int count, tokens[TB_CONTEXT];
    int base_count, baseline[TB_CONTEXT];
};

static int run_prompt(struct prompt *p, int bits, int steps, int matched)
{
    if (steps > tb_reply_budget(p->count)) steps = tb_reply_budget(p->count);
    if (!steps) return -1;
    tb_reset();
    memset(route_counts, 0, sizeof(route_counts));
    int input = p->tokens[p->count - 1];
    for (int step = 0; step < steps; ++step) {
        int next = step ? tb_step(input) : tb_prompt_step(p->tokens, p->count);
        if (next < 0) return -1;
        int pos = p->count - 1 + step;
        if (route_counts[pos] != LAYERS) {
            fprintf(stderr, "Missing route hook for position %d\n", pos);
            return -1;
        }
        printf("STEP\t%s\t%d\t%s\t%d\t%d\t%d\t", p->name, bits,
               matched ? "matched" : "free", step, input, next);
        for (int l = 0; l < LAYERS; ++l)
            for (int r = 0; r < SELECTED; ++r)
                printf("%s%d", l || r ? "," : "", routes[pos][l][r]);
        putchar('\n');
        if (bits == 8) p->baseline[p->base_count++] = next;
        if (!matched && TB_IS_STOP(next)) break;
        input = matched ? p->baseline[step] : next;
    }
    return 0;
}

static int load_prompts(struct prompt *prompts, int capacity)
{
    char line[TB_CONTEXT * 8];
    int n = 0;
    while (fgets(line, sizeof(line), stdin)) {
        char *name = strtok(line, " \t\r\n");
        if (!name) continue;
        if (n == capacity || strlen(name) >= sizeof(prompts[n].name)) return -1;
        struct prompt *p = &prompts[n++];
        strcpy(p->name, name);
        for (char *word = strtok(NULL, " \t\r\n"); word; word = strtok(NULL, " \t\r\n")) {
            char *end;
            long id = strtol(word, &end, 10);
            if (*end || id < 0 || id >= TB_VOCAB || p->count == TB_CONTEXT) return -1;
            p->tokens[p->count++] = (int)id;
        }
        if (!p->count) return -1;
    }
    return ferror(stdin) ? -1 : n;
}

int main(int argc, char **argv)
{
    int use_stdin = argc >= 5 && !strcmp(argv[4], "--stdin");
    int weighted = argc >= 6 && use_stdin && !strcmp(argv[5], "--weighted");
    int keep_down = argc == 7 && weighted && !strcmp(argv[6], "--keep-down");
    if (argc < 4 || argc > 7 || (argc >= 5 && !use_stdin) ||
        (argc >= 6 && !weighted) || (argc == 7 && !keep_down)) {
        fprintf(stderr, "usage: %s MODEL.gguf BITS(4..8) STEPS [--stdin [--weighted [--keep-down]]]\n", argv[0]);
        return 2;
    }
    char *end;
    long bits = strtol(argv[2], &end, 10);
    if (*end || bits < 4 || bits > 8) return 2;
    long steps = strtol(argv[3], &end, 10);
    if (*end || steps < 1 || steps > TB_CONTEXT) return 2;
    static struct prompt prompts[16] = {{.name="sky"}, {.name="mirror"}};
    int n = 2;
    if (use_stdin) {
        n = load_prompts(prompts, sizeof(prompts) / sizeof(prompts[0]));
        if (n < 1) return 2;
        for (int i = 0; weighted && i < n; ++i)
            if (prompts[i].count == CALIBRATION_COUNT &&
                !memcmp(prompts[i].tokens, calibration, sizeof(calibration))) return 2;
    } else {
        prompts[0].count = TB_PROMPT_COUNT;
        prompts[1].count = TB_MIRROR_COUNT;
        memcpy(prompts[0].tokens, tb_prompt, sizeof(tb_prompt));
        memcpy(prompts[1].tokens, tb_mirror, sizeof(tb_mirror));
    }
    for (int i = 0; i < n; ++i)
        if (!tb_reply_budget(prompts[i].count)) return 2;

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror(argv[1]); return 1; }
    struct stat statbuf;
    if (fstat(fd, &statbuf) != 0 || statbuf.st_size != TB_GGUF_BYTES) {
        fprintf(stderr, "Unexpected GGUF size\n");
        close(fd);
        return 1;
    }
    image = mmap(NULL, TB_GGUF_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (image == MAP_FAILED) { perror("mmap"); return 1; }
    if (tb_init(read_model)) goto fail;
    for (int i = 0; i < n; ++i)
        if (run_prompt(&prompts[i], 8, (int)steps, 0)) goto fail;
    if (bits != 8) {
        if (weighted) {
            tb_reset();
            calibrating = 1;
            if (forward(calibration, CALIBRATION_COUNT, 0)) goto fail;
            calibrating = 0;
            int covered = 0;
            for (int l = 0; l < LAYERS; ++l)
                for (int e = 0; e < EXPERTS; ++e) covered += samples[l][e] > 0;
            printf("CALIBRATION\ttides-prefill\t%d\t%d\n", CALIBRATION_COUNT, covered);
        }
        if (keep_down) puts("DOWN\t8");
        quantize_experts((int)bits, weighted, keep_down);
        for (int i = 0; i < n; ++i)
            if (run_prompt(&prompts[i], (int)bits, (int)steps, 0) ||
                run_prompt(&prompts[i], (int)bits, prompts[i].base_count, 1)) goto fail;
    }
    return fflush(stdout) != 0;
fail:
    fprintf(stderr, "quant probe failed: %s\n", tb_error());
    return 1;
}
