/* How often the winner of the full 8-bit scan is not among the first pass's
 * best rows. top_model is top_bits.S instruction by instruction (gen_top.py).
 * Usage: top_miss fixed.bin top.bin states.bin [console.bin]
 * With the console's card file (big-endian, columns in its header) the scores
 * are corrected as the console corrects them. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "top_model.h"
#include "top_query.h"

#define ROWS 36864
#define BLOCKS 144
#define PACKET 41984
#define OUT 544

static void *slurp(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    rewind(f);
    void *p = malloc(*size);
    if (!p || fread(p, 1, *size, f) != *size) { perror(path); exit(1); }
    fclose(f);
    return p;
}

static void put32(uint8_t *p, uint32_t v)
{
    p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v;
}

int main(int argc, char **argv)
{
    if (argc != 4 && argc != 5) return 2;
    size_t nf, nt, ns, nc = 0;
    const uint8_t *fixed = slurp(argv[1], &nf), *top = slurp(argv[2], &nt), *states = slurp(argv[3], &ns);
    const size_t record = 8 + 512 * 4;
    static const int8_t *tail[BLOCKS];
    uint32_t column[TOP4_COLS] = {0};
    float factor[TOP4_COLS] = {0};
    if (argc == 5) {
        const uint8_t *console = slurp(argv[4], &nc);
        if (memcmp(console + 8, "COLS", 4)) return 1;
        for (int k = 0; k < TOP4_COLS; k++) {
            column[k] = be32(console + 12 + 4 * k);
            const uint32_t bits = be32(console + 12 + 4 * TOP4_COLS + 4 * k);
            memcpy(&factor[k], &bits, 4);
        }
        const uint32_t blocks = be32(console + 4);
        for (int b = 0; b < BLOCKS; b++) {
            const uint8_t *entry = console + 512 + 32 * (size_t)(blocks - BLOCKS + b);
            const uint8_t *data = console + (size_t)be32(entry + 20) * 512;
            if (be32(entry + 24) != PACKET + TOP4_TAIL || memcmp(data, top + (size_t)b * PACKET, PACKET)) return 1;
            tail[b] = (const int8_t *)data + PACKET;
        }
    }
    const int count = (int)(ns / record);
    if (nt != (size_t)BLOCKS * PACKET) return 1;
    static float exact_first[ROWS];
    int *rank = malloc((size_t)count * sizeof *rank), *answer = malloc((size_t)count * sizeof *answer);
    long saturated = 0;
    double corr = 0;
#pragma omp parallel for reduction(+ : saturated, corr) schedule(dynamic)
    for (int s = 0; s < count; s++) {
        int32_t head[2];
        float x[512];
        memcpy(head, states + (size_t)s * record, 8);
        memcpy(x, states + (size_t)s * record + 8, sizeof x);
        static _Thread_local uint8_t dmem[4096];
        uint8_t out[OUT];
        int16_t *score = malloc(ROWS * sizeof *score);
        memset(dmem, 0, sizeof dmem);
        const unsigned halved = top4_query(x, -32768, dmem);
        int32_t weight[TOP4_COLS];
        top4_column_weights(x, halved, column, factor, weight);
        for (int b = 0; b < BLOCKS; b++) {
            put32(dmem + 0xfc0, 0);
            put32(dmem + 0xfc4, 0);
            put32(dmem + 0xfc8, 16);
            top_model(dmem, top + (size_t)b * PACKET, out);
            for (int r = 0; r < 256; r++) {
                score[b * 256 + r] = (int16_t)(out[2 * r] << 8 | out[2 * r + 1]);
                saturated += score[b * 256 + r] == 32767 || score[b * 256 + r] == -32768;
                if (argc == 5) score[b * 256 + r] = (int16_t)top4_correct(score[b * 256 + r], tail[b], r, weight);
            }
        }
        /* Rows ahead of the winner: higher score, or equal score and lower id. */
        const int w = head[0];
        int ahead = 0;
        for (int i = 0; i < ROWS; i++) ahead += score[i] > score[w] || (score[i] == score[w] && i < w);
        rank[s] = ahead;
        answer[s] = head[1];
        /* Agreement of the two scores over all rows, to show the row order. */
        double sa = 0, sb = 0, aa = 0, bb = 0, ab = 0;
        for (int i = 0; i < ROWS; i++) {
            const uint8_t *entry = fixed + 512 + 32 * (size_t)(148 + i / 256);
            uint32_t sector;
            memcpy(&sector, entry + 20, 4);
            const int8_t *rows = (const int8_t *)(fixed + (size_t)sector * 512);
            float scale;
            memcpy(&scale, rows + 256 * 512 + 4 * (i % 256), 4);
            float dot = 0;
            for (int j = 0; j < 512; j++) dot += x[j] * rows[(i % 256) * 512 + j];
            const double a = score[i], c = (double)dot * scale;
            sa += a; sb += c; aa += a * a; bb += c * c; ab += a * c;
        }
        corr += (ab - sa * sb / ROWS) / sqrt((aa - sa * sa / ROWS) * (bb - sb * sb / ROWS));
        free(score);
    }
    const int sizes[] = {32, 64, 128, 256, 512};
    int answers = 0, worst = 0;
    for (int s = 0; s < count; s++) { answers += answer[s]; if (rank[s] > worst) worst = rank[s]; }
    printf("states %d (answer states %d), correlation %.4f, saturated scores %ld, worst winner rank %d\n",
           count, answers, corr / count, saturated, worst);
    for (int k = 0; k < 5; k++) {
        int all = 0, ans = 0;
        for (int s = 0; s < count; s++)
            if (rank[s] >= sizes[k]) { all++; ans += answer[s]; }
        printf("rescored %d: misses %d of %d (answer states %d of %d)\n", sizes[k], all, count, ans, answers);
    }
    return 0;
}
