/* Host decode-cost comparison: canonical row decoder vs T64TIL02 tile decoder.
 *
 * Decodes every quantized value of a pack through both paths and reports
 * ns/code. This is a HOST CPU measurement of the two C decoders; it is not an
 * RSP cycle count and not a console claim. The RSP kernel is a different
 * engine with different costs.
 *
 * usage: host_decodebench CANONICAL_PACK TILE_PACK [REPEATS]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pebble_core.h"
#include "pebble_tile.h"

typedef struct {
    const uint8_t *buf;
    uint32_t bytes;
} blob_t;

static bool blob_read(void *ctx, uint32_t off, void *dst, uint32_t bytes)
{
    blob_t *b = (blob_t *)ctx;
    if (off > b->bytes || bytes > b->bytes - off)
        return false;
    memcpy(dst, b->buf + off, bytes);
    return true;
}

static uint8_t *read_file(const char *path, uint32_t *size)
{
    FILE *f = fopen(path, "rb");
    long n;
    uint8_t *buf;
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    *size = (uint32_t)n;
    return buf;
}

static uint32_t be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(int argc, char **argv)
{
    uint32_t csize = 0, tsize = 0;
    uint8_t *cbuf, *tbuf;
    blob_t blob;
    pb_model m;
    uint32_t count, table_off, data_off, i, t, reps = 3;
    uint64_t codes = 0;
    double t_row, t_tile;
    volatile float sink = 0.0f;

    if (argc < 3 || argc > 4) {
        fprintf(stderr, "usage: %s CANONICAL_PACK TILE_PACK [REPEATS]\n", argv[0]);
        return 2;
    }
    if (argc == 4)
        reps = (uint32_t)strtoul(argv[3], NULL, 10);
    cbuf = read_file(argv[1], &csize);
    tbuf = read_file(argv[2], &tsize);
    if (!cbuf || !tbuf)
        return 1;
    blob.buf = cbuf;
    blob.bytes = csize;
    if (!pb_model_init(&m, &blob, blob_read, 128)) {
        fprintf(stderr, "canonical pack init failed\n");
        return 1;
    }
    if (tsize < 80 || memcmp(tbuf, PB_TILE_MAGIC, 8) != 0) {
        fprintf(stderr, "tile pack magic mismatch\n");
        return 1;
    }
    count = be32(tbuf + 52);
    table_off = be32(tbuf + 56);
    data_off = be32(tbuf + 60);

    /* Count codes once. */
    for (i = 0; i < m.h.tensor_count; i++)
        if (m.tensors[i].kind == 0u)
            codes += (uint64_t)m.tensors[i].rows * m.tensors[i].cols_padded;

    t_row = now_ns();
    for (t = 0; t < reps; t++) {
        for (i = 0; i < m.h.tensor_count; i++) {
            const pb_entry *e = &m.tensors[i];
            float *row;
            uint32_t r;
            if (e->kind != 0u)
                continue;
            row = malloc(sizeof(float) * e->cols);
            for (r = 0; r < e->rows; r++) {
                if (!pb_row_decode(&m, e, r, row))
                    return 1;
                sink += row[0] + row[e->cols - 1u];
            }
            free(row);
        }
    }
    t_row = now_ns() - t_row;

    t_tile = now_ns();
    for (t = 0; t < reps; t++) {
        for (i = 0; i < m.h.tensor_count; i++) {
            const pb_entry *e = &m.tensors[i];
            const uint8_t *base = NULL;
            uint32_t g, r8, groups, k;
            if (e->kind != 0u)
                continue;
            for (k = 0; k < count; k++) {
                const uint8_t *p = tbuf + table_off + k * 84u;
                if (strncmp((const char *)p, e->name, PB_NAME_MAX) == 0) {
                    base = tbuf + data_off + be32(p + 56);
                    break;
                }
            }
            if (!base)
                return 1;
            groups = e->cols_padded / m.h.group;
            for (g = 0; g < groups; g++) {
                for (r8 = 0; r8 * 8u < e->rows; r8++) {
                    float blk[8][64];
                    uint32_t r = e->rows - r8 * 8u;
                    if (r > 8u)
                        r = 8u;
                    pb_tile_block(base, e->rows, e->bits, g, r8, blk);
                    sink += blk[0][0] + blk[r - 1u][63];
                }
            }
        }
    }
    t_tile = now_ns() - t_tile;

    printf("DECODEBENCH,reps=%u,codes=%llu,row_ns_per_code=%.4f,tile_ns_per_code=%.4f,"
           "ratio=%.3f,sink=%.6g\n",
           reps, (unsigned long long)codes,
           t_row / ((double)codes * reps), t_tile / ((double)codes * reps),
           t_tile / t_row, (double)sink);
    return 0;
}
