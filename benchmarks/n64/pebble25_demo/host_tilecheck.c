/* Host parity check: T64TIL01 tile decoder vs canonical T64PBL01 row decoder.
 *
 * Both decoders read the same integer codes and the same fp16 scales, so the
 * outputs must be bit-identical. This is a HOST check of the layout, not a
 * timing measurement and not a console claim.
 *
 * usage: host_tilecheck CANONICAL_PACK TILE_PACK
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
        fprintf(stderr, "cannot read %s\n", path);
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

typedef struct {
    char name[41];
    uint32_t rows, cols, pad, kind, code_off, code_bytes, bits;
} tile_entry;

int main(int argc, char **argv)
{
    uint32_t csize = 0, tsize = 0;
    uint8_t *cbuf, *tbuf;
    blob_t blob;
    pb_model m;
    uint32_t count, table_off, data_off, i, t;
    uint64_t checked = 0, bad = 0;
    float worst = 0.0f;

    if (argc != 3) {
        fprintf(stderr, "usage: %s CANONICAL_PACK TILE_PACK\n", argv[0]);
        return 2;
    }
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
    if (table_off + count * 84u > tsize || data_off > tsize) {
        fprintf(stderr, "tile pack table out of range\n");
        return 1;
    }

    for (i = 0; i < m.h.tensor_count; i++) {
        const pb_entry *e = &m.tensors[i];
        tile_entry te;
        float *ref, *tile;
        uint32_t r, g, r8, nrows, groups;
        if (e->kind != 0u)
            continue;
        memset(&te, 0, sizeof(te));
        for (t = 0; t < count; t++) {
            const uint8_t *p = tbuf + table_off + t * 84u;
            if (strncmp((const char *)p, e->name, PB_NAME_MAX) == 0) {
                memcpy(te.name, p, 40);
                te.rows = be32(p + 40);
                te.cols = be32(p + 44);
                te.pad = be32(p + 48);
                te.kind = be32(p + 52);
                te.code_off = be32(p + 56);
                te.code_bytes = be32(p + 60);
                te.bits = be32(p + 80);
                break;
            }
        }
        if (t == count) {
            fprintf(stderr, "%s: absent from tile pack\n", e->name);
            return 1;
        }
        if (te.rows != e->rows || te.cols != e->cols || te.pad != e->cols_padded ||
            te.bits != e->bits || te.kind != 0u) {
            fprintf(stderr, "%s: shape/bits mismatch (tile %ux%u pad %u bits %u)\n",
                    e->name, te.rows, te.cols, te.pad, te.bits);
            return 1;
        }
        if (data_off + te.code_off + te.code_bytes > tsize) {
            fprintf(stderr, "%s: tile payload out of range\n", e->name);
            return 1;
        }
        ref = malloc(sizeof(float) * e->cols);
        tile = malloc(sizeof(float) * e->cols);
        if (!ref || !tile)
            return 1;
        groups = e->cols_padded / m.h.group;
        for (r = 0; r < e->rows; r++) {
            if (!pb_row_decode(&m, e, r, ref)) {
                fprintf(stderr, "%s: canonical decode failed at row %u\n", e->name, r);
                return 1;
            }
            memset(tile, 0, sizeof(float) * e->cols);
            for (g = 0; g < groups; g++) {
                float blk[8][64];
                uint32_t c;
                r8 = r / 8u;
                nrows = e->rows - r8 * 8u;
                if (nrows > 8u)
                    nrows = 8u;
                pb_tile_block(tbuf + data_off + te.code_off, e->rows, e->bits,
                              g, r8, blk);
                for (c = 0; c < 64u && g * 64u + c < e->cols; c++) {
                    float v = blk[r - r8 * 8u][c];
                    tile[g * 64u + c] = v;
                }
            }
            for (g = 0; g < e->cols; g++) {
                float d = ref[g] - tile[g];
                if (d < 0.0f)
                    d = -d;
                if (d > worst)
                    worst = d;
                if (memcmp(&ref[g], &tile[g], sizeof(float)) != 0)
                    bad++;
                checked++;
            }
        }
        free(ref);
        free(tile);
    }
    printf("TILECHECK,tensors=%u,values=%llu,mismatches=%llu,max_abs_diff=%.9g,ok=%d\n",
           m.h.tensor_count, (unsigned long long)checked,
           (unsigned long long)bad, (double)worst, bad == 0 ? 1 : 0);
    return bad == 0 ? 0 : 1;
}
