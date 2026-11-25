/* Host parity harness for the portable Pebble core.
 *
 * Feeds the same token ids to the C core and (separately) to the NumPy pack
 * reference, and dumps fp32 logits so the two can be compared byte for byte in
 * one script. This is a HOST measurement of agreement, never a console claim.
 *
 * usage: host_parity PACK TOKENS_CSV OUT_BIN [CTX]
 *   PACK       T64PBL01 container
 *   TOKENS_CSV comma-separated token ids, in order
 *   OUT_BIN    raw little-endian fp32 logits, T rows of vocab
 * stdout: one JSON object with per-position argmax, top-5 and byte counters. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pebble_core.h"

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

int main(int argc, char **argv)
{
    FILE *fh;
    long size;
    uint8_t *pack;
    pb_model m;
    blob_t blob;
    uint16_t *tokens;
    uint32_t n_tokens = 0, ctx = 0, t;
    float *dump, *rank;
    const char *csv;

    if (argc < 4) {
        fprintf(stderr, "usage: %s PACK TOKENS_CSV OUT_BIN [CTX]\n", argv[0]);
        return 2;
    }
    if (argc > 4)
        ctx = (uint32_t)strtoul(argv[4], NULL, 10);

    fh = fopen(argv[1], "rb");
    if (!fh) {
        perror("pack");
        return 1;
    }
    fseek(fh, 0, SEEK_END);
    size = ftell(fh);
    fseek(fh, 0, SEEK_SET);
    pack = malloc((size_t)size);
    if (!pack || fread(pack, 1, (size_t)size, fh) != (size_t)size) {
        fprintf(stderr, "short read\n");
        return 1;
    }
    fclose(fh);

    csv = argv[2];
    tokens = calloc(strlen(csv) + 1, sizeof(uint16_t));
    while (*csv) {
        char *end;
        long v = strtol(csv, &end, 10);
        if (end == csv)
            break;
        if (v < 0 || v > 65535) {
            fprintf(stderr, "token out of range: %ld\n", v);
            return 1;
        }
        tokens[n_tokens++] = (uint16_t)v;
        csv = (*end == ',') ? end + 1 : end;
    }
    if (n_tokens == 0) {
        fprintf(stderr, "no tokens\n");
        return 1;
    }

    blob.buf = pack;
    blob.bytes = (uint32_t)size;
    if (!pb_model_init(&m, &blob, blob_read, ctx)) {
        fprintf(stderr, "pb_model_init failed\n");
        return 1;
    }

    dump = calloc((size_t)n_tokens * m.h.vocab, sizeof(float));
    if (!dump)
        return 1;

    printf("{\"pack_bytes\":%ld,\"vocab\":%u,\"d_model\":%u,\"n_layers\":%u,"
           "\"group\":%u,\"resident_f32_bytes\":%u,\"payload_bytes\":%u,"
           "\"positions\":[",
           size, m.h.vocab, m.h.d_model, m.h.n_layers, m.h.group,
           m.r_const_words * 4u, pb_pack_bytes(&m));

    rank = calloc(m.h.vocab, sizeof(float));
    if (!rank)
        return 1;
    for (t = 0; t < n_tokens; t++) {
        uint64_t before = m.bytes_read;
        uint16_t best;
        uint32_t i;
        if (!pb_step(&m, tokens[t])) {
            fprintf(stderr, "pb_step failed at position %u (token %u)\n",
                    t, tokens[t]);
            return 1;
        }
        memcpy(dump + (size_t)t * m.h.vocab, m.w.logits, m.h.vocab * sizeof(float));
        memcpy(rank, m.w.logits, m.h.vocab * sizeof(float));
        best = pb_argmax(m.w.logits, m.h.vocab);
        printf("%s{\"pos\":%u,\"in\":%u,\"argmax\":%u,\"stream_bytes\":%llu,"
               "\"top5\":[",
               t ? "," : "", t, tokens[t], best,
               (unsigned long long)(m.bytes_read - before));
        for (i = 0; i < 5; i++) {
            uint32_t bi = 0, v;
            for (v = 1; v < m.h.vocab; v++)
                if (rank[v] > rank[bi])
                    bi = v;
            printf("%s[%u,%.6f]", i ? "," : "", bi, (double)rank[bi]);
            rank[bi] = -1e30f;
        }
        printf("],\"logit0\":%.6f,\"logit_max\":%.6f}",
               (double)dump[(size_t)t * m.h.vocab],
               (double)best);
    }
    printf("]}\n");

    fh = fopen(argv[3], "wb");
    if (!fh) {
        perror("out");
        return 1;
    }
    fwrite(dump, sizeof(float), (size_t)n_tokens * m.h.vocab, fh);
    fclose(fh);

    pb_model_free(&m);
    free(dump);
    free(tokens);
    free(pack);
    return 0;
}
