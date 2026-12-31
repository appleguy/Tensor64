/* PC check of haidass_fixed.c against the float32 reference haidass.c, fed the
 * reference's own tokens. Usage: check_fixed f32.bin fixed.bin prompts.txt */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "haidass.c"
#undef VOCAB
#include "haidass_fixed.h"

static const uint8_t *fixed_file, *f32;
static uint64_t bytes_by_kind[64];
static char names[HD_BLOCKS][16];
static uint32_t sectors[HD_BLOCKS], sizes[HD_BLOCKS];
static unsigned seen[HD_BLOCKS], stamp;
static double err2[11], ref2[11];
static int tracing;

const void *hd_need(unsigned block, size_t bytes)
{
    if (block >= HD_BLOCKS || bytes > sizes[block]) {
        fprintf(stderr, "bad block %u want %zu have %u\n", block, bytes, sizes[block]);
        exit(1);
    }
    /* Bytes a card would deliver if each block is read once per token. */
    if (seen[block] != stamp) {
        seen[block] = stamp;
        int k = 0;
        const char *list[] = {"small", "qkv", "o", "gate_up", "down", "out_f32", "out_i8", "ng_index",
                              "ng_keys", "ng_rows_f32", "ng_rows_i8", "ng_proj_f32", "ng_proj_i8", "norm"};
        while (k < 14 && strcmp(names[block], list[k])) k++;
        bytes_by_kind[k] += (sizes[block] + 511) / 512 * 512;
    }
    return fixed_file + (size_t)sectors[block] * 512;
}

void hd_trace(int kind, int layer, const float *in, const float *out)
{
    if (!tracing) return;
    const float *w = (const float *)(f32 + kHaidassLayerBase[layer] + kHaidassLayerKindOffset[layer][kind]);
    const int rows = kind == 1 ? 1536 : kind == 9 ? 3328 : 512, cols = kind == 10 ? 1664 : 512;
    for (int r = 0; r < rows; r++) {
        float sum = 0.0f;
        for (int c = 0; c < cols; c++) sum += w[(size_t)r * cols + c] * in[c];
        err2[kind] += (double)(out[r] - sum) * (out[r] - sum);
        ref2[kind] += (double)sum * sum;
    }
}

static uint8_t *slurp(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *p = aligned_alloc(4096, (*size + 4095) / 4096 * 4096);
    if (!p || fread(p, 1, *size, f) != *size) { perror(path); exit(1); }
    fclose(f);
    return p;
}

static double kl(const float *ref, const float *got)
{
    double mr = -1e30, mg = -1e30, zr = 0, zg = 0, sum = 0;
    for (int i = 0; i < HD_VOCAB; i++) { if (ref[i] > mr) mr = ref[i]; if (got[i] > mg) mg = got[i]; }
    for (int i = 0; i < HD_VOCAB; i++) { zr += exp(ref[i] - mr); zg += exp(got[i] - mg); }
    for (int i = 0; i < HD_VOCAB; i++) {
        const double lp = ref[i] - mr - log(zr), lq = got[i] - mg - log(zg);
        sum += exp(lp) * (lp - lq);
    }
    return sum;
}

static int stops(int t) { return t == 0 || t == 36801 || t == 36802; }

int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    size_t n32, nfx;
    f32 = slurp(argv[1], &n32);
    fixed_file = slurp(argv[2], &nfx);
    uint32_t count;
    memcpy(&count, fixed_file + 4, 4);
    if (memcmp(fixed_file, "HDF1", 4) || count != HD_BLOCKS) { fprintf(stderr, "bad file\n"); return 1; }
    for (unsigned i = 0; i < count; i++) {
        const uint8_t *e = fixed_file + 512 + 32 * (size_t)i;
        memcpy(names[i], e, 16);
        memcpy(&sectors[i], e + 20, 4);
        memcpy(&sizes[i], e + 24, 4);
    }
    static HdState st;
    float *fk = malloc((size_t)HD_LAYERS * HD_MAX_TOKENS * HD_HIDDEN * 4);
    float *fv = malloc((size_t)HD_LAYERS * HD_MAX_TOKENS * HD_HIDDEN * 4);
    hd_set_float_kv(fk, fv);
    float *got = malloc(HD_VOCAB * 4), *ref = malloc((size_t)32 * HD_VOCAB * 4);
    printf("SIZE state %zu scratch %zu float_logits %d block_table %d file %zu\n",
           sizeof(HdState), hd_scratch_bytes(), HD_VOCAB * 4, HD_BLOCKS * 8, nfx);

    const int configs[] = {0, HD_OUT8, HD_KV8, HD_NG8, HD_ALL8};
    const char *labels[] = {"q4", "q4+out8", "q4+kv8", "q4+ng8", "all"};
    FILE *pf = fopen(argv[3], "r");
    if (!pf) return 1;
    char line[8192];
    for (int pi = 0; fgets(line, sizeof line, pf); pi++) {
        int prompt[128], n = 0;
        for (char *tok = strtok(line, " \n"); tok && n < 96; tok = strtok(NULL, " \n")) prompt[n++] = atoi(tok);
        HaidassState rs;
        if (haidass_init(&rs, f32)) return 1;
        int gen[32];
        for (int i = 0; i < n; i++) haidass_step(&rs, prompt[i], ref);
        for (int g = 0; g < 32; g++) {
            const float *row = ref + (size_t)g * HD_VOCAB;
            int best = 0;
            for (int i = 1; i < HD_VOCAB; i++) if (row[i] > row[best]) best = i;
            gen[g] = best;
            if (g < 31) haidass_step(&rs, best, ref + (size_t)(g + 1) * HD_VOCAB);
        }
        haidass_free(&rs);
        printf("REPLY float %d", pi);
        for (int g = 0; g < 32; g++) { printf(" %d", gen[g]); if (stops(gen[g])) break; }
        printf("\n");

        for (int c = 0; c < 5; c++) {
            /* Teacher forced. */
            hd_init(&st, configs[c]);
            int matched = 0, length = 32, best = -1;
            double total = 0;
            tracing = c == 0 || c == 4;
            memset(err2, 0, sizeof err2);
            memset(ref2, 0, sizeof ref2);
            for (int i = 0; i < n; i++) { stamp++; best = hd_step(&st, prompt[i], got); }
            for (int g = 0; g < 32; g++) {
                if (best < 0) { fprintf(stderr, "hd_step failed\n"); return 1; }
                matched += best == gen[g];
                total += kl(ref + (size_t)g * HD_VOCAB, got);
                if (stops(gen[g])) { length = g + 1; break; }
                if (g < 31) { stamp++; best = hd_step(&st, gen[g], got); }
            }
            printf("TF %s %d matched %d/%d kl %.5f", labels[c], pi, matched, length, total / length);
            if (tracing)
                printf(" relerr qkv %.4f o %.4f gate_up %.4f down %.4f", sqrt(err2[1] / ref2[1]),
                       sqrt(err2[6] / ref2[6]), sqrt(err2[9] / ref2[9]), sqrt(err2[10] / ref2[10]));
            printf("\n");
            /* Free running. */
            tracing = 0;
            hd_init(&st, configs[c]);
            static _Alignas(16) char work[33 * 24576];
            stamp++;
            best = hd_prompt(&st, prompt, n, work, sizeof work / hd_token_bytes(), true);
            printf("REPLY %s %d", labels[c], pi);
            for (int g = 0; g < 32 && best >= 0; g++) {
                printf(" %d", best);
                if (stops(best) || g == 31) break;
                stamp++;
                best = hd_step(&st, best, NULL);
            }
            printf("\n");
            fflush(stdout);
        }
    }
    /* One more token of the console formats, counted by tensor kind. */
    memset(bytes_by_kind, 0, sizeof bytes_by_kind);
    hd_init(&st, HD_ALL8);
    for (int i = 0; i < 4; i++) { stamp++; if (i == 3) memset(bytes_by_kind, 0, sizeof bytes_by_kind); hd_step(&st, 100 + i, NULL); }
    const char *list[] = {"small", "qkv", "o", "gate_up", "down", "out_f32", "out_i8", "ng_index",
                          "ng_keys", "ng_rows_f32", "ng_rows_i8", "ng_proj_f32", "ng_proj_i8", "norm"};
    uint64_t all = 0;
    for (int k = 0; k < 14; k++)
        if (bytes_by_kind[k]) { printf("BYTES %s %llu\n", list[k], (unsigned long long)bytes_by_kind[k]); all += bytes_by_kind[k]; }
    printf("BYTES total %llu\n", (unsigned long long)all);
    return 0;
}
