/* C driver: feeds each prompt from a file (one prompt per line, space
 * separated token ids), generates greedily (up to 32 tokens, stopping
 * after 36802 or an end token 0/36801), and writes a binary results
 * file with, per prompt: generated ids and, for the last prompt token
 * and the first 3 generated tokens, the logits and the residual stream
 * after each layer (from HaidassState.resid).
 *
 * Usage: check_main <weights.bin> <prompts.txt> <results.bin>
 * Binary layout per prompt: int32 num_generated, int32 generated ids,
 * int32 num_captures, then per capture: float logits[36864],
 * float resid[31*512] (layer-major, residual after each layer).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "haidass.c"

static int argmax(const float *logits) {
    int best = 0;
    for (int i =  1; i < VOCAB; i++)
        if (logits[i] > logits[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <weights.bin> <prompts.txt> <results.bin>\n", argv[0]);
        return 1;
    }
    FILE *wf = fopen(argv[1], "rb");
    if (!wf) { perror("weights"); return 1; }
    fseek(wf, 0, SEEK_END);
    long size = ftell(wf);
    fseek(wf, 0, SEEK_SET);
    uint8_t *weights = malloc(size);
    if (fread(weights, 1, size, wf) != (size_t)size) { perror("read weights"); return 1; }
    fclose(wf);

    FILE *pf = fopen(argv[2], "r");
    if (!pf) { perror("prompts"); return 1; }
    FILE *out = fopen(argv[3], "wb");
    if (!out) { perror("results"); return 1; }

    char line[8192];
    float *logits = malloc(VOCAB * sizeof(float));
    while (fgets(line, sizeof(line), pf)) {
        int prompt_ids[1024];
        int n_prompt = 0;
        char *p = line;
        while (*p) {
            int v;
            if (sscanf(p, "%d", &v) == 1) {
                if (n_prompt < 1024) prompt_ids[n_prompt++] = v;
                while (*p && *p != ' ' && *p != '\n') p++;
                while (*p == ' ' || *p == '\n') p++;
            } else {
                break;
            }
        }
        if (n_prompt == 0) continue;
        HaidassState st;
        if (haidass_init(&st, weights) != 0) { fprintf(stderr, "init failed\n"); return 1; }
        /* Feed the prompt, capturing at the last prompt token. */
        for (int i = 0; i < n_prompt; i++) {
            if (haidass_step(&st, prompt_ids[i], logits) != 0) { fprintf(stderr, "step failed\n"); return 1; }
        }
        int generated[32];
        int n_gen = 0;
        /* Generate greedily, then re-run to write the capture data. */
        int stop = 0;
        while (n_gen < 32 && !stop) {
            int nxt = argmax(logits);
            generated[n_gen++] = nxt;
            if (haidass_step(&st, nxt, logits) != 0) { fprintf(stderr, "step failed\n"); return 1; }
            if (nxt == 0 || nxt == 36801 || nxt == 36802) stop = 1;
        }
        /* Re-run the prompt and first generated tokens to write captures. */
        haidass_free(&st);
        if (haidass_init(&st, weights) != 0) { fprintf(stderr, "init failed\n"); return 1; }
        int n_capture = 1 + (n_gen < 3 ? n_gen : 3);
        /* Write prompt record header. */
        int32_t hdr[2] = { (int32_t)n_gen, (int32_t)n_capture };
        fwrite(hdr, sizeof(int32_t), 2, out);
        for (int i = 0; i < n_gen; i++) {
            int32_t v = generated[i];
            fwrite(&v, sizeof(int32_t), 1, out);
        }
        /* Capture 0: last prompt token. */
        for (int i = 0; i < n_prompt; i++)
            if (haidass_step(&st, prompt_ids[i], logits) != 0) { fprintf(stderr, "step failed\n"); return 1; }
        fwrite(logits, sizeof(float), VOCAB, out);
        fwrite(st.resid, sizeof(float), (size_t)N_LAYERS * HIDDEN, out);
        /* Captures 1..min(3,n_gen): first generated tokens. */
        for (int k = 0; k < n_capture - 1; k++) {
            if (haidass_step(&st, generated[k], logits) != 0) { fprintf(stderr, "step failed\n"); return 1; }
            fwrite(logits, sizeof(float), VOCAB, out);
            fwrite(st.resid, sizeof(float), (size_t)N_LAYERS * HIDDEN, out);
        }
        haidass_free(&st);
    }
    fclose(pf);
    fclose(out);
    free(logits);
    free(weights);
    return 0;
}
