/* Host harness: runs the portable core with the exact-integer CPU backend.
 * usage: host_test weights.bin ids.txt new_tokens   (ids.txt: space-separated token ids) */
#include "e2e_core.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *blob = aligned_alloc(64, ((size_t)n + 63) & ~63ul); if (fread(blob, 1, n, f) != (size_t)n) return 3; fclose(f);
    static e_model m; static e_state st;
    if (!e_model_load(&m, blob, n)) { puts("load failed"); return 1; }
    if (m.is_v2) {
        const char *tpath = argc >= 5 ? argv[4] : "/Volumes/NVM/Tensor64-Private/working/t64q1/engram_tables_l110.bin";
        FILE *tf = fopen(tpath, "rb");
        if (!tf) { printf("tables open failed: %s\n", tpath); return 1; }
        fseek(tf, 0, SEEK_END); long tn = ftell(tf); fseek(tf, 0, SEEK_SET);
        uint8_t *tblob = aligned_alloc(64, ((size_t)tn + 63) & ~63ul);
        if (fread(tblob, 1, tn, tf) != (size_t)tn) { puts("tables read failed"); return 1; }
        fclose(tf);
        e_model_set_engram_tables(&m, tblob, 0);
    }
    char *end;
    errno = 0;
    unsigned long requested = strtoul(argv[3], &end, 10);
    if (errno || end == argv[3] || *end || argv[3][0] == '-' || !requested || requested > E_CTX) {
        fputs("invalid generation count\n", stderr); return 2;
    }
    unsigned gen = (unsigned)requested;
    unsigned ids[E_CTX], cnt = 0;
    f = fopen(argv[2], "r");
    if (!f) { fputs("prompt open failed\n", stderr); return 2; }
    char word[128];
    while (fscanf(f, "%127s", word) == 1) {
        errno = 0;
        unsigned long id = strtoul(word, &end, 10);
        if (strlen(word) == sizeof(word) - 1 || errno || end == word || *end || word[0] == '-' || id >= E_VOCAB || cnt >= E_CTX - gen) {
            fputs("invalid or oversized prompt\n", stderr); fclose(f); return 2;
        }
        ids[cnt++] = (unsigned)id;
    }
    if (ferror(f) || !cnt) { fputs("empty or unreadable prompt\n", stderr); fclose(f); return 2; }
    fclose(f);
    e_state_reset(&st);
    int tok = 0;
    for (unsigned i = 0; i < cnt; i++) { tok = e_step(&m, &st, &e_cpu_backend, ids[i], i == cnt - 1); if (tok < 0) { puts("step failed"); return 1; } }
    for (unsigned j = 0; j < gen; j++) {
        printf("%d %08x\n", tok, e_crc32_be_floats(st.logits, E_VOCAB)); fflush(stdout);
        if (j + 1 < gen) {
            e_engram_prefetch(&m, &st, (unsigned)tok, &e_cpu_backend);
            tok = e_step(&m, &st, &e_cpu_backend, (unsigned)tok, true);
            if (tok < 0) { puts("step failed"); return 1; }
        }
    }
    return 0;
}
