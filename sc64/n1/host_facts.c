/* host_facts IMAGEDIR FACTS OUTDIR [EMU.bin]: the three card files of n1_fact.h. FACTS: a line per fact, "id id id ... <tab> words"; the ids are the pieces
 * the model reads before the question (for example those of "Answer: <fact>"). EMU.bin: the same three files in one, for the emulator ROM (mkrom.py --state). */
#include <stdio.h>
#include <stdlib.h>
#define N1_TOKEN
#include "n1.h"
#define N1_STATE_HOST
#include "n1_state.h"
#define N1_FACT_HOST
#include "n1_fact.h"
static FILE *cart, *sd;
#ifdef N1_FACT_NATIVE                      /* for a test of n1_fact.h on a little-endian host */
#define BE32(x) (x)
#define BE16(x) (x)
#else
#define BE32(x) __builtin_bswap32(x)
#define BE16(x) __builtin_bswap16(x)
#endif
static void rd(FILE *f, void *d, uint64_t o, uint32_t n) { if (fseeko(f, o, 0) || fread(d, 1, n, f) != n) { puts("read"); exit(2); } }
static void n1_read(void *d, uint32_t o, uint32_t n) { rd(cart, d, o, n); }
static void n1_row(uint8_t *d, uint32_t r) { rd(sd, d, n1_row_at(r), N1_ROW_BYTES); }
typedef struct { uint8_t *p; size_t n; } blob;
static void add(blob *b, const void *p, size_t n) { b->p = realloc(b->p, b->n + n); if (!b->p) exit(2); memcpy(b->p + b->n, p, n); b->n += n; }
static void add32(blob *b, const void *p, int n) { for (int i = 0; i < n; i++) { uint32_t u; memcpy(&u, (const char *)p + 4 * i, 4); u = BE32(u); add(b, &u, 4); } }
static void word(blob *b, uint32_t u) { add32(b, &u, 1); }
static void pad(blob *b, size_t n) { static const uint8_t z[512]; while (b->n % n) add(b, z, 1); }
int main(int c, char **v) {
    if (c < 4) return 2;
    char p[999]; snprintf(p, 999, "%s/cart.bin", v[1]); cart = fopen(p, "rb"); snprintf(p, 999, "%s/engram_rows.bin", v[1]); sd = fopen(p, "rb"); snprintf(p, 999, "%s/resident.bin", v[1]); FILE *f = fopen(p, "rb"), *in = fopen(v[2], "r");
    if (!cart || !sd || !f || !in) { puts("open"); return 2; } n1_res = malloc(N1_RESIDENT_BYTES); n1_buf = malloc(700000); rd(f, n1_res, 0, N1_RESIDENT_BYTES);
    static const char im[64] = N1_IMAGE; blob index = { 0, 0 }, r16 = { 0, 0 }, r32 = { 0, 0 }; uint32_t count = 0, n16 = 0, n32 = 0; static char line[4096];
    static n1_state s; static n1_kvb kb[N1_WIN / 16 * N1_KVN]; static float y[2048] __attribute__((aligned(16)));
    while (fgets(line, sizeof line, in)) {
        char *tab = strchr(line, '\t'); if (!tab) continue;
        *tab = 0; char *text = tab + 1; text[strcspn(text, "\r\n")] = 0; int ids[64], n = 0;
        for (char *t = strtok(line, " "); t && n < 64; t = strtok(0, " ")) ids[n++] = atoi(t);
        if (n < 1 || n > N1_ST_POS || strlen(text) >= N1_FACT_TEXT) { fprintf(stderr, "fact %u: %d pieces (1 to %d) or words too long\n", count, n, N1_ST_POS); return 3; }
        int card = n; if (n + N1_FACT_LEAD <= N1_ST_POS) for (int i = 0; i < N1_FACT_LEAD; i++) ids[n++] = n1_fact_lead[i];   /* stored: the card and the question's start */
        memset(&s, 0, sizeof s); memset(kb, 0, sizeof kb); n1_kv_init(s.kv, N1_KVN, kb); for (int i = 0; i < n; i++) n1_step(&s, ids[i], y);
        blob *r = n > 16 ? &r32 : &r16; n1_fact_info info = { BE32(card | (n - card) << 8), BE32(n > 16 ? n32++ : n16++), { 0 } }; strcpy(info.text, text); add(&index, &info, sizeof info); count++;
        for (int i = 0; i < 128; i++) { uint16_t u = BE16(i < n ? ids[i] : 0); add(r, &u, 2); }
        add32(r, s.raw, 4 * N1_FEAT);
        for (int i = 0; i < N1_KVN; i++) { for (int k = 0; k < 4; k++) add32(r, s.kv[i].ks[k], N1_ST_POS); for (int k = 0; k < 4; k++) add32(r, s.kv[i].vs[k], N1_ST_POS); }
        add(r, kb, N1_ST_BLKS(n)); size_t whole = 512 * (size_t)N1_FACT_SECS(n > 16 ? 32 : 16); while (r->n % whole) { static const uint8_t z; add(r, &z, 1); }
    }
    blob head = { 0, 0 }; add(&head, "N1FACTS1", 8); word(&head, count); word(&head, N1_FACT_SECS(16)); word(&head, N1_FACT_SECS(32)); word(&head, 0); add(&head, im, 64); pad(&head, 512);
    add(&head, index.p, index.n);
    blob *out[3] = { &head, &r16, &r32 }; static const char *const stem[3] = { "facts", "facts16", "facts32" };
    for (int i = 0; i < 3; i++) { snprintf(p, 999, "%s/%s-%.64s.bin", v[3], stem[i], N1_IMAGE); FILE *o = fopen(p, "wb"); if (!o || fwrite(out[i]->p, 1, out[i]->n, o) != out[i]->n || fclose(o)) { puts("write"); return 2; } }
    if (c > 4) { blob e = { 0, 0 }; word(&e, 0x46414354u); for (uint32_t i = 0, at = 1; i < 3; i++) { word(&e, at); word(&e, out[i]->n / 512); at += out[i]->n / 512; } pad(&e, 512);
        for (int i = 0; i < 3; i++) add(&e, out[i]->p, out[i]->n);
        FILE *o = fopen(v[4], "wb"); if (!o || fwrite(e.p, 1, e.n, o) != e.n || fclose(o)) { puts("write"); return 2; } }
    printf("%u facts (%u up to 16 pieces, %u up to 32), records %u and %u sectors, err %s\n", count, n16, n32, N1_FACT_SECS(16), N1_FACT_SECS(32), n1_err ? n1_err : "none");
    return n1_err != 0;
}
