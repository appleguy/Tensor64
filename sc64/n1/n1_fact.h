/* n1_fact.h: facts whose stored states were made on the PC (host_facts.c), read from the card by fact number. Include after n1_state.h. Off unless N1_FACTS.
 * Three files in t64n1/ on the card, their places found once, then read by sector. All numbers big-endian.
 *   facts-<image>.bin    sector 0: "N1FACTS1", count, sectors per 16-piece record, per 32-piece record, 0, N1_IMAGE (64 bytes); sector 1 + k: pieces, record, text
 *   facts16-<image>.bin  records of facts of up to 16 pieces; facts32-<image>.bin: 17 to 32 pieces
 * A record is the stored state of n1_state.h (ids[128], raw, ks, vs, cache blocks), padded to whole sectors. */
#ifndef N1_FACT_H
#define N1_FACT_H
#define N1_FACT_SECS(p) ((uint32_t)((N1_ST_HEAD + N1_ST_BLKS(p) + 511) / 512))
#define N1_FACT_TEXT 504
/* A question after a card always starts "\nQuestion:", so host_facts puts those 6 pieces into the stored state too when it fits (32 places): they are
 * not computed at the first word. n1_fact_info.pieces = the card's pieces + 256 * the pieces stored after them (0 in older files) */
#define N1_FACT_LEAD 6
static const uint16_t n1_fact_lead[N1_FACT_LEAD] = { 199, 49, 85, 394, 290, 26 };
typedef struct { char magic[8]; uint32_t count, s16, s32, zero; char image[64]; } n1_fact_head;
typedef struct { uint32_t pieces, rec; char text[N1_FACT_TEXT]; } n1_fact_info;

/* The copy bonus: piece ids of the fact that the question q lacks get `bias` added once to their logits y (2048 of them, before n1_sample). Two settings,
 * because a larger bonus also recites a card that does not answer the question more often (engram/factsent/use-20261222/REDTEAM.md, 173 facts: bonus
 * 0 / 0.5 / 1 puts the answer in the reply 73 / 83 / 87% of the time and recites an unrelated card 22 / 37 / 46%). A build may set either; 0 turns it off. */
#ifndef N1_FACT_BIAS
#define N1_FACT_BIAS 0.5f        /* the search picked the card, so it may be the wrong one */
#endif
#ifndef N1_FACT_BIAS_HAND
#define N1_FACT_BIAS_HAND 1.f    /* matched by hand: the built-in questions */
#endif
static void n1_fact_bias(float *y, const uint16_t *fact, int nf, const uint16_t *q, int nq, float bias) {
    uint32_t skip[2048 / 32] = { 0 }; for (int i = 0; i < nq; i++) skip[q[i] >> 5] |= 1u << (q[i] & 31);
    for (int i = 0; i < nf; i++) if (!(skip[fact[i] >> 5] >> (fact[i] & 31) & 1u)) { y[fact[i]] += bias; skip[fact[i] >> 5] |= 1u << (fact[i] & 31); }
}

#ifndef N1_FACT_HOST
#ifdef N1_MATCH                /* the typed question's search (n1_match.h): its words, codes and keys files are three more files behind the facts */
#include "n1_match.h"
#define N1_FACT_FILES 6
#else
#define N1_FACT_FILES 3
#endif
static uint32_t fact_secs[N1_FACT_FILES], fact_count; static int fact_extra;
#ifdef N1_EMU   /* the emulator has no card: the ROM holds the three files where the stored states go, behind a sector naming their first sectors */
static uint32_t fact_at[N1_FACT_FILES];
static int n1_fact_read(int f, uint32_t s, uint32_t count, uint8_t *d) {
    if (s + count > fact_secs[f]) return 0;
#ifdef N1_MATCH     /* the word table is far too big for the ROM: only the rows the test asks for, behind two sectors naming them (make_match.py --emu) */
    if (f == 3 + N1_MATCH_WORDS) { static uint32_t list[256] A16; static int got; if (!got++) n1_read(list, N1_ST_OFF + 512 * fact_at[f], sizeof list);
        for (uint32_t i = 0; i < list[0] && i < 255; i++) if (list[1 + i] == s && count == 1) { n1_read(d, N1_ST_OFF + 512 * (fact_at[f] + 2 + i), 512); return 1; }
        return 0; }
#endif
    n1_read(d, N1_ST_OFF + 512 * (fact_at[f] + s), 512 * count); return 1;
}
static int fact_files(void) {
    static uint8_t b[512 + 16] A16; n1_read(b + 16, N1_ST_OFF, 512); const uint32_t *h = (const uint32_t *)(b + 16); if (h[0] != 0x46414354u) return 1;   /* "FACT" */
    for (int f = 0; f < N1_FACT_FILES; f++) { fact_at[f] = h[1 + 2 * f]; fact_secs[f] = h[2 + 2 * f]; }
    return 0;
}
#else
/* where each file lies, as runs of consecutive clusters (a fresh copy is one run; a used card may give a file several): the run's first sector
 * in its file and on the card. All files share the entries */
enum { FACT_RUNS = 96 };
static struct { uint32_t sec, lba; } fact_run[FACT_RUNS]; static int fact_end[N1_FACT_FILES];   /* one past each file's last run */
static int n1_fact_read(int f, uint32_t s, uint32_t count, uint8_t *d) {
    if (s + count > fact_secs[f]) return 0;
    for (uint32_t at = 0, k; at < count; at += k) { int i = fact_end[f] - 1; while (fact_run[i].sec > s + at) i--;       /* every file's first run is at 0 */
        k = count - at < 64 ? count - at : 64; if (i + 1 < fact_end[f] && k > fact_run[i + 1].sec - (s + at)) k = fact_run[i + 1].sec - (s + at);
        LBA_t l = (LBA_t)fact_run[i].lba + (s + at - fact_run[i].sec);
        if (disk_read(0, d + 512 * at, l, k) != RES_OK && disk_read(0, d + 512 * at, l, k) != RES_OK) return 0; }
    return 1;
}
/* the runs and size of each file; 0 = ok, else the stage that failed */
static int fact_files(void) {
    static const char *const name[N1_FACT_FILES] = { "t64n1/facts-" N1_IMAGE ".bin", "t64n1/facts16-" N1_IMAGE ".bin", "t64n1/facts32-" N1_IMAGE ".bin",
#ifdef N1_MATCH
        "t64n1/words-" N1_IMAGE ".bin", "t64n1/codes-" N1_IMAGE ".bin", "t64n1/keys-" N1_IMAGE ".bin",
#endif
    }; static FIL f; int runs = 0;
    for (int i = 0; i < N1_FACT_FILES; i++) {
        if (f_open(&f, name[i], FA_READ) != FR_OK) return 10 + i;          /* no drive prefix: this is FatFs itself */
        FATFS *fs = f.obj.fs; uint32_t bytes = 512 * fs->csize, size = (uint32_t)f_size(&f), n = (uint32_t)(((uint64_t)size + bytes - 1) / bytes);
        for (uint32_t c = 0, last = 0; c < n; c++) { uint64_t o = (uint64_t)(c + 1) * bytes; if (f_lseek(&f, o > size ? size : o) != FR_OK) return 20 + i;
            if (!c || f.clust != last + 1) { if (runs == FACT_RUNS) return 30 + i;      /* in too many pieces: copy it again to a fresh card */
                fact_run[runs].sec = c * fs->csize; fact_run[runs++].lba = (uint32_t)(fs->database + (LBA_t)(f.clust - 2) * fs->csize); }
            last = f.clust; }
        fact_end[i] = runs; fact_secs[i] = size / 512; f_close(&f);
    }
    return 0;
}
#endif
/* 0 = ok, else the stage that failed; call once, after n1_setup */
static int n1_facts_open(void) {
    static uint8_t b[512 + 16] A16; static const char im[64] = N1_IMAGE; fact_count = 0; ld_pause(); pi_disarm(); cfg_dirty = 1;
    int r = fact_files(); if (r) return r;
    if (!n1_fact_read(0, 0, 1, b + 16)) return 40;
    const n1_fact_head *h = (const n1_fact_head *)(b + 16);
    if (memcmp(h->magic, "N1FACTS1", 8) || memcmp(h->image, im, 64)) return 41;      /* made for other weights */
    if (h->s16 != N1_FACT_SECS(16) || h->s32 != N1_FACT_SECS(32) || h->count >= fact_secs[0]) return 42;
    fact_count = h->count; return 0;
}
/* fact k: its piece ids to ids[0..p-1], its words to text, its state to the start of area; returns p (the card alone), 0 on failure. area then holds it until n1_fact_take:
 * no n1_step in between */
static int n1_fact_get(uint32_t k, uint16_t *ids, char *text) {
    static uint8_t b[512 + 16] A16; if (k >= fact_count) return 0;
    ld_pause(); pi_disarm(); cfg_dirty = 1; den_next = -1;
    if (!n1_fact_read(0, 1 + k, 1, b + 16)) return 0;
    const n1_fact_info *f = (const n1_fact_info *)(b + 16); int p = f->pieces & 255, m = p + (int)(f->pieces >> 8); if (p < 1 || m < p || m > N1_ST_POS) return 0;
    memcpy(text, f->text, N1_FACT_TEXT); text[N1_FACT_TEXT - 1] = 0;
    uint32_t n = N1_FACT_SECS(m > 16 ? 32 : 16); int ok = n1_fact_read(m > 16 ? 2 : 1, f->rec * n, n, area);
    data_cache_hit_writeback_invalidate(area, 512 * n);   /* the expert loader DMAs here with no cache operation: leave no dirty line */
    if (!ok) return 0;
    memcpy(ids, area, 2 * p); fact_extra = m - p; return p;
}
/* n1_st as after the stored pieces; ids: the card's p pieces (from n1_fact_get), then the newline and the question. Returns how many are done: p or more;
 * 0 if the prompt does not go on as the stored state does (the whole of it is then read: the state cannot be cut back) */
static int n1_fact_take(int p, const uint16_t *ids) {
    p += fact_extra; if (fact_extra && memcmp(area, ids, 2 * p)) return 0;
    const float *f = (const float *)(area + 256); memcpy(n1_st->ids, area, 2 * p); memcpy(n1_st->raw, f, N1_ST_RAW); f += N1_ST_RAW / 4;
    for (int i = 0; i < N1_KVN; i++) { n1_kv *k = n1_st->kv + i; for (int h = 0; h < 4; h++, f += N1_ST_POS) memcpy(k->ks[h], f, 4 * p); for (int h = 0; h < 4; h++, f += N1_ST_POS) memcpy(k->vs[h], f, 4 * p); }
    memcpy(UncachedAddr(kvm), area + N1_ST_HEAD, N1_ST_BLKS(p)); n1_st->n = p; return p;
}
#endif
#endif
