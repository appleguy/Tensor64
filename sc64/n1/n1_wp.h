/* n1_wp.h: the fact matcher's WordPiece tokenizer (minishlab/blink-8M, 30,000 entries, BERT lowercasing) on the console.
 * Header only, C99, no malloc, no libm. Ids are the library's (the row in the word-vector table).
 *
 * n1_wp_encode: text[0..len) (ASCII) -> ids[0..return). An unknown word gives one id 0 ([UNK]); the matcher skips 0.
 * read(dst, off, len): copy len table bytes from offset base + off. dst is 16-byte aligned, len is 16..512 and a
 * multiple of 16, off - base is a multiple of 16. The caller handles the data cache.
 * scratch: N1_WP_SCRATCH bytes, any alignment, free again on return. Returns -1 on: a byte >= 0x80, more than
 * max_ids ids, small scratch or a wrong table.
 *
 * Table (n1_wp.bin, made by gen_tok.py): a front part kept in scratch (one-letter ids and, per block, the shortest
 * string that separates it from the block before), then 512-byte blocks of sorted, front-coded entries. Each piece of
 * a word needs at most ONE block read: the longest entry that starts the rest of the word is a prefix of the last
 * entry sorted at or before it, so one scan of that block finds it. */
#ifndef N1_WP_H
#define N1_WP_H
#include <stdint.h>

#define N1_WP_FRONTMAX 4096
#define N1_WP_MAXWORD 100               /* the library's max_input_chars_per_word */
#define N1_WP_SCRATCH (N1_WP_FRONTMAX + 512 + N1_WP_MAXWORD + 16)

typedef void (*n1_wp_read_fn)(void *dst, uint32_t off, uint32_t len);

typedef struct {
    const uint8_t *front;
    uint8_t *blk;
    n1_wp_read_fn read;
    uint32_t base, front_len, have;     /* have: block now in blk */
} n1_wp_t;

static uint32_t n1_wp_be16(const uint8_t *p) { return (uint32_t)p[0] << 8 | p[1]; }

static int n1_wp_punct(int c)
{
    return (c >= '!' && c <= '/') || (c >= ':' && c <= '@') || (c >= '[' && c <= '`') || (c >= '{' && c <= '~');
}

/* Longest entry of dictionary d (0 words, 1 "##" pieces) that starts q[0..qlen); returns its length (0: none). */
static int n1_wp_find(n1_wp_t *w, int d, const uint8_t *q, int qlen, uint32_t *id)
{
    const uint8_t *f = w->front, *p = f + (d ? n1_wp_be16(f + 10) : 528), *b = w->blk;
    uint32_t nw = n1_wp_be16(f + 4), count = n1_wp_be16(f + 4 + 2 * d), mask, k, want = 0;
    uint16_t at[21];                    /* id of the entry that is the current entry's first l bytes */
    int i, l, lp = 0, e, n;

    for (k = 0; k < count; k++, p += l) {           /* last block whose separator is <= q; block 0's is empty */
        l = *p++;
        for (i = 0; i < l && i < qlen && p[i] == q[i]; i++) {}
        if (i < l && (i == qlen || p[i] > q[i])) break;
        want = k;
    }
    if (d) want += nw;
    if (w->have != want) {
        w->read(w->blk, w->base + w->front_len + want * 512, 512);
        w->have = want;
    }
    n = b[0];
    mask = n1_wp_be16(b + 2) << 16 | n1_wp_be16(b + 4);
    p = b + 6;
    for (l = 1; l <= 20; l++)
        if (mask >> (l - 1) & 1) { at[l] = (uint16_t)n1_wp_be16(p); p += 2; }
    for (e = 0; e < n; e++) {
        int s = p[0] >> 4, m = p[0] & 15;           /* bytes shared with the entry before, and new bytes */
        p++;
        if (s == 15) { s = p[0]; m = p[1]; p += 2; }
        if (s <= lp) {
            for (i = 0; i < m && s + i < qlen && p[i] == q[s + i]; i++) {}
            if (i < m && (s + i == qlen || p[i] > q[s + i])) break;      /* sorts after q */
            lp = s + i;
        }
        p += m;
        if (e) mask &= (1u << s) - 1;
        mask |= 1u << (s + m - 1);
        at[s + m] = (uint16_t)n1_wp_be16(p);
        p += 2;
    }
    for (l = lp; l > 0; l--)
        if (mask >> (l - 1) & 1) { *id = at[l]; return l; }
    return 0;
}

/* Append one word's pieces at ids[out]; returns the new count or -1. */
static int n1_wp_word(n1_wp_t *w, const uint8_t *s, int len, uint16_t *ids, int out, int max_ids)
{
    int at, l, first = out;
    uint32_t id;
    for (at = 0; at < len && len <= N1_WP_MAXWORD; at += l) {
        if (len - at == 1) {            /* one byte left: the direct table, no read */
            id = n1_wp_be16(w->front + 16 + (at ? 256 : 0) + 2 * s[at]);
            l = id != 0;
        } else {
            l = n1_wp_find(w, at != 0, s + at, len - at, &id);
        }
        if (!l) break;
        if (out >= max_ids) return -1;
        ids[out++] = (uint16_t)id;
    }
    if (at < len) {                     /* no piece fits, or too long: the whole word is one [UNK] */
        out = first;
        if (out >= max_ids) return -1;
        ids[out++] = 0;
    }
    return out;
}

static int n1_wp_encode(const char *text, int len, uint16_t *ids, int max_ids,
                        n1_wp_read_fn read, uint32_t base, void *scratch, uint32_t scratch_len)
{
    uint8_t *front = (uint8_t *)scratch + (-(uintptr_t)scratch & 15);
    uint8_t *word = front + N1_WP_FRONTMAX + 512;
    n1_wp_t w;
    uint32_t off;
    int i, n = 0, out = 0;

    if (scratch_len < N1_WP_SCRATCH || len < 0) return -1;
    for (i = 0; i < len; i++)
        if ((unsigned char)text[i] >= 0x80) return -1;

    read(front, base, 512);
    if (front[0] != 'N' || front[1] != '1' || front[2] != 'W' || front[3] != 'P') return -1;
    w.front = front;
    w.blk = front + N1_WP_FRONTMAX;
    w.read = read;
    w.base = base;
    w.front_len = n1_wp_be16(front + 8);
    w.have = 0xffffffffu;
    if (w.front_len > N1_WP_FRONTMAX || (w.front_len & 511)) return -1;
    for (off = 512; off < w.front_len; off += 512) read(front + off, base + off, 512);

    for (i = 0; i <= len; i++) {
        int c = i < len ? text[i] : ' ', added = 0;
        if (c == '[' && len - i >= 5 && text[i + 1] == 'U' && text[i + 2] == 'N' && text[i + 3] == 'K' && text[i + 4] == ']')
            added = 1;                  /* the library cuts a literal "[UNK]" out before anything else */
        if (c == '\t' || c == '\n' || c == '\r') c = ' ';
        else if (c < 0x20 || c == 0x7f) continue;           /* other control bytes are dropped, words join */
        if (c == ' ' || added || n1_wp_punct(c)) {
            if (n) {
                out = n1_wp_word(&w, word, n, ids, out, max_ids);
                if (out < 0) return -1;
                n = 0;
            }
            if (added) {
                if (out >= max_ids) return -1;
                ids[out++] = 0;
                i += 4;
            } else if (c != ' ') {      /* each punctuation mark is a word of its own */
                uint8_t mark = (uint8_t)c;
                out = n1_wp_word(&w, &mark, 1, ids, out, max_ids);
                if (out < 0) return -1;
            }
        } else {
            if (c >= 'A' && c <= 'Z') c += 32;
            if (n < N1_WP_MAXWORD) word[n] = (uint8_t)c;
            if (n <= N1_WP_MAXWORD) n++;                    /* N1_WP_MAXWORD + 1 means "too long" */
        }
    }
    return out;
}
#endif
