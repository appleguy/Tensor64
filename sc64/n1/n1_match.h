/* n1_match.h: which stored fact (or none) does a typed question ask about? Header only, C99, no malloc, sqrtf only, no static arrays.
 * Includes n1_wp.h (tok-20261222, unchanged). The card files come from make_match.py.
 *
 * Three files (ids passed to read), each read by sector, k = fact number = line order of the facts input (as n1_fact.h):
 *   N1_MATCH_WORDS  t64n1/words-<image>.bin  sector w = WordPiece id w: 256 int8, float scale at byte 256
 *   N1_MATCH_CODES  t64n1/codes-<image>.bin  sector 0: n1_match_head; from sector 1: 32 bytes a fact (4 x 64 bits, number i at bit 63 - i % 64), 16 a sector
 *   N1_MATCH_KEYS   t64n1/keys-<image>.bin   sector k: 256 int8, float scale at byte 256
 * All numbers are in the byte order of the machine that reads them: big-endian files for the console (make_match.py --native for a PC).
 *
 * Steps: question -> word ids -> sum of the word rows, unit length -> sign code; pass over all sign codes keeping the 16 nearest
 * (fewest differing signs, lower fact number first) -> read those 16 int8 keys, score = scale x (question . key) in float, best wins
 * (tie: lower number) -> below the header's threshold: none.
 *
 * read(file, sector, count, dst): nonzero = ok (as n1_fact_read). dst is 16-byte aligned, inside scratch; the caller handles the data cache.
 * scratch: borrowed, N1_MATCH_MIN bytes or more, any alignment. Bytes past the first ~1.2 KB hold code chunks of up to 64 KB, so
 * N1_MATCH_BEST bytes give the fewest reads; more is not used. Stack: under 1 KB beside n1_wp's. */
#ifndef N1_MATCH_H
#define N1_MATCH_H
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "n1_wp.h"

enum { N1_MATCH_WORDS, N1_MATCH_CODES, N1_MATCH_KEYS };
#define N1_MATCH_DIM 256
#define N1_MATCH_MAXTEXT 80
#define N1_MATCH_TOP 16
#define N1_MATCH_CHUNK 128                                  /* sectors of codes in one read, at most */
#define N1_MATCH_FIXED (4 * N1_MATCH_DIM + 2 * N1_MATCH_MAXTEXT)
#define N1_MATCH_MIN (16 + N1_MATCH_FIXED + N1_WP_SCRATCH)
#define N1_MATCH_BEST (16 + N1_MATCH_FIXED + 512 * N1_MATCH_CHUNK)
#define N1_MATCH_NONE (-1)
#define N1_MATCH_ERROR (-2)                                 /* bad input, scratch, files or a failed read */

typedef int (*n1_match_read_fn)(int file, uint32_t sector, uint32_t count, void *dst);
typedef struct { char magic[8]; uint32_t count, words, dim; float threshold; char image[64]; } n1_match_head;

static uint32_t n1_match_differ(const uint64_t *a, const uint64_t *b) {
    uint64_t t = 0;
    for (int i = 0; i < N1_MATCH_DIM / 64; i++) {
        uint64_t v = a[i] ^ b[i];
        v -= (v >> 1) & 0x5555555555555555ull; v = (v & 0x3333333333333333ull) + ((v >> 2) & 0x3333333333333333ull);
        t += (v + (v >> 4)) & 0x0f0f0f0f0f0f0f0full;        /* bytes: at most 32 after four words */
    }
    t = (t & 0x00ff00ff00ff00ffull) + ((t >> 8) & 0x00ff00ff00ff00ffull);   /* 16-bit lanes: the total can be 256 */
    return (uint32_t)((t * 0x0001000100010001ull) >> 48);
}

/* text[0..len): at most 80 printable ASCII characters. wp_read, wp_base: n1_wp's table (n1_wp.bin, in the cartridge).
 * image: the 64 bytes the files must carry (N1_IMAGE), or NULL. Returns the fact number, N1_MATCH_NONE or N1_MATCH_ERROR.
 * score (may be NULL): the best fact's cosine, also when it is under the threshold; best (may be NULL): that fact, or -1. */
static int n1_match(const char *text, int len, n1_match_read_fn read, n1_wp_read_fn wp_read, uint32_t wp_base, const char *image,
                    void *scratch, uint32_t scratch_len, float *score, int *best) {
    if (score) *score = 0.f;
    if (best) *best = -1;
    if (len < 0 || len > N1_MATCH_MAXTEXT || scratch_len < N1_MATCH_MIN) return N1_MATCH_ERROR;
    for (int i = 0; i < len; i++) if (text[i] < 0x20 || text[i] > 0x7e) return N1_MATCH_ERROR;

    uint32_t skew = (uint32_t)(-(uintptr_t)scratch & 15);
    uint8_t *base = (uint8_t *)scratch + skew;
    float *q = (float *)base;
    uint16_t *ids = (uint16_t *)(base + 4 * N1_MATCH_DIM);
    uint8_t *io = base + N1_MATCH_FIXED;                    /* 16-aligned; n1_wp's scratch first, then every card read */
    uint32_t room = (scratch_len - skew - N1_MATCH_FIXED) / 512;
    if (room > N1_MATCH_CHUNK) room = N1_MATCH_CHUNK;

    int n = n1_wp_encode(text, len, ids, N1_MATCH_MAXTEXT, wp_read, wp_base, io, N1_WP_SCRATCH);
    if (n < 0) return N1_MATCH_ERROR;

    if (!read(N1_MATCH_CODES, 0, 1, io)) return N1_MATCH_ERROR;
    const n1_match_head *h = (const n1_match_head *)io;
    if (memcmp(h->magic, "N1MATCH1", 8) || h->dim != N1_MATCH_DIM || (image && memcmp(h->image, image, 64))) return N1_MATCH_ERROR;
    uint32_t count = h->count, words = h->words;
    float threshold = h->threshold;

    for (int i = 0; i < N1_MATCH_DIM; i++) q[i] = 0.f;
    for (int w = 0; w < n; w++) {
        if (!ids[w]) continue;                              /* unknown word */
        if (ids[w] >= words || !read(N1_MATCH_WORDS, ids[w], 1, io)) return N1_MATCH_ERROR;
        const int8_t *row = (const int8_t *)io;
        float s = *(const float *)(io + N1_MATCH_DIM);
        for (int i = 0; i < N1_MATCH_DIM; i++) q[i] += (float)row[i] * s;
    }
    float norm = 0.f;
    for (int i = 0; i < N1_MATCH_DIM; i++) norm += q[i] * q[i];
    if (!(norm > 0.f)) return N1_MATCH_NONE;                /* no known word */
    norm = 1.f / sqrtf(norm);
    uint64_t qc[N1_MATCH_DIM / 64] = { 0 };
    for (int i = 0; i < N1_MATCH_DIM; i++) { q[i] *= norm; if (q[i] >= 0.f) qc[i / 64] |= 1ull << (63 - i % 64); }

    uint32_t near_d[N1_MATCH_TOP], near_k[N1_MATCH_TOP];
    int m = 0;
    for (uint32_t k = 0, sector = 1; k < count; sector += room) {
        uint32_t secs = (count - k + 15) / 16;
        if (secs > room) secs = room;
        if (!read(N1_MATCH_CODES, sector, secs, io)) return N1_MATCH_ERROR;
        const uint64_t *c = (const uint64_t *)io;
        for (uint32_t j = 0; j < 16 * secs && k < count; j++, k++, c += 4) {
            uint32_t d = n1_match_differ(c, qc);
            if (m == N1_MATCH_TOP && d >= near_d[m - 1]) continue;
            int at = m < N1_MATCH_TOP ? m++ : N1_MATCH_TOP - 1;
            for (; at && near_d[at - 1] > d; at--) { near_d[at] = near_d[at - 1]; near_k[at] = near_k[at - 1]; }
            near_d[at] = d; near_k[at] = k;
        }
    }

    int top = -1;
    float top_s = 0.f;
    for (int j = 0; j < m; j++) {
        if (!read(N1_MATCH_KEYS, near_k[j], 1, io)) return N1_MATCH_ERROR;
        const int8_t *key = (const int8_t *)io;
        float s = 0.f;
        for (int i = 0; i < N1_MATCH_DIM; i++) s += q[i] * (float)key[i];
        s *= *(const float *)(io + N1_MATCH_DIM);
        if (top < 0 || s > top_s || (s == top_s && (int)near_k[j] < top)) { top = (int)near_k[j]; top_s = s; }
    }
    if (score) *score = top_s;
    if (best) *best = top;
    return top >= 0 && top_s > threshold ? top : N1_MATCH_NONE;
}
#endif
