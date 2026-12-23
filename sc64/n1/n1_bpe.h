/* n1_bpe.h: the model's byte-level BPE (pebble-2k-tokenizer.json) on the console. Header only, C99, no malloc, no libm.
 * Same ids as the PC library: added token "<|eos|>", GPT-2 split, lowest merge rank first, leftmost on a tie.
 * The table (n1_bpe.bin, made by gen_tok.py) stays in the cartridge and is copied into scratch on every call.
 *
 * n1_bpe_encode: text[0..len) (ASCII, any length; tabs and newlines allowed) -> ids[0..return).
 * read(dst, off, len): copy len table bytes from offset base + off. dst is 16-byte aligned, len is 16..512 and a
 * multiple of 16, off - base is a multiple of 16. The caller handles the data cache.
 * scratch: N1_BPE_SCRATCH bytes, any alignment, free again on return. Returns -1 on: a byte >= 0x80, more than
 * max_ids ids, a word over N1_BPE_MAXWORD bytes, small scratch or a wrong table. */
#ifndef N1_BPE_H
#define N1_BPE_H
#include <stdint.h>

#define N1_BPE_MAXWORD 512
#define N1_BPE_TABMAX 8192              /* largest n1_bpe.bin accepted */
#define N1_BPE_SLOTS 4096               /* merge hash, a power of two above the merge count */
#define N1_BPE_SCRATCH (N1_BPE_TABMAX + N1_BPE_SLOTS * 2 + N1_BPE_MAXWORD * 2 + 16)

typedef void (*n1_bpe_read_fn)(void *dst, uint32_t off, uint32_t len);

static uint32_t n1_bpe_be16(const uint8_t *p) { return (uint32_t)p[0] << 8 | p[1]; }
static int n1_bpe_space(int c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
static int n1_bpe_class(int c) { return (unsigned)((c | 32) - 'a') < 26 ? 1 : (unsigned)(c - '0') < 10 ? 2 : 3; }

static int n1_bpe_eos(const char *s, int i, int len)
{
    const char *t = "<|eos|>";
    int k = 0;
    while (t[k] && i + k < len && s[i + k] == t[k]) k++;
    return !t[k];
}

/* End of the split piece that starts at i: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+ */
static int n1_bpe_next(const char *s, int i, int lim)
{
    int j, k = i, c;
    if (s[i] == '\'' && i + 1 < lim) {
        c = s[i + 1];
        if (c == 's' || c == 't' || c == 'm' || c == 'd') return i + 2;
        if (i + 2 < lim && (((c == 'r' || c == 'v') && s[i + 2] == 'e') || (c == 'l' && s[i + 2] == 'l'))) return i + 3;
    }
    if (s[i] == ' ' && i + 1 < lim && !n1_bpe_space(s[i + 1])) k = i + 1;
    if (!n1_bpe_space(s[k])) {
        c = n1_bpe_class(s[k]);
        for (j = k + 1; j < lim && !n1_bpe_space(s[j]) && n1_bpe_class(s[j]) == c; j++) {}
        return j;
    }
    for (j = i + 1; j < lim && n1_bpe_space(s[j]); j++) {}
    return (j < lim && j - i > 1) ? j - 1 : j;
}

static int n1_bpe_encode(const char *text, int len, uint16_t *ids, int max_ids,
                         n1_bpe_read_fn read, uint32_t base, void *scratch, uint32_t scratch_len)
{
    uint8_t *tab = (uint8_t *)scratch + (-(uintptr_t)scratch & 15);
    uint16_t *slot = (uint16_t *)(tab + N1_BPE_TABMAX), *sym = slot + N1_BPE_SLOTS;
    uint32_t *merge, size, off, n_merge, first, h, key;
    int i, j, k, n, at, lim, out = 0;

    if (scratch_len < N1_BPE_SCRATCH || len < 0) return -1;
    for (i = 0; i < len; i++)
        if ((unsigned char)text[i] >= 0x80) return -1;

    read(tab, base, 512);
    if (tab[0] != 'N' || tab[1] != '1' || tab[2] != 'B' || tab[3] != 'P') return -1;
    n_merge = n1_bpe_be16(tab + 4);
    first = n1_bpe_be16(tab + 6);
    size = n1_bpe_be16(tab + 8) << 16 | n1_bpe_be16(tab + 10);
    if (size > N1_BPE_TABMAX || (size & 15) || 272 + n_merge * 4 > size || n_merge >= N1_BPE_SLOTS) return -1;
    for (off = 512; off < size; off += 512)
        read(tab + off, base + off, size - off < 512 ? size - off : 512);

    merge = (uint32_t *)(void *)(tab + 272);                 /* (left id << 16 | right id), in rank order */
    for (i = 0; i < N1_BPE_SLOTS; i++) slot[i] = 0;
    for (i = 0; i < (int)n_merge; i++) {
        const uint8_t *p = tab + 272 + i * 4;
        merge[i] = key = n1_bpe_be16(p) << 16 | n1_bpe_be16(p + 2);
        for (h = key * 0x9E3779B1u >> 20; slot[h]; h = (h + 1) & (N1_BPE_SLOTS - 1)) {}
        slot[h] = (uint16_t)(i + 1);
    }

    for (i = 0; i < len; ) {
        if (n1_bpe_eos(text, i, len)) {
            if (out >= max_ids) return -1;
            ids[out++] = 0;
            i += 7;
            continue;
        }
        for (lim = i + 1; lim < len && !n1_bpe_eos(text, lim, len); lim++) {}
        for (; i < lim; i = j) {
            j = n1_bpe_next(text, i, lim);
            n = j - i;
            if (n > N1_BPE_MAXWORD) return -1;
            for (k = 0; k < n; k++)
                sym[k] = (uint16_t)n1_bpe_be16(tab + 16 + 2 * (unsigned char)text[i + k]);
            for (;;) {
                uint32_t best = n_merge;
                at = 0;
                for (k = 0; k + 1 < n; k++) {
                    key = (uint32_t)sym[k] << 16 | sym[k + 1];
                    for (h = key * 0x9E3779B1u >> 20; slot[h]; h = (h + 1) & (N1_BPE_SLOTS - 1))
                        if (merge[slot[h] - 1] == key) {
                            if (slot[h] - 1u < best) { best = slot[h] - 1u; at = k; }
                            break;
                        }
                }
                if (best == n_merge) break;
                sym[at] = (uint16_t)(first + best);
                for (n--, k = at + 1; k < n; k++) sym[k] = sym[k + 1];
            }
            if (out + n > max_ids) return -1;
            for (k = 0; k < n; k++) ids[out++] = sym[k];
        }
    }
    return out;
}
#endif
