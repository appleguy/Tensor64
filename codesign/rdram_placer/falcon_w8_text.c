#include "falcon_w8_text.h"
#include "falcon_w8_text_tables.h"
#include <string.h>

static unsigned cls(uint32_t cp) {
    unsigned lo = 0, hi = FW8_RANGE_COUNT;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (cp < fw8_ranges[mid].lo) hi = mid;
        else if (cp > fw8_ranges[mid].hi) lo = mid + 1;
        else return fw8_ranges[mid].flags;
    }
    return 0;
}

/* Strict UTF-8 (no overlongs, surrogates or > U+10FFFF). Returns bytes used, 0 if bad. */
static unsigned decode(const uint8_t *s, unsigned left, uint32_t *cp) {
    uint8_t b = s[0];
    if (b < 0x80) { *cp = b; return 1; }
    unsigned len = b >= 0xf0 ? 4 : b >= 0xe0 ? 3 : b >= 0xc2 ? 2 : 0;
    if (b > 0xf4 || !len || left < len) return 0;
    uint32_t v = b & (0x3f >> (len - 1));
    for (unsigned i = 1; i < len; ++i) {
        if ((s[i] & 0xc0) != 0x80) return 0;
        v = v << 6 | (s[i] & 0x3f);
    }
    if ((len == 3 && v < 0x800) || (len == 4 && v < 0x10000) || v > 0x10ffff ||
        (v >= 0xd800 && v < 0xe000)) return 0;
    *cp = v;
    return len;
}

typedef struct {
    uint32_t cp[FW8_TEXT_MAX_BYTES];
    uint16_t off[FW8_TEXT_MAX_BYTES + 1];
    uint8_t fl[FW8_TEXT_MAX_BYTES];
} scan;

#define CP(k) (s->cp[k])
#define SP(k) (s->fl[k] & FW8_SPACE)
#define IS_NL(k) (CP(k) == '\r' || CP(k) == '\n')
#define UP(k) (s->fl[k] & FW8_UP)
#define LOW(k) (s->fl[k] & FW8_LOW)

/* [^\r\n\p{L}\p{N}] */
static int prefix_ok(const scan *s, unsigned k) {
    return !IS_NL(k) && !(s->fl[k] & (FW8_L | FW8_N));
}

/* [pre]? Up* Low+ with regex backtracking; returns end index or 0 for no match. */
static unsigned alt1(const scan *s, unsigned i, unsigned end) {
    for (int pre = 1; pre >= 0; --pre) {
        if (pre && !(i < end && prefix_ok(s, i))) continue;
        unsigned b = i + pre, a = b;
        while (a < end && UP(a)) ++a;
        for (unsigned k = a + 1; k-- > b;) {
            if (k < end && LOW(k)) {
                unsigned e = k;
                while (e < end && LOW(e)) ++e;
                return e;
            }
        }
    }
    return 0;
}

/* [pre]? Up+ Low* */
static unsigned alt2(const scan *s, unsigned i, unsigned end) {
    for (int pre = 1; pre >= 0; --pre) {
        if (pre && !(i < end && prefix_ok(s, i))) continue;
        unsigned a = i + pre, b = a;
        while (a < end && UP(a)) ++a;
        if (a > b) {
            while (a < end && LOW(a)) ++a;
            return a;
        }
    }
    return 0;
}

static int sym(const scan *s, unsigned k) { /* [^\s\p{L}\p{N}] */
    return !SP(k) && !(s->fl[k] & (FW8_L | FW8_N));
}

/* One Split match starting at i, or 0. */
static unsigned match(const scan *s, unsigned i, unsigned end) {
    unsigned e = alt1(s, i, end);
    if (e) return e;
    if ((e = alt2(s, i, end))) return e;
    if (s->fl[i] & FW8_N) return i + 1;
    unsigned j = i + (CP(i) == ' ');
    if (j < end && sym(s, j)) { /* ' ?[^\s\p{L}\p{N}]+[\r\n/]*' */
        while (j < end && sym(s, j)) ++j;
        while (j < end && (IS_NL(j) || CP(j) == '/')) ++j;
        return j;
    }
    if (!SP(i)) return 0;
    unsigned w = i;
    while (w < end && SP(w)) ++w;
    for (unsigned k = w; k-- > i;) /* \s*[\r\n]+ : last CR/LF in the run */
        if (IS_NL(k)) return k + 1;
    if (w == end) return w;        /* \s+(?!\S) */
    if (w - i >= 2) return w - 1;
    return w;                      /* \s+ */
}

typedef struct { fw8_span_visitor visit; void *arg; const scan *s; } sink;

static int emit(sink *k, unsigned a, unsigned b, int64_t literal) {
    if (a == b) return 1;
    return k->visit(k->arg, k->s->off[a], k->s->off[b] - k->s->off[a], literal);
}

static int digits(sink *k, unsigned a, unsigned b) {
    unsigned from = a;
    for (unsigned i = a; i < b; ++i) {
        if (k->s->cp[i] >= '0' && k->s->cp[i] <= '9') {
            if (!emit(k, from, i, -1) || !emit(k, i, i + 1, -1)) return 0;
            from = i + 1;
        }
    }
    return emit(k, from, b, -1);
}

static int split(sink *k, unsigned a, unsigned b) { /* Split regex, Isolated */
    unsigned gap = a, i = a;
    while (i < b) {
        unsigned e = match(k->s, i, b);
        if (!e) { ++i; continue; }
        if (!digits(k, gap, i) || !digits(k, i, e)) return 0;
        gap = i = e;
    }
    return digits(k, gap, b);
}

static int punct(sink *k, unsigned a, unsigned b) { /* Punctuation, Contiguous */
    unsigned i = a, gap = a;
    while (i < b) {
        if (!(k->s->fl[i] & FW8_PUNCT)) { ++i; continue; }
        unsigned e = i;
        while (e < b && (k->s->fl[e] & FW8_PUNCT)) ++e;
        if (!split(k, gap, i) || !split(k, i, e)) return 0;
        gap = i = e;
    }
    return split(k, gap, b);
}

static int literal_at(const uint8_t *text, unsigned n, unsigned pos, unsigned *len, int64_t *id) {
    int found = 0;
    for (unsigned i = 0; i < FW8_LITERAL_COUNT; ++i) {
        unsigned l = fw8_literals[i].len;
        if (l <= n - pos && (!found || l > *len) && fw8_literals[i].bytes[0] == text[pos] &&
            memcmp(fw8_literals[i].bytes, text + pos, l) == 0) {
            found = 1; *len = l; *id = fw8_literals[i].id;
        }
    }
    return found;
}

int fw8_text_visit(const uint8_t *text, unsigned n, fw8_span_visitor visit, void *arg) {
    if ((!text && n) || !visit) return FW8_TEXT_ARGS;
    if (n > FW8_TEXT_MAX_BYTES) return FW8_TEXT_TOO_LONG;
    scan s;
    unsigned m = 0;
    for (unsigned p = 0; p < n; ++m) {
        unsigned used = decode(text + p, n - p, &s.cp[m]);
        if (!used) return FW8_TEXT_BAD_UTF8;
        s.off[m] = (uint16_t)p;
        s.fl[m] = (uint8_t)cls(s.cp[m]);
        p += used;
    }
    s.off[m] = (uint16_t)n;
    sink k = {visit, arg, &s};
    unsigned gap = 0, i = 0;
    int ok = 1;
    while (i < m && ok) { /* literal-first: leftmost, then longest */
        /* Match outputs are ignored on a miss; initialize for target GCC. */
        unsigned len = 0;
        int64_t id = -1;
        if (s.cp[i] < 0x80 && literal_at(text, n, s.off[i], &len, &id)) {
            unsigned e = i;
            while (s.off[e] < s.off[i] + len) ++e;
            ok = punct(&k, gap, i) && emit(&k, i, e, id);
            gap = i = e;
        } else ++i;
    }
    if (ok) ok = punct(&k, gap, m);
    return ok ? FW8_TEXT_OK : FW8_TEXT_SPAN_CAP;
}

typedef struct { fw8_span *out; unsigned cap, n; } span_list;

static int append(void *arg, unsigned start, unsigned len, int64_t literal) {
    span_list *s = arg;
    if (s->n >= s->cap) return 0;
    s->out[s->n++] = (fw8_span){start, len, literal};
    return 1;
}

int fw8_text_segment(const uint8_t *text, unsigned n, fw8_span *out, unsigned cap, unsigned *count) {
    if (!count) return FW8_TEXT_ARGS;
    *count = 0;
    if (!out && cap) return FW8_TEXT_ARGS;
    span_list s = {out, cap, 0};
    int rc = fw8_text_visit(text, n, append, &s);
    if (rc == FW8_TEXT_OK) *count = s.n;
    return rc;
}
