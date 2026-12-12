/* L1 generated-text wrapping. Ring and tokenizer chunks are bounded. */
#ifndef L1TVTEXT_H
#define L1TVTEXT_H

#include <stddef.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef L1TV_MAX_COLS
#define L1TV_MAX_COLS 64u
#endif
#ifndef L1TV_MAX_ROWS
#define L1TV_MAX_ROWS 16u
#endif

typedef struct {
    unsigned cols, rows;
    char ring[L1TV_MAX_ROWS][L1TV_MAX_COLS + 1]; /* displayed lines */
    unsigned ring_head;    /* slot of the oldest line */
    unsigned ring_count;   /* lines present, <= rows */
    unsigned total_lines;  /* lines produced since init (telemetry) */
    char pend[L1TV_MAX_COLS + 1];    /* line being composed */
    unsigned pend_len;
    char word[L1TV_MAX_COLS + 1];    /* word in progress, spans writes */
    unsigned word_len;
    unsigned pending_space;          /* one space pending between words */
    unsigned long split_words;       /* long words split, telemetry */
} l1tv_t;

/* Initialize for a cols x rows grid. cols <= L1TV_MAX_COLS, rows <=
 * L1TV_MAX_ROWS; larger values are clamped. cols or rows 0 disables the
 * context (writes become no-ops). */
static inline void l1tv_init(l1tv_t *t, unsigned cols, unsigned rows) {
    if (!t) return;
    memset(t, 0, sizeof(*t));
    if (!cols || !rows) return;
    if (cols > L1TV_MAX_COLS) cols = L1TV_MAX_COLS;
    if (rows > L1TV_MAX_ROWS) rows = L1TV_MAX_ROWS;
    t->cols = cols;
    t->rows = rows;
}

/* Push one pending word into the pending line, wrapping if needed. */
static inline void l1tv_push_word(l1tv_t *t) {
    unsigned wl = t->word_len;
    if (!wl) {
        if (t->pending_space && t->pend_len) t->pending_space = 0;
        return;
    }
    unsigned need = t->pend_len + (t->pending_space ? 1u : 0u) + wl;
    if (need > t->cols) {
        /* Finish the pending line; the word starts fresh below. */
        unsigned len = t->pend_len;
        while (len && t->pend[len - 1] == ' ') len--;
        if (len) {
            unsigned slot = t->ring_head + t->ring_count;
            if (slot >= t->rows) slot -= t->rows;
            memcpy(t->ring[slot], t->pend, len);
            t->ring[slot][len] = 0;
            if (t->ring_count < t->rows) t->ring_count++;
            else t->ring_head = (t->ring_head + 1) % t->rows;
            t->total_lines++;
        }
        t->pend_len = 0;
        t->pending_space = 0;
        while (wl > t->cols) {  /* word longer than a whole line: split */
            unsigned slot = t->ring_head + t->ring_count;
            if (slot >= t->rows) slot -= t->rows;
            memcpy(t->ring[slot], t->word, t->cols);
            t->ring[slot][t->cols] = 0;
            if (t->ring_count < t->rows) t->ring_count++;
            else t->ring_head = (t->ring_head + 1) % t->rows;
            t->total_lines++;
            t->split_words++;
            wl -= t->cols;
            memmove(t->word, t->word + t->cols, wl);
        }
        memcpy(t->pend, t->word, wl);
        t->pend_len = wl;
    } else {
        if (t->pending_space && t->pend_len) t->pend[t->pend_len++] = ' ';
        memcpy(t->pend + t->pend_len, t->word, wl);
        t->pend_len += wl;
    }
    t->word_len = 0;
    t->pending_space = 0;
}

/* Stream ASCII bytes (no NUL required). Sanitizes, wraps, and keeps the
 * last `rows` composed lines. O(1) per byte, never blocks: safe inside the
 * L1 decode loop and the sc64aux_poll idle loops (main.c:32,293). */
static inline void l1tv_write(l1tv_t *t, const char *bytes, size_t len) {
    if (!t || !t->cols || !t->rows) return;
    for (size_t i = 0; i < len; i++) {
        unsigned c = (unsigned char)bytes[i];
        if (c == '\n') {
            l1tv_push_word(t);
            unsigned l = t->pend_len;
            while (l && t->pend[l - 1] == ' ') l--;
            if (l) {
                unsigned slot = t->ring_head + t->ring_count;
                if (slot >= t->rows) slot -= t->rows;
                memcpy(t->ring[slot], t->pend, l);
                t->ring[slot][l] = 0;
                if (t->ring_count < t->rows) t->ring_count++;
                else t->ring_head = (t->ring_head + 1) % t->rows;
                t->total_lines++;
            }
            t->pend_len = 0;
            t->pending_space = 0;
            continue;
        }
        if (c == '\r') continue;
        if (c < 0x20 || c == 0x7f) c = ' ';
        else if (c >= 0x80) c = '?';
        if (c == ' ') {
            l1tv_push_word(t);
            if (t->pend_len || t->word_len) t->pending_space = 1;
        } else {
            if (t->word_len >= t->cols) l1tv_push_word(t);
            t->word[t->word_len++] = (char)c;
        }
    }
}

/* Finish the pending line (call at end of stream). */
static inline void l1tv_flush(l1tv_t *t) {
    if (!t || !t->cols || !t->rows) return;
    l1tv_push_word(t);
    unsigned l = t->pend_len;
    while (l && t->pend[l - 1] == ' ') l--;
    if (l) {
        unsigned slot = t->ring_head + t->ring_count;
        if (slot >= t->rows) slot -= t->rows;
        memcpy(t->ring[slot], t->pend, l);
        t->ring[slot][l] = 0;
        if (t->ring_count < t->rows) t->ring_count++;
        else t->ring_head = (t->ring_head + 1) % t->rows;
        t->total_lines++;
    }
    t->pend_len = 0;
    t->pending_space = 0;
}

/* Lines present in the ring (<= rows). */
static inline unsigned l1tv_line_count(const l1tv_t *t) {
    return t ? t->ring_count : 0;
}

/* Copy line `from_newest` (0 = newest/bottom) into out (NUL-terminated,
 * needs out_len >= 1). Returns the copied length, or 0 if out of range. */
static inline unsigned l1tv_get_line(const l1tv_t *t, unsigned from_newest,
                                     char *out, unsigned out_len) {
    if (!t || !out || !out_len || from_newest >= t->ring_count) return 0;
    unsigned idx = t->ring_count - 1 - from_newest;
    unsigned slot = t->ring_head + idx;
    if (slot >= t->rows) slot -= t->rows;
    unsigned n = (unsigned)strlen(t->ring[slot]);
    if (n > out_len - 1) n = out_len - 1;
    memcpy(out, t->ring[slot], n);
    out[n] = 0;
    return n;
}

#ifdef __cplusplus
}
#endif
#endif /* L1TVTEXT_H */