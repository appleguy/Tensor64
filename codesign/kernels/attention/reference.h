// Exact integer model of the one-launch attention kernel. Every operation is one the RSP does, with its rounding.
// Inputs are the matrix kernel's 32-bit sums; a true value is sum * 2^exponent.
#ifndef T64_ATTENTION_REFERENCE_H
#define T64_ATTENTION_REFERENCE_H
#include <math.h>
#include <stdint.h>
#include <string.h>
enum { ATT_MAX = 128, ATT_DIM = 64 };
#ifndef ATT_WIDE_KEY
#define ATT_WIDE_KEY 1       // 0: byte codes, half the memory and ten times the error
#endif
#ifndef ATT_WIDE_VALUE
#define ATT_WIDE_VALUE 1
#endif
struct att_plane {                       // one key/value head of one layer
    int16_t key[ATT_MAX][ATT_DIM], value[ATT_MAX][ATT_DIM];   // as the vector unit sees them: a byte code sits in the top byte
    int32_t key_scale[ATT_MAX];          // log2 units of a score, 24 fraction bits, for one key code
    int32_t value_scale[ATT_MAX];        // true value of one value code, 24 fraction bits
};
struct att_group { int16_t code[32]; int reciprocal, shift; };
struct att_head { struct att_group group[ATT_DIM / 32]; uint32_t sum; int value_shift; };

static inline int16_t att_clamp(int64_t x) { return x > 32767 ? 32767 : x < -32768 ? -32768 : (int16_t)x; }
static inline int16_t att_mulf(int a, int b) { return att_clamp((2ll * a * b + 0x8000) >> 16); }
static inline int att_bits(const int32_t *x, int n) {
    uint32_t all = 0; for (int i = 0; i < n; ++i) all |= (uint32_t)(x[i] ^ (x[i] >> 31));
    int b = 0; while (all >> b) ++b; return b;
}
// 14-bit block: m = x * 2^k >> 16. k never passes `most`.
static inline int att_block(int16_t *m, const int32_t *x, int n, int most) {
    int k = 30 - att_bits(x, n); if (k > 14) k = 14; if (k > most) k = most; if (k < 0) k = 0;
    for (int i = 0; i < n; ++i) m[i] = att_clamp(((int64_t)x[i] << k) >> 16);
    return k;
}
static inline void att_table(int16_t *a, int16_t *b, int pos, float base) {   // rotation, adjacent pairs
    for (int j = 0; j < ATT_DIM / 2; ++j) {
        double w = pos * pow(base, -2.0 * j / ATT_DIM);
        int c = (int)lrint(32768 * cos(w)), s = (int)lrint(32768 * sin(w));
        a[2*j] = att_clamp(c); a[2*j+1] = att_clamp(s); b[2*j] = att_clamp(-s); b[2*j+1] = att_clamp(c);
    }
}
static inline void att_rotate(int16_t *m, const int16_t *a, const int16_t *b) {
    for (int j = 0; j < ATT_DIM; j += 2) {
        int x = m[j], y = m[j+1];
        for (int i = 0; i < 2; ++i) m[j+i] = att_clamp((2ll * x * a[j+i] + 0x8000 + 2ll * y * b[j+i]) >> 16);
    }
}
static inline int att_peak(const int16_t *m, int n) { int p = 0; for (int i = 0; i < n; ++i) { int a = m[i] < 0 ? -m[i] : m[i]; if (a > 32767) a = 32767; if (a > p) p = a; } return p; }
// Codes filling +-127, in the top byte. A true value is code * peak / 127 * 2^(16-k+exponent).
static inline int att_codes(int16_t *out, const int16_t *m, int wide) {
    int p = att_peak(m, ATT_DIM); int r = p ? (127 << 20) / p : 0; if (r > 32767) r = 32767;
    for (int i = 0; i < ATT_DIM; ++i) { int c = att_clamp((int64_t)att_mulf(m[i], r) * 8 + (wide ? 0 : 128)); out[i] = (int16_t)(wide ? c : c & ~255); }
    return p;
}
static inline int32_t att_scale(int p, int mant, int shift) {  // p * mant * 2^shift
    int64_t x = (int64_t)p * mant; x = shift >= 0 ? (shift > 31 ? INT32_MAX : x << shift) : (shift < -31 ? 0 : x >> -shift);
    return x > INT32_MAX ? INT32_MAX : (int32_t)x;
}
static inline void att_append(struct att_plane *pl, int pos, const int32_t *k, int ke, const int32_t *v, int ve,
                              const int16_t *a, const int16_t *b) {
    int16_t m[ATT_DIM];
    int s = att_block(m, k, ATT_DIM, 14); att_rotate(m, a, b);
    // log2(e) / sqrt(dim) / 127 = mantissa * 2^-24, value 1 / 127 = mantissa * 2^-21
    const int km = (int)lrint(1.4426950408889634 / sqrt((double)ATT_DIM) / 127 * 16777216), vm = (int)lrint(1.0 / 127 * 2097152);
    pl->key_scale[pos] = att_scale(att_codes(pl->key[pos], m, ATT_WIDE_KEY), km, 16 - s + ke);
    s = att_block(m, v, ATT_DIM, 14);
    pl->value_scale[pos] = att_scale(att_codes(pl->value[pos], m, ATT_WIDE_VALUE), vm, 16 - s + ve + 3);
}
static inline int16_t att_exp(int u) {       // 2^(-16 u), u and the result with 15 fraction bits
    int t = att_clamp(7766 - att_mulf(u, 1381));
    t = att_clamp(22705 - att_mulf(u, t));
    int g = att_clamp(32767 - att_mulf(u, t));
    for (int i = 0; i < 4; ++i) g = att_mulf(g, g);
    return (int16_t)g;
}
static inline int32_t att_clamp32(int64_t x) { return x > INT32_MAX ? INT32_MAX : x < INT32_MIN ? INT32_MIN : (int32_t)x; }
// Stage 1. Block and rotate one query head. Returns `up`, the left shift of its dots.
static inline int att_prepare(int16_t *m, const int32_t *q, int qe, const int16_t *a, const int16_t *b) {
    int k = att_block(m, q, ATT_DIM, 31 + qe); att_rotate(m, a, b);
    int up = 31 - k + qe; return up > 14 ? 14 : up < 0 ? 0 : up;
}
// Stage 2. Scores in log2 units with 16 fraction bits. One query, `count` cached positions.
static inline void att_score(int32_t *s, const int16_t (*key)[ATT_DIM], const int32_t *scale, int count, const int16_t *m, int up) {
    for (int n = 0; n < count; ++n) {
        int64_t d = 0x8000; for (int i = 0; i < ATT_DIM; ++i) d += 2ll * key[n][i] * m[i];
        s[n] = att_clamp32(((int64_t)att_clamp32((d >> 16) << up) * scale[n]) >> 16);
    }
}
// Stage 3. Value weights and the sum the CPU divides by. Returns the shift of the value scales.
static inline int att_weights(int16_t *w, uint32_t *sum, const int32_t *s, const int32_t *value_scale, int count) {
    int32_t high = INT32_MIN; for (int n = 0; n < count; ++n) if (s[n] > high) high = s[n];
    int vs = 31 - att_bits(value_scale, count); if (vs > 14) vs = 14;
    *sum = 0;
    for (int n = 0; n < count; ++n) {
        int p = att_exp(att_clamp((((int64_t)high - s[n]) * 2048) >> 16)); *sum += p;
        w[n] = att_mulf(p, att_clamp(((int64_t)value_scale[n] << vs) >> 16));
    }
    return vs;
}
// Stage 4. Weighted values, upper 32 of 48 bits. Stage 5 turns them into the output matrix's input codes.
static inline void att_values(int32_t *o, const int16_t (*value)[ATT_DIM], const int16_t *w, int count) {
    for (int i = 0; i < ATT_DIM; ++i) { int64_t d = 0x8000; for (int n = 0; n < count; ++n) d += 2ll * value[n][i] * w[n]; o[i] = (int32_t)(d >> 16); }
}
static inline void att_output(struct att_group *x, const int32_t *o) {
    int16_t c[32]; x->shift = att_block(c, o, 32, 14);
    int peak = att_peak(c, 32); x->reciprocal = peak ? (2047 << 15) / peak : 0; if (x->reciprocal > 32767) x->reciprocal = 32767;
    for (int i = 0; i < 32; ++i) x->code[i] = att_mulf(c[i], x->reciprocal);   // +-2047, as the matrix kernel takes
}
static inline void att_query(const struct att_plane *pl, int count, const int32_t *q, int qe, const int16_t *a,
                             const int16_t *b, struct att_head *out) {
    int16_t m[ATT_DIM], w[ATT_MAX]; int32_t s[ATT_MAX], o[ATT_DIM];
    int up = att_prepare(m, q, qe, a, b);
    att_score(s, pl->key, pl->key_scale, count, m, up);
    out->value_shift = att_weights(w, &out->sum, s, pl->value_scale, count);
    att_values(o, pl->value, w, count);
    for (int g = 0; g < ATT_DIM / 32; ++g) att_output(&out->group[g], o + 32 * g);
}
// CPU side: the scale of one group of output codes.
static inline float att_alpha(const struct att_head *h, int g) {   // value = code * alpha
    const struct att_group *x = &h->group[g];
    return h->sum && x->reciprocal ? ldexpf(1.0f / ((float)x->reciprocal * h->sum), 15 + (16 - x->shift) + 7 + 15 + (16 - h->value_shift) - 24) : 0;
}
#endif
