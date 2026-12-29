/* Standalone matched CPU and integer oracle. No cached tensor or model files. */
#include "attention.h"

static struct tb_pk_kv history;
static uint16_t half_k[4 * 128 * 64], half_v[4 * 128 * 64];
static int8_t ref_k[4][128][64], ref_v[4][128][64];
static float query[768], cpu_out[768], cpu_scores[3 * 128], quant_out[768];
static struct { uint32_t lo; float y[768]; uint32_t hi; } att_output;
static int16_t ref_query[12][64], ref_prob[12][128];
static int32_t ref_dots[12][128], ref_sums[12][64];
static unsigned att_errors, calls, reductions, dots_checked, sums_checked;

static float att_sample(unsigned seed)
{
    seed ^= seed >> 16;
    seed *= 0x7feb352du;
    seed ^= seed >> 15;
    return ((int)(seed % 20001u) - 10000) / 5000.f;
}

static float ref_factor(const float *v, int count, float full)
{
    float m = 0;
    for (int i = 0; i < count; ++i)
        m = fmaxf(m, fabsf(v[i]));
    return m / full;
}

static int ref_round(float x, float factor)
{
    return factor == 0.f ? 0 : (int)roundf(x * (1.f / factor));
}

static void append_fixture(unsigned t, unsigned edge)
{
    float keys[256], values[256];
    for (unsigned i = 0; i < 256; ++i) {
        const unsigned h = i / 64, j = i % 64;
        keys[i] = att_sample(1 + t * 256 + i);
        values[i] = att_sample(65537 + t * 256 + i);
        if (edge) {
            if (h == 0) keys[i] = values[i] = 1.f;
            if (h == 1) keys[i] = values[i] = -1.f;
            if (h == 2) keys[i] = values[i] = j & 1 ? 0.f : -0.f;
            if (h == 3 && j == 0) keys[i] = t & 1 ? 5.f : -5.f;
        }
        half_k[(h * 128 + t) * 64 + j] = to_half(keys[i]);
        half_v[(h * 128 + t) * 64 + j] = to_half(values[i]);
    }
    att_errors += !tb_pk_kv_append(&history, t, keys, values);
    for (unsigned h = 0; h < 4; ++h) {
        float ks = ref_factor(keys + 64 * h, 64, 127.f);
        float vs = ref_factor(values + 64 * h, 64, 127.f);
        att_errors += history.ks[h][t] != ks || history.vs[h][t] != vs;
        for (unsigned j = 0; j < 64; ++j) {
            ref_k[h][t][j] = ref_round(keys[64 * h + j], ks);
            ref_v[h][t][j] = ref_round(values[64 * h + j], vs);
            att_errors += history.key[h][t / 8][j][t % 8] != ref_k[h][t][j];
            att_errors += history.value[h][j / 8][t][j % 8] != ref_v[h][t][j];
        }
    }
}

/* The integer control is position-major. It uses neither the SP cache
 * layout nor any packed raw return. Cache scales were checked at append. */
static void quantized_reference(unsigned n)
{
    float w[128];
    for (unsigned h = 0; h < 12; ++h) {
        const unsigned k = h / 3;
        float qs = ref_factor(query + 64 * h, 64, 32767.f);
        for (unsigned j = 0; j < 64; ++j)
            ref_query[h][j] = ref_round(query[64 * h + j], qs);
        for (unsigned t = 0; t < n; ++t) {
            int32_t dot = 0;
            for (unsigned i = 0; i < 64; ++i)
                dot += ref_query[h][i] * ref_k[k][t][i];
            ref_dots[h][t] = dot;
            w[t] = (float)dot * (qs * 0.125f) * history.ks[k][t];
        }
        softmax(w, n);
        for (unsigned t = 0; t < n; ++t)
            w[t] *= history.vs[k][t];
        float ws = fmaxf(1e-12f, ref_factor(w, n, 32767.f));
        for (unsigned t = 0; t < n; ++t)
            ref_prob[h][t] = ref_round(w[t], ws);
        for (unsigned j = 0; j < 64; ++j) {
            int32_t total = 0;
            for (unsigned t = 0; t < n; ++t)
                total += ref_prob[h][t] * ref_v[k][t][j];
            ref_sums[h][j] = total;
            quant_out[64 * h + j] = (float)total * ws;
        }
    }
}

void tb_att_check(const struct tb_pk_kv *cache, unsigned k, unsigned n, bool av,
                  const int16_t *operand, const struct tb_att_result (*rows)[3])
{
    att_errors += cache != &history || calls % 8 != 2 * k + av;
    ++calls;
    unsigned depth = av ? ((n + 7) & ~7u) : 64;
    for (unsigned lane = 0; lane < 3; ++lane) {
        unsigned h = 3 * k + lane;
        for (unsigned i = 0; i < depth; ++i)
            att_errors += operand[lane * depth + i] !=
                          (av ? (i < n ? ref_prob[h][i] : 0) : ref_query[h][i]);
        for (unsigned i = 0; i < (av ? 64 : n); ++i) {
            const struct tb_att_result *r = &rows[i / 8][lane];
            uint32_t observed = (uint32_t)r->hi[i % 8] << 16 | r->lo[i % 8];
            att_errors += observed != (uint32_t)(av ? ref_sums[h][i] : ref_dots[h][i]);
            if (av) ++sums_checked; else ++dots_checked;
        }
    }
}

static void counted_softmax(float *score, int live)
{
    ++reductions;
    softmax(score, live);
}

#ifdef TB_PK_N64_CHECK
#define ATT_LOG debugf
#else
#define ATT_LOG printf
#endif

static unsigned check_attention(void)
{
    unsigned cases = 0;
    float peak = 0;
    att_errors += tb_pk_kv_append(&history, 1, query, query);
    att_errors += tb_pk_kv_append(&history, 128, query, query);
    att_errors += tb_pk_attend(&sp, &history, 0, query, cpu_out, softmax);
    att_errors += tb_pk_attend(&sp, &history, 129, query, cpu_out, softmax);
    /* Unit scale distinguishes exact ties from their FP32 predecessors. */
    float ties[256] = {127.f, 0x1.fffffep-2f, -0x1.fffffep-2f, 0.5f, -0.5f};
    att_errors += !tb_pk_kv_append(&history, 0, ties, ties);
    for (unsigned j = 0; j < 5; ++j) {
        att_errors += history.key[0][0][j][0] != (int)roundf(ties[j]);
        att_errors += history.value[0][0][0][j] != (int)roundf(ties[j]);
    }
    ties[0] = 65536.f;
    att_errors += tb_pk_kv_append(&history, 0, ties, ties) || history.live != 0;
    for (unsigned edge = 0; edge < 2; ++edge) {
        for (unsigned n = 1; n <= 128; ++n) {
            append_fixture(n - 1, edge);
            att_errors += tb_pk_attend(&sp, &history, n + 1, query, cpu_out, softmax);
#ifdef TB_PK_N64_CHECK
            if (n != 1 && n != 4 && n != 7 && n != 8 && n != 9 && n != 16 && n != 17 &&
                n != 32 && n != 34 && n != 63 && n != 64 && n != 65 &&
                n != 96 && n != 127 && n != 128)
                continue;
#endif
            for (unsigned i = 0; i < 768; ++i)
                query[i] = edge && i < 576 ? (i < 384 ? 1.f : -0.f) : att_sample(131071 + 768 * n + i);
            if (edge && n == 17)
                query[576] = 40.f; /* Tiny nonzero probabilities below the W15 threshold. */
            tb_v6_grouped(query, half_k, half_v, 128, n, cpu_out, cpu_scores);
            quantized_reference(n);
            att_output.lo = att_output.hi = poison_word;
            if (!tb_pk_attend(&sp, &history, n, query, att_output.y, counted_softmax))
                return att_errors + 1;
            ++cases;
            att_errors += calls != 8 * cases || reductions != 12 * cases;
            att_errors += att_output.lo != poison_word || att_output.hi != poison_word;
#ifndef TB_PK_N64_CHECK
            double squared = 0, energy = 0, absolute = 0;
#endif
            float maximum = 0;
            for (unsigned i = 0; i < 768; ++i) {
                const float y = att_output.y[i], difference = fabsf(y - cpu_out[i]);
                att_errors += !isfinite(y) || bits(y) != bits(quant_out[i]);
                maximum = fmaxf(maximum, difference);
#ifndef TB_PK_N64_CHECK
                absolute += difference;
                squared += (double)difference * difference;
                energy += (double)cpu_out[i] * cpu_out[i];
#endif
            }
            peak = fmaxf(peak, maximum);
#ifndef TB_PK_N64_CHECK
            ATT_LOG("ATTCMP,%u,%u,%.10g,%.10g,%.10g,%.10g\n", edge, n, absolute, squared,
                    energy, (double)maximum);
#else
            if (n == 128)
                ATT_LOG("ATT,edge=%u,n=%u,maxbits=%08x\n", edge, n, (unsigned)bits(maximum));
            sc64aux_poll();
#endif
        }
    }
    ATT_LOG("ATT,END,cases=%u,dispatch=%u,softmax=%u,qk=%u,av=%u,peak=%08x,bad=%u\n",
            cases, calls, reductions, dots_checked, sums_checked, (unsigned)bits(peak), att_errors);
    return att_errors;
}
#undef ATT_LOG
