/* Compile this translation unit instead of packed_kernels.c. The original
 * .388 projection build remains usable unmodified. Share its SP owner,
 * bounded waits, failure drain, and halted code loading primitives. */
#include "packed_kernels.c"
#include "attention.h"

_Static_assert(sizeof(struct tb_pk_kv) == 69648, "c128 layer lease");
_Static_assert(128 * 32767 * 127 < INT32_MAX, "QK and AV signed dot");
_Static_assert(0x800 + 16 * 96 <= 0xfc0 && 0xc00 + 8 * 96 <= 0xfc0, "SP results");

static _Alignas(16) int16_t att_operand[3 * 128];
static _Alignas(16) struct tb_att_result att_raw[16][3];
static float att_score[128];

static int32_t att_dot(unsigned h, unsigned i)
{
    const struct tb_att_result *r = &att_raw[i / 8][h];
    return 65536 * (int32_t)signed_half(r->hi[i % 8]) + r->lo[i % 8];
}

/* Positive scale per vector. Ignore the sign of a zero peak. Keep the
 * input domain away from denormal division or overflow on the VR4300. */
static bool att_scale(const float *x, float limit, float *scale)
{
    uint32_t peak = 0;
    for (unsigned i = 0; i < 64; ++i) {
        uint32_t u;
        memcpy(&u, x + i, sizeof u);
        u &= 0x7fffffff;
        if (u > 0x477fe000 || (u && u < 0x2b800000)) /* 65504, 2^-40 */
            return false;
        if (u > peak)
            peak = u;
    }
    float maximum;
    memcpy(&maximum, &peak, sizeof maximum);
    *scale = peak ? maximum / limit : 0.f;
    return true;
}

static int att_code(float x, float inv, int limit)
{
    const float u = x * inv;
    /* The FP32 predecessor of 0.5 plus 0.5 rounds to 1 before the cast. */
    if (__builtin_fabsf(u) < 0.5f)
        return 0;
    const int n = (int)(u + (u < 0.f ? -0.5f : 0.5f));
    return n < -limit ? -limit : n > limit ? limit : n;
}

bool tb_pk_kv_append(struct tb_pk_kv *kv, unsigned pos, const float *key, const float *value)
{
    if (!kv || !key || !value || pos >= 128 || (pos && kv->live != pos))
        return false;
    kv->live = 0;
    for (unsigned k = 0; k < 4; ++k, key += 64, value += 64) {
        float ks, vs;
        if (!att_scale(key, 127.f, &ks) || !att_scale(value, 127.f, &vs))
            return false;
        kv->ks[k][pos] = ks;
        kv->vs[k][pos] = vs;
        const float ki = ks ? 1.f / ks : 0.f, vi = vs ? 1.f / vs : 0.f;
        int8_t (*keys)[8] = kv->key[k][pos / 8];
        for (unsigned i = 0; i < 64; ++i) {
            keys[i][pos % 8] = att_code(key[i], ki, 127);
            kv->value[k][i / 8][pos][i % 8] = att_code(value[i], vi, 127);
        }
#ifndef TB_PK_HOST_TEST
        /* Flush just the touched K tile and eight V lines. Both padded
         * tails stay in this lease. Only live scores enter softmax. */
        data_cache_hit_writeback(keys, 512);
        for (unsigned i = 0; i < 8; ++i)
            data_cache_hit_writeback(kv->value[k][i][pos & ~1u], 16);
#endif
    }
    kv->live = pos + 1;
    return true;
}

#ifndef TB_PK_HOST_TEST
extern const uint8_t tb_pk_att_start[], tb_pk_att_end[];
enum { CODE_ATTENTION = CODE_Q8 + 1 };
#endif

#ifdef TB_PK_ATT_AUDIT
extern void tb_att_check(const struct tb_pk_kv *, unsigned, unsigned, bool,
                         const int16_t *, const struct tb_att_result (*)[3]);
#endif

/* One launch shares the K or V plane across three heads. K reads eight
 * positions per tile, V reads eight features per tile. Depth is in terms,
 * rounded up to eight only for V, where the extra weights are zero. */
static bool att_launch(const struct tb_pk_kv *kv, unsigned k, unsigned live, bool av)
{
    const unsigned blocks = (live + 7) / 8;
    const unsigned tiles = av ? 8 : blocks, depth = av ? blocks * 8 : 64;
    const unsigned stride = av ? 1024 : 512;
    const void *data = av ? (const void *)&kv->value[k] : (const void *)&kv->key[k];
#ifdef TB_PK_HOST_TEST
    const int8_t *src = data;
    for (unsigned b = 0; b < tiles; ++b, src += stride)
        for (unsigned h = 0; h < 3; ++h)
            for (unsigned lane = 0; lane < 8; ++lane) {
                int32_t y = 0;
                for (unsigned j = 0; j < depth; ++j)
                    y += src[8 * j + lane] * att_operand[h * depth + j];
                att_raw[b][h].lo[lane] = (uint16_t)y;
                att_raw[b][h].hi[lane] = (uint32_t)y >> 16;
            }
#else
    if (!wait_sp(DMA_MASK | SP_STATUS_HALTED, SP_STATUS_HALTED))
        return false;
    data_cache_hit_writeback(att_operand, 6 * depth);
    data_cache_hit_writeback_invalidate(att_raw, tiles * 96);
    SP_DMEM[CONFIG / 4] = PhysicalAddr(att_operand);
    SP_DMEM[CONFIG / 4 + 1] = PhysicalAddr(data);
    SP_DMEM[CONFIG / 4 + 2] = PhysicalAddr(att_raw);
    SP_DMEM[CONFIG / 4 + 3] = tiles;
    SP_DMEM[CONFIG / 4 + 4] = depth;
    SP_DMEM[CONFIG / 4 + 5] = stride;
    SP_DMEM[CONFIG / 4 + 6] = av ? 0xc00 : 0x200;
    SP_DMEM[CONFIG / 4 + 7] = av ? 0xc00 : 0x800;
    start_tile(0);
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    if (!wait_sp(done | DMA_MASK, done))
        return false;
    data_cache_hit_invalidate(att_raw, tiles * 96);
#endif
#ifdef TB_PK_ATT_AUDIT
    tb_att_check(kv, k, live, av, att_operand, att_raw);
#endif
    return true;
}

bool tb_pk_attend(struct tb_pk_sp *sp, const struct tb_pk_kv *kv, unsigned live,
                  const float *q, float *out, void (*softmax)(float *, int))
{
    if (!sp || sp->failed || !kv || !live || live > 128 || live > kv->live ||
        !q || !out || !softmax)
        return false;
#ifndef TB_PK_HOST_TEST
    if (sp->loaded != CODE_ATTENTION) {
        const size_t size = (uintptr_t)tb_pk_att_end - (uintptr_t)tb_pk_att_start;
        if (!size || size > 4096 || (size & 7) || ((uintptr_t)tb_pk_att_start & 7) ||
            !transfer(0x1000, tb_pk_att_start, size, false))
            goto fault;
        sp->loaded = CODE_ATTENTION;
    }
#endif
    const unsigned padded = (live + 7) & ~7u;
    for (unsigned k = 0; k < 4; ++k) {
        float qs[3], ws[3];
        for (unsigned h = 0; h < 3; ++h, q += 64) {
            if (!att_scale(q, 32767.f, &qs[h]))
                return false;
            const float inv = qs[h] ? 1.f / qs[h] : 0.f;
            for (unsigned j = 0; j < 64; ++j)
                att_operand[64 * h + j] = att_code(q[j], inv, 32767);
        }
        if (!att_launch(kv, k, live, false))
            goto fault;
        for (unsigned h = 0; h < 3; ++h) {
            const float scale = qs[h] * 0.125f;
            for (unsigned t = 0; t < live; ++t)
                att_score[t] = ((float)att_dot(h, t) * scale) * kv->ks[k][t];
            softmax(att_score, live);
            float peak = 0.f;
            for (unsigned t = 0; t < live; ++t) {
                /* Avoid FP32 underflow on the VR4300. Even at the maximum
                 * vs (65504/127), a probability below 2^-52 cannot round
                 * to a nonzero weight at the N1 minimum scale of 1e-12. */
                att_score[t] = att_score[t] < 0x1p-52f ? 0.f : att_score[t] * kv->vs[k][t];
                if (att_score[t] > peak)
                    peak = att_score[t];
            }
            ws[h] = peak / 32767.f;
            if (ws[h] < 1e-12f)
                ws[h] = 1e-12f;
            const float inv = 1.f / ws[h];
            int16_t *weight = att_operand + h * padded;
            for (unsigned t = 0; t < live; ++t)
                weight[t] = att_code(att_score[t], inv, 32767);
            for (unsigned t = live; t < padded; ++t)
                weight[t] = 0;
        }
        if (!att_launch(kv, k, live, true))
            goto fault;
        for (unsigned h = 0; h < 3; ++h, out += 64)
            for (unsigned j = 0; j < 64; ++j)
                out[j] = (float)att_dot(h, j) * ws[h];
    }
    return true;
fault:
    sp->failed = true;
    return false;
}
