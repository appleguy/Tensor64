/* Bare-SP extension. Keep the low signed strip intact and upload the
 * selector once per RSP pass. No file, PI, runtime or model dependency. */
#ifdef TB_PK_HEAD_WITH_SOFTMAX
#include "softmax.c"
#else
#include "packed_kernels.c"
#endif
#include "head.h"

_Static_assert(307*104+72 == TB_PK_HEAD_ROWS, "V8 vocabulary");
_Static_assert(TB_PK_HEAD_MAX*4 == 0xd00 && TB_PK_HEAD_ROWS < 32767, "SP window");
_Static_assert(sizeof(float)==4 && FLT_MANT_DIG==24, "binary32");

enum { HEAD_PC = 0x800, HEAD_OK = 0x6801, HEAD_NONFINITE = 0x6802 };
#ifndef TB_PK_HOST_TEST
#ifndef TB_PK_ENABLE_STRIP
#error Build the current signed Q6 strip with TB_PK_ENABLE_STRIP
#endif
extern const uint8_t tb_pk_head_start[], tb_pk_head_end[];
#elif defined(TB_PK_HEAD_AUDIT)
bool tb_pk_head_fail_return, tb_pk_head_fail_drain;
#endif

static bool head_fail(struct tb_pk_head *s)
{
    if (s)
        s->active = false;
    return false;
}

static bool head_fault(struct tb_pk_head *s)
{
    s->sp->failed = true;
    return head_fail(s);
}

static bool head_input(const struct tb_pk_input *x)
{
    return x && !((uintptr_t)x & 15) && x->format == TB_PK_Q6_HALF &&
           x->cols == 768 && !x->fixed[0] && !x->fixed[1] && !x->fixed[2];
}

bool tb_pk_head_begin(struct tb_pk_head *s, struct tb_pk_sp *sp,
                      const struct tb_pk_input *input, float *scores,
                      unsigned capacity, enum tb_pk_head_mode mode)
{
    if (!s || s->active || !sp || sp->failed || !head_input(input) ||
        !scores || ((uintptr_t)scores & 15) || !capacity ||
        capacity > TB_PK_HEAD_MAX || capacity % TB_PK_HEAD_BAND ||
        (mode != TB_PK_HEAD_RSP && mode != TB_PK_HEAD_CPU))
        return false;
    *s = (struct tb_pk_head){.sp=sp, .input=input, .scores=scores, .capacity=capacity,
                             .index=UINT32_MAX, .mode=mode};
#ifndef TB_PK_HOST_TEST
    if (mode == TB_PK_HEAD_RSP) {
        size_t low = (uintptr_t)tb_pk_strip_end - (uintptr_t)tb_pk_strip_start;
        size_t high = (uintptr_t)tb_pk_head_end - (uintptr_t)tb_pk_head_start;
        if (!low || low > HEAD_PC || !high || high > 4096-HEAD_PC ||
            (high & 7) || ((uintptr_t)tb_pk_head_start & 7))
            return false;
        /* The only resident we have proved to survive this upper lease is
         * the strip. Never leave a stale tag for any other SP client. */
        if (sp->loaded != CODE_STRIP)
            sp->loaded = 0;
        if (!transfer(0x1000+HEAD_PC, tb_pk_head_start, high, false))
            return head_fault(s);
    }
#endif
    s->active = true;
    return true;
}

static bool head_finite(uint32_t word)
{
    return (word & 0x7fffffffu) < 0x7f800000u;
}

#ifdef TB_PK_HOST_TEST
/* Signed monotone key independent of the CPU floating comparison. */
static int32_t head_key(uint32_t word)
{
    int32_t mag = (int32_t)(word & 0x7fffffffu);
    return word >> 31 ? -mag : mag;
}

static unsigned head_model(struct tb_pk_head *s, unsigned *index, uint32_t *word)
{
    int32_t keys[8];
    unsigned ids[8];
    for (unsigned lane = 0; lane < 8; ++lane) {
        keys[lane] = INT32_MIN;
        ids[lane] = UINT32_MAX;
        for (unsigned i = s->first+lane; i < s->next; i += 8) {
            uint32_t raw;
            memcpy(&raw, s->scores+(i-s->first), 4);
            if (!head_finite(raw))
                return HEAD_NONFINITE;
            if (head_key(raw) > keys[lane]) {
                keys[lane] = head_key(raw);
                ids[lane] = i;
            }
        }
    }
    int32_t best = s->first ? head_key(s->word) : INT32_MIN;
    *index = s->index;
    *word = s->word;
    for (unsigned lane = 0; lane < 8; ++lane) {
        if (keys[lane] > best || (keys[lane] == best && ids[lane] < *index)) {
            *index = ids[lane];
            best = keys[lane];
            memcpy(word, s->scores+(*index-s->first), 4);
        }
    }
#ifdef TB_PK_HEAD_AUDIT
    if (tb_pk_head_fail_return)
        return 0;
#endif
    return HEAD_OK;
}
#endif

static bool head_rsp(struct tb_pk_head *s)
{
    unsigned id, status;
    uint32_t word;
#ifdef TB_PK_HOST_TEST
    status = head_model(s, &id, &word);
#else
    const unsigned bytes = 4*(s->next-s->first);
    data_cache_hit_writeback(s->scores, bytes);
    if (!transfer(0, s->scores, bytes, false))
        return head_fault(s);
    SP_DMEM[CONFIG/4] = bytes;
    SP_DMEM[CONFIG/4+1] = s->first;
    SP_DMEM[CONFIG/4+2] = s->index;
    SP_DMEM[CONFIG/4+3] = s->word;
    start_tile(HEAD_PC);
    const unsigned done = SP_STATUS_HALTED | SP_STATUS_BROKE;
    if (!wait_sp(done | DMA_MASK, done))
        return head_fault(s);
    status = SP_DMEM[CONFIG/4];
    id = SP_DMEM[CONFIG/4+2];
    word = SP_DMEM[CONFIG/4+3];
#endif
    if (status == HEAD_NONFINITE)
        return head_fail(s);
    if (status != HEAD_OK || !head_finite(word) || id >= s->next ||
        (id < s->first && (id != s->index || word != s->word)))
        return head_fault(s);
    s->index = id;
    s->word = word;
    return true;
}

static bool head_scan(struct tb_pk_head *s)
{
    if (s->mode == TB_PK_HEAD_RSP) {
        if (!head_rsp(s))
            return false;
    } else {
        float maximum;
        memcpy(&maximum, &s->word, 4);
        for (unsigned i = s->first; i < s->next; ++i) {
            uint32_t raw;
            memcpy(&raw, s->scores+(i-s->first), 4);
            if (!head_finite(raw))
                return head_fail(s);
            if (s->index == UINT32_MAX || s->scores[i-s->first] > maximum) {
                s->index = i;
                s->word = raw;
                maximum = s->scores[i-s->first];
            }
        }
    }
    ++s->scans;
    s->first = s->next;
    return true;
}

bool tb_pk_head_band(struct tb_pk_head *s, unsigned first,
                     const void *packet, size_t bytes, unsigned rows)
{
    if (!s || !s->active || s->sp->failed || !head_input(s->input) ||
        !packet || ((uintptr_t)packet & 15) || first != s->next ||
        first >= TB_PK_HEAD_ROWS || rows != (first == 31928 ? 72u : 104u) ||
        bytes != rows*630u || s->next-s->first > s->capacity-rows)
        return head_fail(s);
    float *dst = s->scores+(s->next-s->first);
#ifdef TB_PK_HOST_TEST
    /* The base host fixture models the same signed tiles and folds. */
    bool ok = tb_pk_project(s->sp, s->input, packet, bytes, rows, dst);
#else
    bool ok = tb_pk_project_q6_strip(s->sp, s->input, packet, bytes, rows, dst);
#endif
    if (!ok || s->sp->failed)
        return head_fail(s);
    s->next += rows;
    return s->next-s->first < s->capacity || head_scan(s);
}

bool tb_pk_head_finish(struct tb_pk_head *s, struct tb_pk_pick *pick)
{
    if (!s || !s->active || s->sp->failed || !pick || s->next != TB_PK_HEAD_ROWS)
        return head_fail(s);
    if (s->first < s->next && !head_scan(s))
        return false;
    s->active = false;
#if defined(TB_PK_HOST_TEST) && defined(TB_PK_HEAD_AUDIT)
    if (tb_pk_head_fail_drain)
        return head_fault(s);
#endif
    if (!tb_pk_drain(s->sp))
        return head_fault(s);
    pick->token = s->index;
    memcpy(&pick->score, &s->word, 4);
    return true;
}

#ifdef TB_PK_HEAD_AUDIT
bool tb_pk_head_test_scores(struct tb_pk_head *s, unsigned count)
{
    if (!s || !s->active || s->sp->failed || !count || (count & 7) ||
        count > s->capacity || s->first != s->next || count > TB_PK_HEAD_ROWS-s->next)
        return head_fail(s);
    s->next += count;
    return head_scan(s);
}
#endif
