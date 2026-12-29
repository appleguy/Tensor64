/* Uses the existing synthetic native-weight oracle and big-endian Q6
 * producer. Reuse one matrix per shape while varying the actual trailers. */
#include "head.h"
#ifdef TB_PK_N64_CHECK
#define HEAD_LOG debugf
#else
#define HEAD_LOG printf
#endif

static _Alignas(16) struct {
    uint32_t lo[4];
    float logits[TB_PK_HEAD_MAX];
    uint32_t hi[4];
} head_buf;
static unsigned head_rows_checked, head_raw_checked, head_score_cases;

static void head_poison(void)
{
    memset(&head_buf, 0xa5, sizeof head_buf);
}

static unsigned head_guard(unsigned capacity)
{
    unsigned bad = 0;
    for (unsigned j = 0; j < 4; ++j)
        bad += head_buf.lo[j]!=0xa5a5a5a5u || head_buf.hi[j]!=0xa5a5a5a5u;
    for (unsigned j = capacity; j < TB_PK_HEAD_MAX; ++j)
        bad += bits(head_buf.logits[j]) != 0xa5a5a5a5u;
    return bad;
}

static void head_matrix(unsigned rows)
{
    current = (shape){"q6_head",rows,3,1,true};
    make_fixture(current);
    repack(current);
    reference(current);
}

/* Independent fold from integer native-order oracle, with signed
 * binary16, signed zero and tiny trailers. Force a large positive score
 * at local row 71 in each marked band, including the final row. */
static void head_weights(unsigned band, bool marked)
{
    for (unsigned row = 0; row < current.rows; ++row) {
        float y = 0.f;
        for (unsigned slab = 0; slab < 3; ++slab) {
            unsigned i = tile_rows(current)*slab + row/8;
            int32_t dot = oracle[i][0][row%8];
            unsigned pos = (row + slab*3 + band) % 12;
            uint16_t outer_bits = pos == 7 ? 0x8000 : signed_scales[pos];
            if (marked && row == 71)
                outer_bits = ((dot < 0) != (slab != 1)) ? 0xf400 : 0x7400;
            write_be(packed.q6[i].bytes+1664+2*(row%8), outer_bits);
            float da = slab == 1 ? 1.f/127.f : 1.f/-127.f;
            y += (float)dot * (da*half_reference(outer_bits));
        }
        expected[row] = y;
    }
}

static unsigned head_run(enum tb_pk_head_mode mode, unsigned width, bool last_only)
{
    struct tb_pk_head s = {0};
    struct tb_pk_pick pick = {UINT32_MAX,0};
    unsigned bad = 0, winner = UINT32_MAX;
    float peak = 0.f;
    head_poison();
    head_matrix(104);
    if (!tb_pk_prepare(&prepared,TB_PK_Q6_HALF,inputs[0],768) ||
        !tb_pk_head_begin(&s,&sp,&prepared,head_buf.logits,width,mode))
        return 1;
    for (unsigned b = 0; b < 308; ++b) {
        unsigned rows = b==307 ? 72 : 104;
        if (b==307)
            head_matrix(rows);
        head_weights(b, b==307 || (!last_only && (b==7 || b==8)));
        unsigned offset = s.next-s.first;
        audit_tiles = raw_errors = 0;
#ifdef TB_PK_N64_CHECK
        data_cache_hit_writeback(&packed,rows*630);
#endif
        if (!tb_pk_head_band(&s,b*104,packed.q6[0].bytes,rows*630,rows))
            return bad+1;
        bad += raw_errors + (audit_tiles != 3*rows/8);
        head_raw_checked += audit_tiles*8;
        for (unsigned j=0; j<rows; ++j) {
            bad += bits(head_buf.logits[offset+j]) != bits(expected[j]);
            if (winner == UINT32_MAX || expected[j] > peak) {
                winner = b*104+j;
                peak = expected[j];
            }
            ++head_rows_checked;
        }
        if (s.first == s.next)
            bad += s.index!=winner || s.word!=bits(peak);
        if (b==307)
            bad += s.first==s.next || pick.token!=UINT32_MAX;
#ifdef TB_PK_N64_CHECK
        if (!(b%16))
            sc64aux_poll();
#endif
    }
    if (!tb_pk_head_finish(&s,&pick))
        return bad+1;
    bad += s.active || sp.failed || sp.loaded || s.first!=32000 || s.next!=32000;
    bad += s.scans != (width==104 ? 308u : 39u);
    bad += winner != (last_only ? 31999u : 799u);
    bad += pick.token!=winner || bits(pick.score)!=bits(peak);
    bad += head_guard(width);
    bad += tb_pk_head_finish(&s,&pick);
    HEAD_LOG("HEAD,RUN,mode=%u,width=%u,last=%u,id=%u,word=%08x,scans=%u,bad=%u\n",
             (unsigned)mode,width,(unsigned)last_only,pick.token,(unsigned)bits(pick.score),
             s.scans,bad);
    return bad;
}

static unsigned head_vectors(void)
{
    unsigned bad = 0;
    /* Different lanes, then the same lane, then an equal later group.
     * Include a one-bit gap, a low-half borrow, signs and both zero orders. */
    static const uint32_t cases[][2] = {
        {0xbf810000,0xbf80ffff},{0x3f80ffff,0x3f810000},
        {0xff7fffff,0xff7ffffe},{0x7f7ffffe,0x7f7fffff},
        {0x80000000,0},{0,0x80000000},{0x80000001,0},{0,1},
        {0xbf800001,0xbf800000},{0x3f800000,0x3f800001}
    };
    static const unsigned counts[] = {8,72,104,384,800,832};
    for (unsigned t=0; t<sizeof cases/sizeof *cases; ++t) {
        for (unsigned j=0; j<sizeof counts/sizeof *counts; ++j) {
            struct tb_pk_head s = {0};
            unsigned n=counts[j], id=7;
            head_poison();
            if (!tb_pk_head_begin(&s,&sp,&prepared,head_buf.logits,832,TB_PK_HEAD_RSP))
                return bad+1;
            for (unsigned i=0; i<n; ++i) {
                uint32_t word = (i==7 || i==8 || i==15) ? cases[t][1] : cases[t][0];
                memcpy(head_buf.logits+i,&word,4);
            }
            if (t==4 || t==5)
                id=0;
            uint32_t want = cases[t][id==7];
            if (!tb_pk_head_test_scores(&s,n))
                return bad+1;
            bad += s.index!=id || s.word!=want;
            if (!tb_pk_head_test_scores(&s,n))
                return bad+1;
            bad += s.index!=id || s.word!=want;
            bad += !tb_pk_drain(&sp) || head_guard(n);
            ++head_score_cases;
        }
    }
    for (unsigned j=0; j<3; ++j) {
        struct tb_pk_head s = {0};
        uint32_t nonfinite[] = {0xff800000,0x7f800000,0x7fc00001};
        memset(head_buf.logits,0,sizeof head_buf.logits);
        memcpy(head_buf.logits+(j==0?0:j==1?416:831), nonfinite+j, 4);
        bad += !tb_pk_head_begin(&s,&sp,&prepared,head_buf.logits,832,TB_PK_HEAD_RSP);
        bad += tb_pk_head_test_scores(&s,832) || sp.failed || s.active;
        bad += !tb_pk_drain(&sp);
    }
    return bad;
}

static unsigned head_reject(void)
{
    unsigned bad = 0;
    struct tb_pk_head s = {0};
    struct tb_pk_pick pick = {123,-8.f};
    float *x = head_buf.logits;
    const void *w = packed.q6[0].bytes;
    bad += tb_pk_head_begin(&s,&sp,&prepared,x,833,TB_PK_HEAD_RSP);
    bad += tb_pk_head_begin(&s,&sp,&prepared,x+1,104,TB_PK_HEAD_RSP);
    prepared.format = TB_PK_Q6_FIXED;
    bad += tb_pk_head_begin(&s,&sp,&prepared,x,104,TB_PK_HEAD_RSP);
    prepared.format = TB_PK_Q6_HALF;
    for (unsigned i=0; i<5; ++i) {
        bad += !tb_pk_head_begin(&s,&sp,&prepared,x,104,TB_PK_HEAD_RSP);
        if (i==0) bad += tb_pk_head_band(&s,104,w,65520,104);
        if (i==1) bad += tb_pk_head_band(&s,0,w,65536,104);
        if (i==2) bad += tb_pk_head_band(&s,0,w,45360,72);
        if (i==3) bad += tb_pk_head_band(&s,0,(const uint8_t *)w+1,65520,104);
        bad += tb_pk_head_finish(&s,&pick) || s.active || sp.failed || !tb_pk_drain(&sp);
    }
#ifdef TB_PK_HOST_TEST
    for (unsigned fault=0; fault<2; ++fault) {
        struct tb_pk_sp broken = {0};
        memset(x,0,832*sizeof *x);
        bad += !tb_pk_head_begin(&s,&broken,&prepared,x,832,TB_PK_HEAD_RSP);
        for (unsigned i=0;i<38;++i)
            if (!tb_pk_head_test_scores(&s,832))
                return bad+1;
        s.next += 384; /* final projected window now pending */
        tb_pk_head_fail_return = fault==0;
        tb_pk_head_fail_drain = fault==1;
        bad += tb_pk_head_finish(&s,&pick) || s.active || !broken.failed;
        tb_pk_head_fail_return = tb_pk_head_fail_drain = false;
        bad += !tb_pk_drain(&broken) || !broken.failed;
        bad += tb_pk_head_begin(&s,&broken,&prepared,x,832,TB_PK_HEAD_RSP);
    }
#endif
    return bad + (pick.token!=123 || pick.score!=-8.f);
}

static unsigned check_head(void)
{
    unsigned bad = 0;
    for (unsigned last=0; last<2; ++last) {
        bad += head_run(TB_PK_HEAD_CPU,104,last);
        if (sp.failed) return bad+1;
        bad += head_run(TB_PK_HEAD_RSP,last ? 104 : 832,last);
        if (sp.failed) return bad+1;
    }
    bad += head_vectors();
    if (!sp.failed)
        bad += head_reject();
    bad += head_rows_checked != 128000 || head_raw_checked != 384000;
    HEAD_LOG("HEAD,END,rows=%u,raw=%u,directed=%u,bad=%u\n",head_rows_checked,
             head_raw_checked,head_score_cases,bad);
    return bad;
}
#undef HEAD_LOG
