/* Linked in the decoder's translation unit. Packed payloads are immutable
 * in the single checked landing until all projections and folds return. */
struct projection_stats {
    unsigned heads, scans, head_done, q4_down, q6_down, down_jobs, attn, attn_jobs, drains;
};
static struct projection_stats measured;
static _Alignas(64) float head_scores[TB_PK_HEAD_MAX];
static _Alignas(64) struct tb_pk_input projection_input[TILE];

void tbmr_sample(unsigned *p)
{
    const struct projection_stats *s=&measured;
    p[0]=s->heads; p[1]=s->scans; p[2]=s->head_done;
    p[3]=s->q4_down; p[4]=s->q6_down; p[5]=s->down_jobs;
    p[6]=s->attn; p[7]=s->attn_jobs; p[8]=s->drains;
}

static const void *fetch_projection(unsigned layer,enum v8_role role,unsigned expert_id,
                                    unsigned first,unsigned rows,unsigned cols,unsigned format)
{
    struct v8_band b;
    const void *p=NULL;
    if (v8_lookup(layer,role,expert_id,first,&b) || b.rows!=rows || b.cols!=cols ||
        b.format!=format || b.payload_in_sector || !b.valid_bytes ||
        b.padded_bytes!=((b.valid_bytes+511u)&~511u) || b.padded_bytes>65536 ||
        v8_read_band(packed_reader,packed_base,packed_size,&b,buffer,sizeof buffer,&p)) return NULL;
    return p;
}

static int output_head(const float *x)
{
    struct tb_pk_head state={0};
    struct tb_pk_pick pick;
    if (!tb_pk_prepare(projection_input,TB_PK_Q6_HALF,x,D) ||
        !tb_pk_head_begin(&state,&packed_sp,projection_input,head_scores,TB_PK_HEAD_MAX,TB_PK_HEAD_RSP))
        goto fault;
    for (unsigned first=0;first<TB_VOCAB;first+=104) {
        unsigned rows=first==31928 ? 72 : 104;
        const void *p=fetch_projection(0,V8_HEAD,0,first,rows,D,V8_Q6_HALF);
        if (!p || !tb_pk_head_band(&state,first,p,rows*630u,rows)) goto fault;
        ++measured.heads;
    }
    if (!tb_pk_head_finish(&state,&pick) || state.scans!=39 || pick.token>=TB_VOCAB)
        goto fault;
    ++measured.head_done;
    measured.scans+=state.scans;
    return (int)pick.token;
fault:
    tb_pk_drain(&packed_sp);
    return fail("packed output head");
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
