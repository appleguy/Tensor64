enum { LIVE=24, POS=LIVE-1 };
static _Alignas(16) float weights[EXPERTS], saved[EXPERTS];
static _Alignas(16) float all_scores[HEADS*TB_CONTEXT], prior_scores[HEADS*TB_CONTEXT];
static _Alignas(16) float input_q[D], input_k[KV], input_v[KV], expected[D], x0[D];

OP dots(void)
{
    struct token_state *s=&tile[0];
    /* DOTS */
}
static void reset_pick(void) { memcpy(weights,saved,sizeof weights); }
OP top4(void)
{
    struct token_state *s=&tile[0];
    /* PICK */
}
OP route_full(void) { route(&tile[0]); }
static void reset_rope(void)
{
    memcpy(tile[0].attn.q,input_q,sizeof input_q);
    memcpy(tile[0].attn.k,input_k,sizeof input_k);
    memcpy(tile[0].attn.v,input_v,sizeof input_v);
    for (int h=0;h<KV_HEADS;++h) {
        memset(keys[0][h][POS],0,sizeof keys[0][h][POS]);
        memset(values[0][h][POS],0,sizeof values[0][h][POS]);
    }
}
OP rope_append(void) { append_attention(0,0,1); }
OP qk(void)
{
    for (int h=0;h<KV_HEADS;++h)
        tb_v6_grouped_qk(tile[0].attn.q+h*3*DIM,keys[0][h][0],LIVE,TB_CONTEXT,
                         all_scores+h*3*TB_CONTEXT);
}
static void reset_softmax(void) { memcpy(all_scores,prior_scores,sizeof all_scores); }
OP probabilities(void)
{
    for (int h=0;h<KV_HEADS;++h)
        tb_v6_grouped_softmax(all_scores+h*3*TB_CONTEXT,TB_CONTEXT,LIVE);
}
OP av(void)
{
    for (int h=0;h<KV_HEADS;++h)
        tb_v6_grouped_av(values[0][h][0],LIVE,TB_CONTEXT,
                         tile[0].attn.attended+h*3*DIM,all_scores+h*3*TB_CONTEXT);
}
OP grouped(void)
{
    tb_v6_grouped(tile[0].attn.q,&keys[0][0][0][0],&values[0][0][0][0],
                  TB_CONTEXT,LIVE,tile[0].attn.attended,scores);
}
static void reset_add(void) { memcpy(tile[0].residual,x0,sizeof x0); }
OP oadd(void)
{
    for (int j=0;j<D;++j) tile[0].residual[j]+=tile[0].attn.q[j];
}
static void suite(void)
{
    struct token_state *s=&tile[0];
    for (int i=0;i<D;++i) s->x[i]=x0[i]=fixture(i);
    for (int e=0;e<EXPERTS;++e)
        for (int i=0;i<D;++i) put(e*D+i,fixture(31*e+5*i)*0.03125f);
    RUN("dots",NULL,dots,weights);
    memcpy(saved,weights,sizeof weights);
    for (int e=0;e<EXPERTS;++e) {
        float y=0;
        for (int i=0;i<D;++i) y+=fixture(i)*(fixture(31*e+5*i)*0.03125f);
        bad+=y!=weights[e];
    }
    RUN("top4",reset_pick,top4,s->ffn.prob);
    float prob[SELECTED], total=0;
    int ids[SELECTED];
    memcpy(prob,s->ffn.prob,sizeof prob);
    memcpy(ids,s->ffn.ids,sizeof ids);
    for (int r=0;r<SELECTED;++r) {
        total+=prob[r];
        bad+=ids[r]<0 || ids[r]>=EXPERTS || !(prob[r]>0);
        for (int prev=0;prev<r;++prev) bad+=ids[prev]==ids[r] || prob[prev]<prob[r];
    }
    bad+=fabsf(total-1)>1e-5f;
    RUN("route",NULL,route_full,s->ffn.prob);
    bad+=memcmp(prob,s->ffn.prob,sizeof prob)!=0 || memcmp(ids,s->ffn.ids,sizeof ids)!=0;
    position=POS;
    for (int j=0;j<DIM/2;++j) frequency[j]=powf(10000.0f,-2.0f*j/DIM);
    for (int j=0;j<D;++j) input_q[j]=fixture(7*j+3);
    for (int j=0;j<KV;++j) {
        input_k[j]=fixture(11*j+5);
        input_v[j]=fixture(13*j+9);
    }
    for (int h=0;h<KV_HEADS;++h)
        for (int p=0;p<POS;++p)
            for (int j=0;j<DIM;++j) {
                keys[0][h][p][j]=to_half(fixture(h*19+p*173+j*7));
                values[0][h][p][j]=to_half(fixture(h*23+p*109+j*13));
            }
    RUN("rope_append",reset_rope,rope_append,s->attn.q);
    for (int j=0;j<KV;++j) {
        bad+=keys[0][j/DIM][POS][j%DIM]!=to_half(s->attn.k[j]);
        bad+=values[0][j/DIM][POS][j%DIM]!=to_half(input_v[j]);
    }
    tb_v6_scalar(s->attn.q,&keys[0][0][0][0],&values[0][0][0][0],
                 TB_CONTEXT,LIVE,expected,scores);
    RUN("qk",NULL,qk,all_scores);
    memcpy(prior_scores,all_scores,sizeof prior_scores);
    RUN("softmax",reset_softmax,probabilities,all_scores);
    RUN("av",NULL,av,s->attn.attended);
    bad+=memcmp(s->attn.attended,expected,sizeof expected)!=0;
    RUN("grouped",NULL,grouped,s->attn.attended);
    bad+=memcmp(s->attn.attended,expected,sizeof expected)!=0;
    RUN("oadd",reset_add,oadd,s->residual);
    for (int j=0;j<D;++j) bad+=s->residual[j]!=x0[j]+s->attn.q[j];
}
