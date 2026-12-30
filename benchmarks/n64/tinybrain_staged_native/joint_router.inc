/* b18. The last prefill layer routes only position 22. The reader owns
 * buffer until all exact rescoring and route publication have finished. */
struct jrt_row jrt_rows[12];
const volatile unsigned jrt_mode = JRT_MODE;
extern unsigned jrt_now(void);
extern void jrt_fault(void) __attribute__((noreturn));
extern bool jrt_idle(void);

static bool jrt_rescore(struct token_state *s, struct jrt_space *w, uint32_t peak)
{
    int ids[4];
    float y[4];
    unsigned used=0;
    for (int r=0; r<4; ++r) {
        int best=-1;
        for (int e=0; e<24; ++e) {
            if (!isfinite(w->scores[e])) return false;
            if (!(used & (1u<<e)) && (best<0 || w->scores[e]>w->scores[best])) best=e;
        }
        ids[r]=best;
        used|=1u<<best;
    }
    for (int r=0; r<4; r+=2) {
        const uint8_t *a=buffer+ids[r]*D*4, *b=buffer+ids[r+1]*D*4;
        float p=0, q=0;
        for (int i=0; i<D; ++i) {
            float x=s->x[i];
            p+=x*route_weight_le(a+i*4);
            q+=x*route_weight_le(b+i*4);
        }
        if (!isfinite(p) || !isfinite(q)) return false;
        y[r]=p; y[r+1]=q;
    }
    for (int i=1; i<4; ++i) {
        int id=ids[i], j=i;
        float value=y[i];
        while (j && (value>y[j-1] || (value==y[j-1] && id<ids[j-1]))) {
            ids[j]=ids[j-1]; y[j]=y[j-1]; --j;
        }
        ids[j]=id; y[j]=value;
    }
    if (!tb_rt_confident(w->bounds,w->scores,ids,y[3],peak)) return false;
    for (int r=0; r<4; ++r) {
        s->ffn.ids[r]=ids[r];
        s->ffn.prob[r]=y[r];
    }
    softmax(s->ffn.prob,SELECTED);
    return true;
}

static bool jrt_pack(struct jrt_row *b)
{
    if (packed_sp.failed || packed_sp.loaded || !jrt_idle()) jrt_fault();
    unsigned begin=jrt_now();
    struct jrt_space *w=&jrt_storage.rt;
    bool ok=tb_pk_router_pack(&w->matrix,buffer);
    b->pack=jrt_now()-begin;
    if (!ok) return false;
    begin=jrt_now();
    ok=tb_rt_certify(w->bounds,&w->matrix,buffer);
    b->cert=jrt_now()-begin;
    return ok;
}

static void jrt_route(struct jrt_row *b, struct token_state *s, bool attempt)
{
    bool accepted=false, rescored=false;
    if (attempt) {
        struct jrt_space *w=&jrt_storage.rt;
        uint32_t peak=0;
        unsigned begin=jrt_now();
        enum tb_pk_rt_result rc=jrt_scores(&packed_sp,w,s->x,&peak,b);
        b->rsp+=jrt_now()-begin;
        if (rc==TB_PK_RT_ERROR || packed_sp.failed || !jrt_idle()) jrt_fault();
        if (rc==TB_PK_RT_OK) {
            begin=jrt_now();
            rescored=true;
            accepted=jrt_rescore(s,w,peak);
            b->rescore+=jrt_now()-begin;
            if (accepted) ++b->accept;
            else ++b->reject;
        }
    }
    if (!accepted) {
        unsigned begin=jrt_now();
        route(s);
        b->cpu+=jrt_now()-begin;
        ++b->full;
    }
    unsigned ids=0;
    for (int r=0;r<4;++r) ids=(ids<<5)|s->ffn.ids[r];
    b->ids[b->n++]=ids | (accepted ? 2u<<20 : rescored ? 1u<<20 : 0u);
}
