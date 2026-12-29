static struct tb_pk_input prepared;
static _Alignas(64) float logits[TB_VOCAB];
static float original_up[HIDDEN], residual[D];
static int winner;
static unsigned width;

OP rms(void) { norm(0,1); }
static void reset_up(void) { memcpy(tile[0].ffn.up,original_up,sizeof original_up); }
OP activate(void)
{
    float *gate=tile[0].ffn.gate, *up=tile[0].ffn.up;
    /* ACTIVATE */
}
static void reset_residual(void) { memcpy(tile[0].residual,residual,sizeof residual); }
OP combine(void)
{
    int t=0;
    /* COMBINE */
}
static void reset_prep(void) { memset(&prepared,0,sizeof prepared); }
#define PREP(op,fmt,input,cols) OP op(void) { if (!tb_pk_prepare(&prepared,fmt,input,cols)) ++bad; }
PREP(gate4,TB_PK_Q4,tile[0].x,D)
PREP(down4,TB_PK_Q4,tile[0].ffn.up,HIDDEN)
PREP(down6h,TB_PK_Q6_HALF,tile[0].ffn.up,HIDDEN)
PREP(down6f,TB_PK_Q6_FIXED,tile[0].ffn.up,HIDDEN)
PREP(head6h,TB_PK_Q6_HALF,tile[0].x,D)
PREP(head6f,TB_PK_Q6_FIXED,tile[0].x,D)

OP select_all(void)
{
    float maximum=0;
    int best=-1;
    for (int j=0;j<TB_VOCAB;++j) {
        float y=logits[j];
        if (best<0 || y>maximum) { maximum=y; best=j; }
    }
    winner=best;
}
static __attribute__((noinline,noclone)) int merge(const float *x,int n,int base,int best,float *high)
{
    float maximum=*high;
    for (int j=0;j<n;++j) {
        float y=x[j];
        if (best<0 || y>maximum) { maximum=y; best=base+j; }
    }
    *high=maximum;
    return best;
}
OP banded(void)
{
    int best=-1;
    float high=0;
    for (unsigned j=0;j<TB_VOCAB;j+=width) {
        unsigned n=TB_VOCAB-j;
        best=merge(logits+j,n<width?n:width,j,best,&high);
    }
    winner=best;
}

static void suite(void)
{
    struct token_state *s=&tile[0];
    for (unsigned i=0;i<D;++i) {
        s->residual[i]=residual[i]=fixture(i);
        put(i,1.0f+0.125f*fixture(3*i));
        for (unsigned r=0;r<SELECTED;++r) s->ffn.result[r][i]=fixture(i+71*r);
    }
    RUN("norm",NULL,rms,s->x);
    float sum=0;
    for (unsigned i=0;i<D;++i) sum+=residual[i]*residual[i];
    float inv=1.0f/sqrtf(sum/D+1e-5f);
    for (unsigned i=0;i<D;++i)
        bad+=s->x[i]!=residual[i]*inv*(1.0f+0.125f*fixture(3*i));
    for (unsigned i=0;i<HIDDEN;++i) {
        s->ffn.gate[i]=4*fixture(5*i);
        original_up[i]=fixture(11*i);
    }
    RUN("swiglu",reset_up,activate,s->ffn.up);
    for (unsigned i=0;i<HIDDEN;++i) {
        float a=s->ffn.gate[i];
        bad+=fabsf(s->ffn.up[i]-original_up[i]*a/(1+expf(-a)))>1e-5f;
    }
    RUN("gate4",reset_prep,gate4,prepared);
    RUN("down4",reset_prep,down4,prepared);
    RUN("down6h",reset_prep,down6h,prepared);
    RUN("down6f",reset_prep,down6f,prepared);
    RUN("head6h",reset_prep,head6h,prepared);
    RUN("head6f",reset_prep,head6f,prepared);
    const float weights[]={0.4f,0.3f,0.2f,0.1f};
    memcpy(s->ffn.prob,weights,sizeof weights);
    RUN("combine",reset_residual,combine,s->residual);
    for (unsigned i=0;i<D;++i) {
        float y=0;
        for (unsigned r=0;r<4;++r) y+=weights[r]*fixture(i+71*r);
        bad+=s->residual[i]!=residual[i]+y;
    }
    for (int i=0;i<TB_VOCAB;++i) logits[i]=fixture(i);
    logits[31928]=7;
    RUN("argmax",NULL,select_all,winner);
    bad+=winner!=31928;
    logits[21661]=7;
    RUN("tie",NULL,select_all,winner);
    bad+=winner!=21661;
    width=104;
    RUN("scan104",NULL,banded,winner);
    bad+=winner!=21661;
    width=128;
    RUN("scan128",NULL,banded,winner);
    bad+=winner!=21661;
}
