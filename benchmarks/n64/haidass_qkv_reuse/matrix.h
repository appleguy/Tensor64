/* Seven consecutive, disjoint slabs. All ranges are half-open. */
enum { CASES=14, SLABS=7, CUTS=8, CURRENT=6962928, BYTES=57792, TAIL_BYTES=49536,
       TOTAL=6*BYTES+TAIL_BYTES, CARRIER_AT=0x81000, PAGE=131072,
       ROW_A=7488240, ROW_B=4287024, ALT_OUT=ROW_B+6400, ALT_ACT=ALT_OUT+13312,
       ALT_SUM=ALT_ACT+1024, PANEL=4981872, PANEL_BYTES=4096, OUT_BYTES=1536*4 };
_Static_assert(CURRENT+TOTAL==7359216 && CURRENT+TOTAL+GUARD<ROW_A,"ring");
_Static_assert(ROW_B==4259568+26*1056 && ROW_B+4*PITCH<=4259568+128*1056,"borrowed rows");
_Static_assert(ALT_OUT+OUT_BYTES+2*GUARD<=ALT_ACT && ALT_SUM+32+GUARD<=ROW_B+PITCH,"output");
_Static_assert(PANEL==4259568+5*135168+44*1056 && PANEL+6*13312<=4259568+6*135168,"layer 16");

typedef struct {unsigned slab,rom,dest,bytes,original;} cut;
static const cut pieces[CUTS]={
    {0,1048576,6962928,57792,58327040},
    {1,1106368,7020720,57792,58384832},
    {2,5729280,7078512,37888,5729280},
    {2,5767168,7116400,19904,5767168},
    {3,5787072,7136304,57792,5787072},
    {4,1179648,7194096,57792,58458112},
    {5,1237440,7251888,57792,58515904},
    {6,5844864,7309680,49536,5844864}
};

static unsigned panel_offset(unsigned row,unsigned k){return k*512+row*128;}
static geometry slab(unsigned i)
{
    geometry g=panel[i==6];
    g.base=CURRENT+i*BYTES;
    g.out0=ALT_OUT+i*896;
    return g;
}

static bool valid_matrix(void)
{
    unsigned cursor=CURRENT;
    for(unsigned i=0;i<CUTS;i++){
        const cut *q=&pieces[i];
        geometry g=slab(q->slab);
        if(q->slab>=SLABS || q->dest!=cursor || q->dest<g.base ||
           q->dest+q->bytes>g.base+payload(&g) || q->rom%PAGE!=q->original%PAGE ||
           q->rom%PAGE+q->bytes>PAGE || (q->rom|q->dest|q->bytes)&15u)return false;
        for(unsigned j=0;j<i;j++)
            if(q->rom<pieces[j].rom+pieces[j].bytes && pieces[j].rom<q->rom+q->bytes)return false;
        cursor+=q->bytes;
    }
    if(cursor!=CURRENT+TOTAL)return false;
    /* Ingress pieces 0 and 1 have both joined before slab 0. A new PI
       read starts only when the previous command and PI have both joined. */
    unsigned ready=CURRENT+2*BYTES;
    for(unsigned i=0;i<SLABS;i++){
        geometry g=slab(i);
        if(g.base+payload(&g)>ready || g.out0+128*g.strips>ALT_OUT+OUT_BYTES)return false;
        if(i+2<CUTS){
            const cut *q=&pieces[i+2];
            if(q->dest!=ready || q->dest<g.base+payload(&g))return false;
            ready+=q->bytes;
        }
    }
    return ready==CURRENT+TOTAL;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.102 */
