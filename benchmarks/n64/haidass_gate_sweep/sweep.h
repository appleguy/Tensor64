/* Prefix job 98, Held layer 0. Each proxy preserves its PI page phase. */
enum {
    SLABS=15, CUTS=29, SERIAL=16, PAGE=131072, CARRIER_AT=0x81000,
    RING=6962928, LIMIT=7466544, OUTPUTS=3328, TOTAL=1287936
};
typedef struct {unsigned original,rom,dest,bytes;} cut;
static const cut pieces[CUTS]={
    {58589184,655360,6979440,57792},
    {58646976,713152,7037232,57792},
    {6026496,783616,7095024,2816},
    {6029312,786432,7097840,54976},
    {6084288,841408,7152816,57792},
    {58327040,917504,7210608,57792},
    {58384832,975296,7268400,57792},
    {6142080,1161344,7326192,18304},
    {6160384,1179648,7344496,39488},
    {6199872,1219136,7383984,57792},
    {6257664,1276928,6962928,33792},
    {6291456,1310720,6996720,24000},
    {6315456,1334720,7020720,57792},
    {58458112,1441792,7078512,57792},
    {58515904,1499584,7136304,57792},
    {6373248,1654656,7194096,49280},
    {6422528,1703936,7243376,8512},
    {6431040,1712448,7251888,57792},
    {58589184,1835008,7309680,49536},
    {58638720,1884544,7359216,53664},
    {6488832,2032384,7412880,53664},
    {6542496,2086048,6962928,11104},
    {6553600,2097152,6974032,42560},
    {6596160,2139712,7016592,53664},
    {6649824,2193376,7070256,34848},
    {6684672,2228224,7105104,18816},
    {58327040,2359296,7123920,53664},
    {58380704,2412960,7177584,53664},
    {6703488,2509184,7231248,53664}
};
static const unsigned gate_piece[SLABS+1]={0,1,2,4,5,6,7,9,10,12,13,14,15,17,18,19};
static const unsigned serial[SERIAL]={0,1,2,3,4,5,6,7,8,9,11,16,20,22,25,28};
static const unsigned neighbor[SLABS]={CUTS,10,12,13,14,15,17,18,19,21,23,24,26,27,CUTS};
static const unsigned after[SLABS]={CUTS,11,CUTS,CUTS,CUTS,16,CUTS,CUTS,20,22,CUTS,25,CUTS,28,CUTS};
_Static_assert(OUT+4*OUTPUTS==ACT && LIMIT+GUARD<HIGH,"original row and ring");
_Static_assert(14*BYTES+49536+8*53664==TOTAL,"matrix and down reads");

static geometry slab(unsigned i)
{
    geometry g=panel[i==14];
    g.base=pieces[gate_piece[i]].dest;
    g.out0=OUT+i*PER_ROW;
    return g;
}

/* Every issue advances this single PI stream. Reject overlap with any
 * still-live input, including the slab currently being consumed. */
static bool valid_sweep(void)
{
    unsigned end=CARRIER_AT,total=0;
    for(unsigned i=0;i<CUTS;i++){
        const cut *q=pieces+i;
        if((q->rom|q->dest|q->bytes|q->original)&15u)return false;
        if(q->rom%PAGE!=q->original%PAGE || q->rom%PAGE+q->bytes>PAGE ||
           q->rom<end || q->dest<RING || q->dest+q->bytes>LIMIT || !q->bytes)return false;
        end=q->rom+q->bytes;
        total+=q->bytes;
    }
    unsigned cursor=10,serial_index=10;
    for(unsigned i=0;i<10;i++)if(serial[i]!=i)return false;
    for(unsigned n=0;n<SLABS;n++){
        geometry g=slab(n);
        unsigned ready=g.base;
        if(gate_piece[n+1]>cursor || g.out0+128*g.strips>ACT)return false;
        for(unsigned j=gate_piece[n];j<gate_piece[n+1];j++){
            if(pieces[j].dest!=ready)return false;
            ready+=pieces[j].bytes;
        }
        if(ready!=g.base+payload(&g))return false;
        if(neighbor[n]!=CUTS && neighbor[n]!=cursor++)return false;
        for(unsigned j=gate_piece[n+1];j<cursor;j++){
            const cut *q=pieces+j;
            if(q->dest<ready && g.base<q->dest+q->bytes)return false;
        }
        if(after[n]!=CUTS && (serial_index>=SERIAL || after[n]!=serial[serial_index++]
                             || after[n]!=cursor++))return false;
    }
    return cursor==CUTS && serial_index==SERIAL && total==TOTAL;
}

static inline uint8_t down_byte(unsigned piece,unsigned offset)
{
    uint32_t x=(piece+11)*0x943175a7u^(offset+15)*0xe15e9d57u;
    return (uint8_t)(0xa5u^((x^(x>>11))|1u));
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.147 */
