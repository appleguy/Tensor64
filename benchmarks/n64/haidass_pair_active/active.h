/* Coordinates for b01, prefix job 98. Cart fields are byte offsets.
 * The two proxies keep the actual remainder within a 128 KiB page. */
enum {
    SITES=2, PER_SITE=28, CASES=SITES*PER_SITE, BYTES=57792, PER_ROW=896,
    ROW0=4422192, ROW1=4557360, ACT=19712, SUMS=20736, OUT=6400,
    PANEL0=4995184, PANEL1=5008496, BOTH=4990320, GROUP_BYTES=4096, PAIR_BYTES=8448,
    CARRIER_AT=0x81000, PAGE=131072
};
typedef struct {unsigned slab,dram,out,original,cart,dest,bytes;} location;
static const location sites[]={
    {8,6962928,13568,58638720,573824,7359216,53664},
    {2,7095024, 8192, 6315456,679360,7020720,57792}
};
static const char sequence[]="cdCDcdCDDCdccdCDDCdccdCDDCdc";
_Static_assert(sizeof sequence==PER_SITE+1,"one warm round then six repetitions per arm");
_Static_assert(sizeof sites/sizeof *sites==SITES,"sites");
_Static_assert(ROW0==4259568+135168+26*1056 && ROW1==ROW0+135168,"borrowed ranges");
_Static_assert(4*PITCH<=(128-26)*1056 && SUMS+32+GUARD<=PITCH,"row suffix");
_Static_assert(ACT+1024==SUMS && ACT-OUT==13312 && BOTH==4981872+PAIR_BYTES,"shape");
_Static_assert(BOTH-GUARD>ROW1+4*PITCH && PANEL1+4096+GUARD<4259568+6*135168,"scratch");

static bool valid_location(const location *q)
{
    if((q->dram|q->out|q->cart|q->dest|q->bytes|q->original)&15u)return false;
    if(q->original%PAGE!=q->cart%PAGE || q->cart%PAGE+q->bytes>PAGE)return false;
    if(q->out!=OUT+q->slab*PER_ROW || q->out+PER_ROW+GUARD>ACT-GUARD)return false;
    if(q->dram+BYTES+GUARD>HIGH || q->dest+q->bytes+GUARD>HIGH)return false;
    if(q->dram-GUARD<PANEL1+4096+GUARD || q->dest-GUARD<PANEL1+4096+GUARD)return false;
    return q->dram+BYTES+2*GUARD<=q->dest || q->dest+q->bytes+2*GUARD<=q->dram;
}

/* A deterministic wire pattern independent of the active operand. Every
 * byte differs from 0xa5, including both partial bursts at the ends. */
static inline uint8_t expected_byte(unsigned site,unsigned i)
{
    uint32_t x=(i+1u)*0x27d4eb2du ^ (site+4u)*0x846ca68bu;
    x^=x>>16;
    return (uint8_t)(0xa5u ^ ((x^(x>>9))|1u));
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.130 */
