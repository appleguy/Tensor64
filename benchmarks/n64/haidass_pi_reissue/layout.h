/* The next slab is read in two cuts at the actual Held and Split page phases.
 * Both profiles use the same synthetic operands, distinct from the readback. */
#include "fixture.h"
enum { CURRENT=7268400, SCALES=CURRENT+57344, BYTES=57792, NEXT=CURRENT+BYTES,
       OUT=7499120, ACT=7507952, SUMS=7508976, UNPACK=7515120, WORDS=224,
       ROW=3, GROUP=14, CASES=2*GROUP, PAGE=131072, CARRIER=0x81000 };
typedef struct {unsigned cart,dest,size;} cut;
static const cut pieces[2][2]={
    {{6142080,NEXT,18304},{6160384,NEXT+18304,39488}},
    {{6265920,NEXT,25536},{6291456,NEXT+25536,32256}}
};
static const char arms[]="cscssccssccssc";
_Static_assert(sizeof arms==GROUP+1 && NEXT==7326192,"fixed sequence/placement");
_Static_assert(NEXT+BYTES+2*GUARD<OUT && OUT+896+2*GUARD<ACT && SUMS+32+2*GUARD<UNPACK,
               "non-overlapping guard bands");
_Static_assert(UNPACK+896+GUARD<7597480 && (ACT|OUT|UNPACK|SCALES|SUMS|NEXT|CURRENT)%16==0,
               "one live row and CPU scratch fit");
static uint8_t byte_at(unsigned k)
{
    uint32_t x=(k+177u)*0x85ebca6bu;
    return (uint8_t)(0xa5^(1u|((x>>9)^(x>>21)^x)));
}

static uint16_t u16(const uint8_t *p){return ((uint16_t)p[0]<<8)|p[1];}
static uint32_t expected(unsigned r)
{
    const uint8_t *q=answers[ROW]+(r/8)*32+(r%8)*2;
    return ((uint32_t)u16(q+16)<<16)|u16(q);
}

static bool data_ok(void)
{
    geometry w=panel[0];
    if(w.strips!=7 || w.groups!=8 || payload(&w)!=BYTES || codes(&w)!=57344 ||
       sp_bytes(&w)!=90176 || requests(&w)!=417 || sum0(&w)!=SUMS || !fixture(&w))return false;
    for(unsigned p=0;p<2;p++){
        const cut *a=pieces[p], *b=a+1;
        if(a->dest!=NEXT || b->dest!=NEXT+a->size || a->size+b->size!=BYTES ||
           a->cart+a->size!=b->cart || b->cart%PAGE || !a->size || !b->size ||
           (a->dest|a->cart|b->dest|b->cart|a->size|b->size)%16)return false;
    }
    return true;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.203 */
