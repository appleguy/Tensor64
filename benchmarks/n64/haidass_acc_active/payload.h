enum { BYTES=57792, CURRENT=6962928, NEXT=CURRENT+BYTES, CART=0x1010e1c0,
       ROM_AT=CART-0x10000000, CARRIER_AT=0x81000, CASES=20 };
_Static_assert((ROM_AT%131072)==58384832%131072,"same page alignment as op:2.1.pi");
_Static_assert(ROM_AT%131072+BYTES<=131072,"one PI interval");
_Static_assert(NEXT==7020720 && NEXT+BYTES==7078512 && NEXT+BYTES+GUARD<7494640,
               "two adjacent read buffers");
_Static_assert((CURRENT|NEXT|CART|BYTES)%16==0,"aligned DMA");
/* No expected byte can equal the idle sentinel. */
static inline uint8_t sample_byte(unsigned i)
{
    uint32_t v=(i+177u)*0x85ebca6bu;
    return (uint8_t)(0xa5 ^ (1u | ((v>>9)^(v>>21)^v)));
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.75 */
