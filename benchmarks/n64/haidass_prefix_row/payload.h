/* Physical offsets from .79's prefix_cut pass. No change to the row pitch. */
enum {
    CURRENT=6962928, BYTES=57792, NEXT=7078512, PI_BYTES=37888,
    CART=0x10576c00, ROM_AT=CART-0x10000000, CARRIER_AT=0x81000,
    ROW_A=7488240, ROW_B=4287024, ALT_ACT=ROW_B+6400+13312,
    ALT_SUM=ALT_ACT+1024, ALT_OUT=ROW_B+6400, CASES=20
};
_Static_assert(CURRENT+2*BYTES==NEXT,"leave op:2.1 in place");
_Static_assert(ROM_AT==5729280 && ROM_AT%131072+PI_BYTES==131072,"single tail of a PI page");
_Static_assert((CURRENT|BYTES|NEXT|PI_BYTES|ROM_AT|ALT_ACT|ALT_OUT|ALT_SUM)%16==0,"DMA alignment");
_Static_assert(ROW_A+4*PITCH<=7597480 && ROW_A+6400+13312==ACT0,"canonical block");
_Static_assert(ROW_B==4259568+26*1056 && ROW_B+4*PITCH<=4259568+128*1056,"inactive KV suffix");
_Static_assert(ALT_SUM+32+GUARD+3*PITCH<CURRENT-GUARD && NEXT+PI_BYTES+GUARD<ROW_A,"lease separation");
static inline uint8_t sample_byte(unsigned i)
{
    uint32_t v=(i+177u)*0x85ebca6bu;
    return (uint8_t)(0xa5 ^ (1u | ((v>>9)^(v>>21)^v)));
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.89 */
