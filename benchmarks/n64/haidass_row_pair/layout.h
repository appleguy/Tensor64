/* Original first gate/up slab. g2 and g3 live behind the first 26 positions
 * of layers 12 and 13. The two alternative panel layouts share layer 16. */
enum {
    CASES=14, CURRENT=6979440, BYTES=57792, ROW0=4422192, ROW1=4557360,
    ACT=19712, SUMS=20736, OUT=6400, PANEL0=4995184, PANEL1=5008496,
    BOTH=4990320, PER_ROW=896, GROUP_BYTES=4096, PAIR_BYTES=8448
};
static const char sequence[]="cdcddccddccddc";
_Static_assert(sizeof sequence==CASES+1,"case count");
_Static_assert(ROW0==4259568+135168+26*1056 && ROW1==ROW0+135168,"borrowed layout");
_Static_assert(4*PITCH<=(128-26)*1056 && SUMS+32+GUARD<=PITCH,"lease");
_Static_assert(OUT+PER_ROW+GUARD<=ACT-GUARD && ACT+1024==SUMS,"row footprint");
_Static_assert(BOTH==4981872+PAIR_BYTES && PANEL0==4981872+13312 && PANEL1==PANEL0+13312,"panel identities");
_Static_assert(BOTH-GUARD>ROW1+4*PITCH && PANEL1+4096+GUARD<4259568+6*135168,"panel bound");
_Static_assert(PANEL1+4096+GUARD<CURRENT-GUARD && CURRENT+BYTES+GUARD<HIGH,"ring");
_Static_assert((CURRENT|BYTES|ROW0|ROW1|PITCH|ACT|OUT|SUMS|PANEL0|PANEL1|BOTH)%16==0,"alignment");

static unsigned row_at(unsigned pos){return (pos<4?ROW0:ROW1)+(pos%4)*PITCH;}
static unsigned panel_at(unsigned group){return group?PANEL1:PANEL0;}
static uint8_t paired_reference[PAIR_BYTES];

/* Independent lane-major panel oracle. Interleave columns first, then
 * the eight low and eight high halfwords of each negative correction. */
static void make_reference(void)
{
    for(unsigned k=0;k<8;k++)for(unsigned row=0;row<ROWS;row++){
        int sum=0;
        for(unsigned lane=0;lane<64;lane++){
            int a=input(row,64*k+lane);
            put16(paired_reference+1024*k+16*lane+2*row,(unsigned)a);
            sum+=a;
        }
        unsigned b=(unsigned)(-8*sum);
        put16(paired_reference+8192+32*k+2*row,b);
        put16(paired_reference+8208+32*k+2*row,b>>16);
    }
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.116 */
