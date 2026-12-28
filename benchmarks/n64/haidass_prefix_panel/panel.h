/* Six group panels fit the layer-16 suffix while positions 1–44 stay live. */
enum { PANEL=4981872, PANEL_BYTES=8*512, MAX_PANEL_BYTES=26*512 };
_Static_assert(PANEL==4259568+5*135168+44*1056,"layer 16 tail");
_Static_assert(PANEL+6*MAX_PANEL_BYTES+GUARD<4259568+6*135168,"panel bound");
_Static_assert(PANEL-GUARD>=ROW_B+4*PITCH && PANEL+PANEL_BYTES+GUARD<CURRENT-GUARD,"panel disjoint");
_Static_assert(!(PANEL%16 || ALT_ACT%16 || PITCH%16),"uncached alignment");

static unsigned panel_offset(unsigned row,unsigned k){return k*512+row*128;}
static unsigned descriptor_count(unsigned path){
    /* 4 sums. Per strip the first 8 reads can become 1. For each of
       8 K groups 4 activation reads can become 1. Every other DMA stays. */
    return 417u-((path&1u)?3u*7u*8u:0u)-((path&2u)?7u*7u:0u);
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.92 */
