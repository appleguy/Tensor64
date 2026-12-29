/* One 2 KiB-aligned page sequence in Q,K,V,O issue order. Source LBAs
 * come from the same deployed packed manifest as fetch_projection(). */
enum {
    RQ_CART=0x12200800u, RQ_BANDS=12*32, RQ_END=RQ_CART+12*(28*28672+4*52224)
};
_Static_assert(RQ_END==0x12d94800u && RQ_END+4<=0x12e00000u,"attention lease");
static unsigned owner;
static __typeof__(rh) rq;
static const unsigned rq_lba[RQ_BANDS]={RQ_DEPLOYED_LBAS};

static int rq_address(uint32_t lba,unsigned n,unsigned *source,bool *hit)
{
    const unsigned j=rq.visited;
    if (!rh.phase || rh.phase>4 || j>=RQ_BANDS || lba!=rq_lba[j]) return -1;
    const bool value=(j%32>=16 && j%32<20);
    if (n!=(value ? 102u : 56u)) return -1;
    *hit=rh.phase>1;
    if (rq.filled!=(*hit ? RQ_BANDS : j)) return -1;
    const unsigned earlier_v=4*(j/32)+(j%32<16 ? 0 : j%32<20 ? j%32-16 : 4);
    const unsigned offset=j*28672u+earlier_v*(52224u-28672u);
    if (offset>RQ_END-RQ_CART-n*512u) return -1;
    *source=RQ_CART+offset;
    return 2;
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
