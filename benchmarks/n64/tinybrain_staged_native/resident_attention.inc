/* The deployed aperture is fixed. Active packet destinations, sizes and
 * LBAs come from the same canonical token plan as the matrix visits. */
#ifndef JG_ACTIVE_DEMAND
#define JG_ACTIVE_DEMAND 0
#endif
#if JG_ACTIVE_DEMAND
enum {
    RQ_CART=0x12200800u, RQ_END=0x12d94800u,
    RQ_BANDS=sizeof jvt_attn_keys/sizeof jvt_attn_keys[0]
};
#else
enum {
    RQ_CART=0x12200800u, RQ_BANDS=12*32, RQ_END=RQ_CART+12*(28*28672+4*52224)
};
static const unsigned rq_lba[RQ_BANDS]={RQ_DEPLOYED_LBAS};
#endif
_Static_assert(RQ_END==0x12d94800u && RQ_END+4<=0x12e00000u,"attention lease");
static unsigned owner;
static __typeof__(rh) rq;

#if JG_ACTIVE_DEMAND
/* A phase may contain several prompt tiles. Keep the canonical band index
 * separate from the count of actual transfers in that phase. */
static struct {
    uint32_t ready[(RQ_BANDS+31)/32];
    unsigned first, end, visit, next, tile, layer, role, run_end;
    bool kv_only;
} rq_tile;
enum { RQ_Q,RQ_K,RQ_V,RQ_O };

static bool rq_ready(unsigned i)
{
    return (rq_tile.ready[i/32]>>(i%32))&1u;
}

static unsigned rq_index(void)
{
    if (rh.phase!=1) return rq.visited;
    unsigned n=rq.visited-rq_tile.visit;
    return n<rq_tile.end-rq_tile.first ? rq_tile.first+n : RQ_BANDS;
}

/* Validate the entire read-ahead interval before its first SD issue.
 * The final layer has separate Q, KV and O runs, including on a warm tail. */
static bool rq_cold_range(unsigned first,unsigned count)
{
    if (rh.phase!=1 || first!=rq_index() || first>=rq_tile.run_end ||
        !count || count>rq_tile.run_end-first) return false;
    for (unsigned i=0;i<count;i++) if (rq_ready(first+i)) return false;
    return true;
}

static void rq_keep(unsigned first,unsigned count)
{
    for (unsigned i=first;i<first+count;i++) rq_tile.ready[i/32]|=1u<<(i%32);
}

static bool rq_complete(void)
{
    return rq_tile.next==RQ_BANDS && rq.visited-rq_tile.visit==rq_tile.end-rq_tile.first &&
           rq.filled==RQ_BANDS;
}
#else
static unsigned rq_index(void) { return rq.visited; }
#endif

static int rq_address(uint32_t lba,unsigned n,unsigned *source,bool *hit)
{
    const unsigned j=rq_index();
#if JG_ACTIVE_DEMAND
    if (!rh.phase || rh.phase>4 || j>=RQ_BANDS) return -1;
    const struct jvt_packet *p=&jvt_attn_keys[j];
    if (lba!=p->lba || !n || p->bytes%512u || n!=p->bytes/512u ||
        p->bytes>RQ_END-RQ_CART || p->source<RQ_CART ||
        p->source>RQ_END-p->bytes || p->source%512u) return -1;
    *hit=rq_ready(j);
    if (rh.phase>1 && (!*hit || rq.filled!=RQ_BANDS)) return -1;
    *source=p->source;
#else
    if (!rh.phase || rh.phase>4 || j>=RQ_BANDS || lba!=rq_lba[j]) return -1;
    const bool value=(j%32>=16 && j%32<20);
    if (n!=(value ? 102u : 56u)) return -1;
    *hit=rh.phase>1;
    if (rq.filled!=(*hit ? RQ_BANDS : j)) return -1;
    const unsigned earlier_v=4*(j/32)+(j%32<16 ? 0 : j%32<20 ? j%32-16 : 4);
    const unsigned offset=j*28672u+earlier_v*(52224u-28672u);
    if (offset>RQ_END-RQ_CART-n*512u) return -1;
    *source=RQ_CART+offset;
#endif
    return 2;
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
