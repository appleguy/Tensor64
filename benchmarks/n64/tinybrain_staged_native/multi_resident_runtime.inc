/* The layout has a contiguous slice of fixed, shape-sized slots per layer.
 * Only one wave owns the reader. Expert identity is published at fold. */
/* MR_DESCRIPTION_BINDING */
#ifdef T64_JOINT_DESCRIPTION_V8
enum { MR_BANDS=MRD_PACKETS, MR_EMPTY=MRD_EXPERTS,
       MR_COMPLETE=UINT32_MAX>>(32-MRD_PACKETS) };
#else
enum { MR_BANDS=28, MR_EMPTY=24, MR_MAX_QUOTA=4, MR_COMPLETE=0x0fffffffu };
static const struct { unsigned lba[3], down; } mr_map[12]={MR_MAP_ROWS};
#endif
static unsigned mr_guards[MR_COUNT][2];
static uint8_t mr_ready[MR_COUNT];
static unsigned rx_hits, mr_layers;
struct rx_counts { unsigned fills,hits,bypass,fill_bytes,hit_bytes,bypass_bytes; };
static struct rx_counts rx_count[5];
static struct mr_record {
    uint8_t prior[MR_MAX_QUOTA], next[MR_MAX_QUOTA], fan[MR_EMPTY];
} mr_records[4][12];
static struct {
    unsigned layer, next, limit, slot, count;
    uint8_t batch[MR_EMPTY], slot_by_expert[MR_EMPTY], prior[MR_MAX_QUOTA], next_id[MR_MAX_QUOTA];
    uint32_t joined[MR_MAX_QUOTA];
    bool active, started;
} mr_wave;

extern void *tbmd_packet(void);

#ifdef T64_JOINT_DESCRIPTION_V8
/* Guard words still come from the validated hardware grant. The packed
 * model describes only the payload access within that guarded span. */
static bool mr_guard_span(unsigned slot,unsigned *before,unsigned *after)
{
    if (slot>=MR_COUNT) return false;
    unsigned base=mr_base[slot], size=mr_size[slot];
    if (!size || (base%MRD_SECTOR_BYTES || size%MRD_SECTOR_BYTES) || base<4 || base>UINT32_MAX-4 ||
        size>UINT32_MAX-4-base) return false;
    *before=base-4;
    *after=base+size;
    return true;
}

static bool mr_slot_source(unsigned slot,const struct mrd_transfer *packet,unsigned *address)
{
    unsigned lo,hi;
    if (!mr_guard_span(slot,&lo,&hi)) return false;
    unsigned base=lo+4, size=hi-base;
    if (packet->offset>size || packet->padded>size-packet->offset)
        return false;
    *address=base+packet->offset;
    return true;
}
#endif

static void mr_guard(struct v8_image_c *c, unsigned slot, bool check)
{
#ifdef T64_JOINT_DESCRIPTION_V8
    unsigned before,after;
    if (!mr_guard_span(slot,&before,&after)) v8c_retain(c,177);
    unsigned lo=v8c_peek(c,before), hi=v8c_peek(c,after);
#else
    unsigned base=mr_base[slot], size=mr_size[slot];
    unsigned lo=v8c_peek(c,base-4), hi=v8c_peek(c,base+size);
#endif
    if (check && (lo!=mr_guards[slot][0] || hi!=mr_guards[slot][1]))
        v8c_retain(c,177);
    mr_guards[slot][0]=lo;
    mr_guards[slot][1]=hi;
}

static void mr_session(struct v8_image_c *c, bool check)
{
    for (unsigned i=0;i<MR_COUNT;i++) {
        mr_guard(c,i,check);
        if (!check) mr_ready[i]=MR_EMPTY;
    }
}

static int mr_address(struct v8_image_c *c, uint32_t lba, unsigned n, void *ram,
                      unsigned *source, bool *hit)
{
    if (!mr_wave.active || mr_wave.next>=mr_wave.limit || ram!=tbmd_packet())
        return -1;
    unsigned e=mr_wave.batch[mr_wave.next/MR_BANDS], j=mr_wave.next%MR_BANDS;
#ifdef T64_JOINT_DESCRIPTION_V8
    struct mrd_transfer packet;
    if (!mrd_lookup(mr_wave.layer,e,j,&packet) || n!=packet.sectors ||
        owner!=(packet.role==MRD_DOWN ? 7u : 5u) || lba!=packet.lba)
        return -1;
#else
    unsigned role=j<16 ? j%2 : 2, bands=role==2 ? 12 : 8;
    unsigned row=role==2 ? j-16 : j/2;
    unsigned layer=mr_wave.layer, sectors=role==2 ? mr_map[layer].down : 56;
    if (n!=sectors || (role==2 ? owner!=7 : owner!=5) ||
        lba!=mr_map[layer].lba[role]+(e*bands+row)*sectors)
        return -1;
#endif
    unsigned id=mr_wave.slot_by_expert[e];
    *source=V8C_CART;
    *hit=false;
    if (id<mr_wave.count) {
        unsigned slot=mr_wave.slot+id;
#ifdef T64_JOINT_DESCRIPTION_V8
        if (!mr_slot_source(slot,&packet,source) || (mr_wave.joined[id]&(1u<<j))) return -1;
#else
        unsigned offset=j<16 ? j*28672u : 458752u+row*sectors*512u;
        if (offset+n*512u>mr_size[slot] || (mr_wave.joined[id]&(1u<<j))) return -1;
#endif
        mr_guard(c,slot,true);
        *hit=mr_wave.prior[id]==e && mr_ready[slot]==e;
        if (mr_wave.prior[id]==e && !*hit) return -1;
        if (!*hit) mr_ready[slot]=MR_EMPTY;
#ifndef T64_JOINT_DESCRIPTION_V8
        *source=mr_base[slot]+offset;
#endif
    }
    mr_wave.started=true;
    return id<mr_wave.count ? 4 : 3;
}

/* Called only after ordinary PI completion, restoration and disarm. */
static void mr_join(int kind, bool hit, unsigned bytes)
{
    struct rx_counts *x=rx_count+rh.phase;
    if (kind==3) {
        ++x->bypass;
        x->bypass_bytes+=bytes;
    } else {
        unsigned e=mr_wave.batch[mr_wave.next/MR_BANDS];
        mr_wave.joined[mr_wave.slot_by_expert[e]]|=1u<<(mr_wave.next%MR_BANDS);
        if (hit) {
            ++x->hits;
            x->hit_bytes+=bytes;
            ++rx_hits;
        } else {
            ++x->fills;
            x->fill_bytes+=bytes;
        }
    }
    ++mr_wave.next;
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
