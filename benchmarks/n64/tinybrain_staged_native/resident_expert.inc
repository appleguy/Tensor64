/* A slot is private from begin through handback. It is written once, in
 * demand order. The consumer can only hit a fully transferred expert. */
enum { RX_SLOTS=30, RX_STRIDE=0xc0000u, RX_MAX=784384u };
static const unsigned rx_base[RX_SLOTS]={RX_SLOT_BASES};
static const struct { unsigned lba[3], down; } rx_map[12]={RX_MAP_ROWS};
static unsigned rx_guard[RX_SLOTS][2],rx_slot[12][24],rx_chosen[12],rx_used[5][12];
static unsigned rx_layer,rx_batch[24],rx_next,rx_limit,rx_ready,rx_alloc,rx_layers;
struct rx_counts { unsigned fills,hits,bypass,fill_bytes,hit_bytes,bypass_bytes; };
static struct rx_counts rx_count[5];
static unsigned rx_hits;

static bool rx_guards(struct v8_image_c *c,bool closing)
{
    for (unsigned i=0;i<RX_SLOTS;i++) {
        unsigned lo=v8c_peek(c,rx_base[i]-4),hi=v8c_peek(c,rx_base[i]+RX_MAX);
        if (closing) {
            if (lo!=rx_guard[i][0] || hi!=rx_guard[i][1]) return false;
        } else {
            rx_guard[i][0]=lo;
            rx_guard[i][1]=hi;
        }
    }
    return true;
}

static int rx_address(uint32_t lba,unsigned n,unsigned *source,bool *hit)
{
    if (!rh.phase || rh.phase>4 || rx_next>=rx_limit) return -1;
    unsigned e=rx_batch[rx_next/28], j=rx_next%28;
    unsigned role=j<16 ? j%2 : 2, bands=role==2 ? 12 : 8;
    unsigned row=role==2 ? j-16 : j/2;
    unsigned sectors=role==2 ? rx_map[rx_layer].down : 56;
    if (n!=sectors || (role==2 ? owner!=7 : owner!=5) ||
        lba!=rx_map[rx_layer].lba[role]+(e*bands+row)*sectors) return -1;
    unsigned id=rx_slot[rx_layer][e];
    *source=V8C_CART;
    *hit=false;
    if (!id) return 3;
    unsigned bit=1u<<(id-1);
    *hit=rh.phase>1;
    if (!!(rx_ready&bit)!=*hit) return -1;
    *source=rx_base[id-1]+(j<16 ? j*28672u : 458752u+row*sectors*512u);
    return 4;
}

static void rx_publish(int kind,bool hit,unsigned bytes)
{
    struct rx_counts *x=rx_count+rh.phase;
    if (kind==3) {
        ++x->bypass;
        x->bypass_bytes+=bytes;
    } else if (hit) {
        ++x->hits;
        x->hit_bytes+=bytes;
        ++rx_hits;
    } else {
        ++x->fills;
        x->fill_bytes+=bytes;
        if (rx_next%28==27) {
            unsigned e=rx_batch[rx_next/28];
            rx_ready|=1u<<(rx_slot[rx_layer][e]-1);
        }
    }
    ++rx_next;
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
