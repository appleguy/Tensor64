/* One SD transfer can span the activation boundary. The controller remains
 * the sole ticket owner until the second chunk joins that exact request. */
static const struct { unsigned sectors, guarded; } cross_edges[] = { CROSS_EDGES };
struct cross_count { unsigned post, claim, sectors, issue, wait, span; };
static struct cross_count cross_counts[5];
static struct {
    struct v8c_roll_transfer ticket;
    unsigned layer, expert, slot, phase, start;
} cross;

static void cross_post(struct v8_image_c *c)
{
    if (js.kind!=4 || js.chunk->first || js.wanted!=15) return;
    unsigned l=js.layer, e=js.expert, slot=js.slot;
    unsigned lo, hi, dest;
    struct mrd_transfer p;
    if (l>=sizeof cross_edges/sizeof cross_edges[0] || !mrp_guard_span(slot,&lo,&hi))
        v8c_retain(c,276);
    /* A prefix-only destination never receives a speculative suffix. */
    if (!cross_edges[l].sectors || hi-lo<cross_edges[l].guarded) return;
    unsigned id=mr_wave.slot_by_expert[e];
    if (hi-lo!=cross_edges[l].guarded || cross.ticket.key || v8c_roll.next.key ||
        v8c_roll.ready || v8c_tuple()!=V8C_BOOT || owner!=5 || js.chunk->count!=16 ||
        !mr_wave.active || mr_wave.next!=js.wave_first+15 || mr_wave.next+1>=mr_wave.limit ||
        mr_wave.layer!=l || id>=mr_wave.count || slot!=mr_wave.slot+id ||
        mr_wave.prior[id]==e || mr_wave.next_id[id]!=e || mr_ready[slot]!=MR_EMPTY ||
        mr_wave.joined[id] || !rh.phase || rh.phase>=5 ||
        !mrd_lookup(l,e,16,&p) || p.role!=MRD_DOWN || p.sectors!=cross_edges[l].sectors ||
        !mr_slot_source(slot,&p,&dest) || dest<lo+4 || dest+p.padded>hi-4)
        v8c_retain(c,276);
    v8c_roll_split_match(c,&js.transfer[15],&v8c_roll.held);
    mr_guard(c,slot,true);
    cross.layer=l;
    cross.expert=e;
    cross.slot=slot;
    cross.phase=rh.phase;
    cross.ticket=(struct v8c_roll_transfer){.key=js.wave_first+17,.lba=p.lba,
        .sectors=p.sectors,.source=dest,.ram=js.landing};
    struct cross_count *m=cross_counts+cross.phase;
    uint64_t before=c->select_ticks;
    v8c_roll_split_submit(c,&cross.ticket);
    cross.start=v8c_clock();
    m->issue+=c->select_ticks-before;
    ++m->post;
    m->sectors+=p.sectors;
    ++jo_total.split[1].submits;
    ++jo_total.split[1].early;
    jo_total.split[1].bytes+=p.padded;
}

/* After RELEASE only next may survive. Do not clear next to pass a fence. */
static bool cross_owned(struct v8_image_c *c)
{
    if (!cross.ticket.key) return v8c_roll_split_owned();
    v8c_roll_split_match(c,&cross.ticket,&v8c_roll.next);
    return v8c_roll.held.key || v8c_roll.ready || cross.phase!=rh.phase ||
           cross.layer!=js.layer || cross.expert!=js.expert || cross.slot!=js.slot ||
           mr_wave.next+1!=cross.ticket.key || v8c_tuple()!=V8C_BOOT;
}

/* The new chunk rebuilt t through the live reader, including the role check.
 * Its SD_ISSUE action adopts the post. SD_READY still runs at demand. */
static bool cross_adopt(struct v8_image_c *c,const struct v8c_roll_transfer *t)
{
    if (!cross.ticket.key) return false;
    if (cross_owned(c) || owner!=7 || js.kind!=4 || js.chunk->first!=16 ||
        js.wanted || mr_wave.joined[js.slot-mr_wave.slot]!=0xffffu)
        v8c_retain(c,276);
    v8c_roll_split_match(c,t,&cross.ticket);
    return true;
}

static void cross_ready(struct v8_image_c *c,const struct v8c_roll_transfer *t)
{
    if (!cross.ticket.key) {
        v8c_roll_split_ready(c,t);
        return;
    }
    v8c_roll_split_match(c,t,&cross.ticket);
    struct cross_count *m=cross_counts+cross.phase;
    m->span+=v8c_clock()-cross.start;
    uint64_t before=c->sd_ticks;
    v8c_roll_split_ready(c,t);
    m->wait+=c->sd_ticks-before;
    ++m->claim;
    cross.ticket.key=0;
}
