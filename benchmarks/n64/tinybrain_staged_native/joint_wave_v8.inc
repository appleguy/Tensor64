/* One reader for a whole routed wave: every packet of every expert, in the
 * order the RSP uses them. Right after routing, the CPU appends the card reads
 * and PI reads to the PI queue (v8_image_c_queue.h), which starts them from the
 * PI interrupt. A read joins neighbours on the card while they fit one page, so
 * the original layout and the read-order layout both work.
 *
 * Two 56 KB pages lie in the drained scratch window. The other two take the
 * places of two resident pairs of the lowest rank (VS_SLOT_A, VS_SLOT_B), whose
 * guard words keep guarding them. */
enum { VS_PAGES=4, VS_PAGE=57344, VS_LOW=0x12000800u, VS_HIGH=0x12010400u };
_Static_assert(VS_LOW+VS_PAGE<=V8C_CART+V8C_MAX*512u-4u &&
               VS_HIGH-4u>=V8C_CART+V8C_MAX*512u+4u &&
               VS_HIGH+VS_PAGE+4u<=0x12020000u,"wave pages overlap a guard");
_Static_assert(MRD_PACKETS%2==0,"landings alternate through a whole expert");

static struct {
    unsigned batch,band,page,used,count;    /* append position */
    uint32_t first,prior,last[VS_PAGES],source[VS_PAGES],guard[4];
    bool open,live,held;
    struct mrd_transfer packet;
} vs;
static struct vs_total {
    uint32_t cards,packets,late,irqs,kicks;
    uint64_t idle[VQ_STALLS],busy,wait,step;
} vs_total[JP_PHASES+1],vs_mark;

static struct vs_total vs_sample(void)
{
    struct vs_total t={vq.sd_put,vq.pi_put,vq.late,vq.irqs,vq.kicks,{0},
                       vq.busy_ticks,vq.wait_ticks,vq.step_ticks};
    for (unsigned i=0;i<VQ_STALLS;i++) t.idle[i]=vq.idle[i];
    return t;
}

static unsigned vs_slot(unsigned expert)
{
    unsigned id=expert<MRD_EXPERTS ? mr_wave.slot_by_expert[expert] : MR_EMPTY;
    if (id>=mr_wave.count || mr_wave.slot+id>=MR_COUNT) v8c_retain(&controller,240);
    return mr_wave.slot+id;
}

/* The packet's place in cartridge memory, or zero if it always comes from SD. */
static uint32_t vs_home(unsigned slot,unsigned ordinal,const struct mrd_transfer *p)
{
    unsigned source=0;
    if (ordinal<mf_length[slot]) {
        if (!mr_slot_source(slot,p,&source)) v8c_retain(&controller,240);
    } else if (ordinal==MRD_GATE_PACKETS && mf_down[slot].base) {
        if (p->padded!=mf_down[slot].size) v8c_retain(&controller,240);
        source=mf_down[slot].base;
    }
    return source;
}

/* The band's card sector. In the read-order area a band lies at the offset it
 * has in its expert, so neighbours in use are neighbours on the card. */
static uint32_t vs_lba(unsigned expert,const struct mrd_transfer *p)
{
#ifdef T64_READ_ORDER
    return vo_first[mr_wave.layer]+expert*vo_step[mr_wave.layer]+p->offset/512u;
#else
    (void)expert;
    return p->lba;
#endif
}

/* Append as much of the wave as the queue has room for. */
static void vs_fill(void)
{
    while (vs.batch<vs.count) {
        if (vq.pi_put-vq.pi_done>VQ_SLOTS-3 || vq.sd_put-vq.sd_posted>=VQ_SLOTS) return;
        unsigned expert=mr_wave.batch[vs.batch],slot=vs_slot(expert);
        struct mrd_transfer p[3];
        if (!mrd_lookup(mr_wave.layer,expert,vs.band,p)) v8c_retain(&controller,241);
        uint32_t home=vs_home(slot,vs.band,p),source=home,bytes=p[0].padded,ready=0;
        unsigned n=1;
        if (!home || mr_ready[slot]!=expert) {
            for (;n<3 && vs.band+n<MRD_PACKETS;n++) {
                if (!mrd_lookup(mr_wave.layer,expert,vs.band+n,p+n))
                    v8c_retain(&controller,241);
                if (vs_lba(expert,p+n)!=vs_lba(expert,p)+bytes/512u || bytes+p[n].padded>VS_PAGE ||
                    vs_home(slot,vs.band+n,p+n)!=(home ? home+bytes : 0)) break;
                bytes+=p[n].padded;
            }
            uint32_t after=0;
            if (!home) {
                if (vs.used+bytes>VS_PAGE) {
                    vs.page=(vs.page+1)%VS_PAGES;
                    vs.prior=vs.last[vs.page];
                    vs.used=0;
                }
                source=vs.source[vs.page]+vs.used;
                after=vs.prior;
                vs.used+=bytes;
                vs.last[vs.page]=vq.pi_put+n;
            }
            if (!vq_sd(vs_lba(expert,p),bytes/512u,source,after)) v8c_retain(&controller,241);
            jvs_bytes+=bytes;
            ready=vq.sd_put;
        }
        for (unsigned i=0;i<n;i++) {
            uint32_t at=vq.pi_put;
            if (!vq_pi(at&1u ? (void *)hp_second : tbmd_packet(),source,p[i].padded,
                       ready,at ? at-1u : 0)) v8c_retain(&controller,241);
            source+=p[i].padded;
        }
        if ((vs.band+=n)==MRD_PACKETS) { vs.band=0; ++vs.batch; }
        vq_poll();
    }
}

static const uint32_t vs_guards[4]={VS_LOW-4u,VS_LOW+VS_PAGE,VS_HIGH-4u,VS_HIGH+VS_PAGE};

/* Routing is done and no other reader holds a ticket. */
static void vs_begin(void)
{
    struct v8_image_c *c=&controller;
    if (!mr_wave.active || mr_wave.next || vs.live || vs.held || (vq.pi_put&1u) ||
        !MR_SP_JOINED) v8c_retain(c,242);
    jvs_boundary();
    if (!vs.open) {
        static const unsigned slots[2]={VS_SLOT_A,VS_SLOT_B};
        vs.source[0]=VS_LOW;
        vs.source[1]=VS_HIGH;
        for (unsigned i=0;i<2;i++) {
            if (mf_length[slots[i]] || mf_down[slots[i]].base || mr_size[slots[i]]!=VS_PAGE)
                v8c_retain(c,242);
            vs.source[2+i]=mr_base[slots[i]];
        }
        vs.used=VS_PAGE;
        vs.page=VS_PAGES-1;
    }
    for (unsigned i=0;i<4;i++) vs.guard[i]=v8c_peek(c,vs_guards[i]);
    vs.count=mr_wave.limit/MRD_PACKETS;
    for (unsigned i=0;i<vs.count;i++) mr_guard(c,vs_slot(mr_wave.batch[i]),true);
    /* From here on the reader keeps both landings free of cached lines. */
    data_cache_writeback_invalidate_all();
    sc_previous[0]=sc_previous[1]=0;
    if (vs.open) vq_resume(); else vq_open(c);
    vs.open=vs.live=true;
    vs_mark=vs_sample();
    vs.first=vq.pi_put;
    vs.batch=vs.band=0;
    mr_wave.started=true;
    vs_fill();
}

static const void *vs_read(unsigned expert,unsigned ordinal)
{
    unsigned at=mr_wave.next;
    if (!vs.live || vs.held || at>=mr_wave.limit || at%MRD_PACKETS!=ordinal ||
        mr_wave.batch[at/MRD_PACKETS]!=expert || !MR_SP_JOINED ||
        !mrd_lookup(mr_wave.layer,expert,ordinal,&vs.packet) ||
        owner!=(vs.packet.role==MRD_DOWN ? 7u : 5u)) v8c_retain(&controller,243);
    tbmt_read_begin();
    vq_wait(vs.first+at);
    tbmt_read_end();
    unsigned slot=vs_slot(expert);
    void *ram=at&1u ? (void *)hp_second : tbmd_packet();
    bool home=vs_home(slot,ordinal,&vs.packet)!=0;
    mr_join(home ? 4 : 3,home && mr_ready[slot]==expert,vs.packet.padded);
    packet_ready(&controller,ram,vs.packet.padded);
    if (owner==5) ++current.reads;
    vs.held=true;
    return ram;
}

/* The CPU reads only the scales that end each tile. Drop those lines, then let
 * the next PI read have the landing. */
static void vs_release(void)
{
    unsigned at=mr_wave.next-1u,ordinal=at%MRD_PACKETS;
    if (!vs.held || !MR_SP_JOINED) v8c_retain(&controller,244);
    unsigned id=mr_wave.slot_by_expert[mr_wave.batch[at/MRD_PACKETS]];
    if (mr_wave.released[id]&(1u<<ordinal)) v8c_retain(&controller,244);
    uint8_t *ram=at&1u ? hp_second : (uint8_t *)tbmd_packet();
    unsigned next=1;
    while (next<4 && sc_shapes[next].bytes!=vs.packet.padded) next++;
    if (next==4) v8c_retain(&controller,244);
    const struct sc_shape *s=&sc_shapes[next];
    for (unsigned tile=0;tile<s->tiles;tile++)
        for (unsigned j=s->offset;j<s->stride;j+=16) SC_LINE(ram+tile*s->stride+j);
    mr_wave.released[id]|=1u<<ordinal;
    vs.held=false;
    vq_release();
    vs_fill();
}

static void vs_end(void)
{
    struct v8_image_c *c=&controller;
    if (!vs.live || vs.held || vs.batch!=vs.count || mr_wave.next!=mr_wave.limit)
        v8c_retain(c,245);
    vq_drain();
    for (unsigned i=0;i<4;i++)
        if (v8c_peek(c,vs_guards[i])!=vs.guard[i]) v8c_retain(c,245);
    /* The small pages of the older readers lie inside these. */
    for (unsigned i=0;i<V8R_CREDITS;i++) {
        v8c_roll.guard[i][0]=v8c_peek(c,v8c_roll_source(i)-4u);
        v8c_roll.guard[i][1]=v8c_peek(c,v8c_roll_source(i)+V8R_SIZE);
    }
    struct vs_total now=vs_sample(),*t=&vs_total[rh.phase];
    t->cards+=now.cards-vs_mark.cards;
    t->packets+=now.packets-vs_mark.packets;
    t->late+=now.late-vs_mark.late;
    t->irqs+=now.irqs-vs_mark.irqs;
    t->kicks+=now.kicks-vs_mark.kicks;
    for (unsigned i=0;i<VQ_STALLS;i++) t->idle[i]+=now.idle[i]-vs_mark.idle[i];
    t->busy+=now.busy-vs_mark.busy;
    t->wait+=now.wait-vs_mark.wait;
    t->step+=now.step-vs_mark.step;
    vs.live=false;
}

static void vs_close(void)
{
    if (!vs.open) return;
    if (vs.live) v8c_retain(&controller,245);
    vq_resume();
    vq_close();
    vs.open=false;
}

static void vs_report(unsigned phases)
{
    for (unsigned i=1;i<=phases;i++) {
        const struct vs_total *t=&vs_total[i];
        debugf(TAG ",WAVEQ,i=%u,cards=%u,packets=%u,late=%u,irqs=%u,kicks=%u,busy=%llu,"
               "gap=%llu,card=%llu,landing=%llu,wait=%llu,step=%llu\n",
               i,(unsigned)t->cards,(unsigned)t->packets,(unsigned)t->late,(unsigned)t->irqs,
               (unsigned)t->kicks,(unsigned long long)t->busy,
               (unsigned long long)t->idle[VQ_EMPTY],(unsigned long long)t->idle[VQ_CARD],
               (unsigned long long)t->idle[VQ_LANDING],(unsigned long long)t->wait,
               (unsigned long long)t->step);
    }
}
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
