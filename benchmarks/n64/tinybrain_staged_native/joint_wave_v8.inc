/* One reader for a whole decode token, in the order the RSP uses the packets:
 * each layer's attention bands, then every packet of its routed wave, at last
 * the output head. The CPU appends PI reads and card reads to the PI queue
 * (v8_image_c_queue.h), which starts them from the PI interrupt. Attention and
 * head need no routing, so they are appended right behind the wave before them.
 * In the prompt only the waves come through here. A card read joins neighbours on the card while they fit one page, so
 * the original layout and the read-order layout both work.
 *
 * Two 56 KB pages lie in the drained scratch window. Each of the others takes
 * the place of two neighbouring resident pairs of the lowest ranks (vs_slots),
 * whose guard words keep guarding it. */
#ifdef T64_READ_ORDER
enum { VS_SECTORS=256 };                /* one card read: VQ_ADMITTED */
#else
enum { VS_SECTORS=V8C_MAX };
#endif
enum { VS_PAGES=2+JV_LEN(vs_slots), VS_PAGE=57344, VS_WIDE=2*VS_PAGE, VS_JOIN=4, VS_LOW=0x12000800u, VS_HIGH=0x12010400u };
_Static_assert(VS_LOW+VS_PAGE<=V8C_CART+V8C_MAX*512u-4u &&
               VS_HIGH-4u>=V8C_CART+V8C_MAX*512u+4u &&
               VS_HIGH+VS_PAGE+4u<=0x12020000u,"wave pages overlap a guard");

static struct {
    unsigned batch,band,page,used,count;    /* append position */
    uint32_t first,prior,last[VS_PAGES],source[VS_PAGES],size[VS_PAGES],guard[4];
    uint32_t ring,tail,from[VQ_SLOTS];      /* landings: next byte, oldest packet in them, starts */
    unsigned dense,dense_end;               /* attention, then head: append position */
    bool open,token,live,held;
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

static uint8_t *vs_block(unsigned i)
{
#if VS_LANDINGS>2
    if (i>1) return vs_more[i-2].bytes;
#endif
    return i ? (uint8_t *)hp_second : (uint8_t *)tbmd_packet();
}

/* The landings are one ring of bytes, so small packets share a block of 64 KB;
 * a packet that does not fit the rest of a block starts the next one. */
enum { VS_BLOCK=65536, VS_RING=VS_LANDINGS*VS_BLOCK };
_Static_assert(!(VS_LANDINGS&(VS_LANDINGS-1)),"the ring's position wraps at 32 bits");

/* May the CPU take `bytes` at `ram` for a packet? */
static bool vs_landing(const void *ram,unsigned bytes)
{
    for (unsigned i=0;i<VS_LANDINGS+VS_HEADS;i++) {
#if VS_HEADS
        uintptr_t at=(uintptr_t)(i<VS_LANDINGS ? vs_block(i) : vs_heads[i-VS_LANDINGS].bytes);
#else
        uintptr_t at=(uintptr_t)vs_block(i);
#endif
        if ((uintptr_t)ram-at<VS_BLOCK && (uintptr_t)ram-at+bytes<=VS_BLOCK) return true;
    }
    return false;
}

static bool vs_pi(uint32_t source,uint32_t bytes,uint32_t ready)
{
    uint32_t at=vq.pi_put,from=vs.ring;
    if (at-vq.released>=VQ_SLOTS) return false;     /* vs.from serves used packets too */
    if (from%VS_BLOCK+bytes>VS_BLOCK) from+=VS_BLOCK-from%VS_BLOCK;
    /* Every packet that starts below from+bytes-VS_RING must be released first. */
    while (vs.tail!=at && (int32_t)(from+bytes-VS_RING-vs.from[VQ_AT(vs.tail)])>0) ++vs.tail;
    uint8_t *ram=vs_block(from%VS_RING/VS_BLOCK)+from%VS_BLOCK;
    if (!vq_pi(ram,source,bytes,ready,vs.tail)) return false;
    vs.from[VQ_AT(at)]=from;
    vs.ring=from+bytes;
    return true;
}

#if VS_HEADS
/* Output blocks that stay in RDRAM, spread evenly. The first token's PI read
 * puts them there. */
enum { VS_HEAD_STEP=HP_COUNT/VS_HEADS };
static uint8_t *vs_head_home(unsigned i)
{
    unsigned k=i/VS_HEAD_STEP;
    return i%VS_HEAD_STEP==VS_HEAD_STEP/2 && k<VS_HEADS ? vs_heads[k].bytes : NULL;
}
static bool vs_head_ready;
#else
enum { vs_head_ready=0 };
static inline uint8_t *vs_head_home(unsigned i) { (void)i; return NULL; }
#endif

/* Attention and head bands lie in cartridge memory; a few attention bands stay
 * in RDRAM and need no read. False: the queue is full. */
static bool vs_fill_dense(void)
{
    for (;vs.dense<vs.dense_end;++vs.dense) {
        if (vs.dense<RQ_BANDS && jpk_by_index[vs.dense]) continue;
        const struct jvt_packet *p=vs.dense<RQ_BANDS ? jvt_attn_keys+vs.dense :
                                   jvt_head_keys+(vs.dense-RQ_BANDS);
        uint8_t *home=vs.dense<RQ_BANDS ? NULL : vs_head_home(vs.dense-RQ_BANDS);
        if (home && vs_head_ready) continue;
        if (home) {
            uint32_t at=vq.pi_put;
            if (at-vq.released>=VQ_SLOTS || !vq_pi(home,p->source,p->bytes,0,0)) return false;
            vs.from[VQ_AT(at)]=vs.ring;
        } else if (!vs_pi(p->source,p->bytes,0)) return false;
        vq_poll();
    }
    return true;
}

/* Append as much as is known and the queue has room for. */
static void vs_fill(void)
{
    if (!vs_fill_dense()) return;
    while (vs.batch<vs.count) {
        if (vq.pi_put-vq.released>VQ_SLOTS-VS_JOIN || vq.sd_put-vq.sd_posted>=VQ_SLOTS) return;
        unsigned expert=mr_wave.batch[vs.batch],slot=vs_slot(expert);
        struct mrd_transfer p[VS_JOIN];
        if (!mrd_lookup(mr_wave.layer,expert,vs.band,p)) v8c_retain(&controller,241);
        uint32_t home=vs_home(slot,vs.band,p),source=home,bytes=p[0].padded,ready=0;
        unsigned n=1;
        if (!home || mr_ready[slot]!=expert) {
            uint32_t room=VS_WIDE,after=0;
            if (!home) {
                if (vs.used+bytes>vs.size[vs.page]) {
                    vs.page=(vs.page+1)%VS_PAGES;
                    vs.prior=vs.last[vs.page];
                    vs.used=0;
                }
                room=vs.size[vs.page]-vs.used;
            }
            if (room>VS_SECTORS*512u) room=VS_SECTORS*512u;
            for (;n<VS_JOIN && vs.band+n<MRD_PACKETS;n++) {
                if (!mrd_lookup(mr_wave.layer,expert,vs.band+n,p+n))
                    v8c_retain(&controller,241);
                if (vs_lba(expert,p+n)!=vs_lba(expert,p)+bytes/512u || bytes+p[n].padded>room ||
                    vs_home(slot,vs.band+n,p+n)!=(home ? home+bytes : 0)) break;
                bytes+=p[n].padded;
            }
            if (!home) {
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
            if (!vs_pi(source,p[i].padded,ready)) v8c_retain(&controller,241);
            source+=p[i].padded;
        }
        if ((vs.band+=n)==MRD_PACKETS) { vs.band=0; ++vs.batch; }
        vq_poll();
        if (vs.token && vs.batch==vs.count) {
            vs.dense_end+=vs.dense_end<RQ_BANDS ? RQ_BANDS/MRP_LAYERS : HP_COUNT;
            vs_fill_dense();
        }
    }
}

static const uint32_t vs_guards[4]={VS_LOW-4u,VS_LOW+VS_PAGE,VS_HIGH-4u,VS_HIGH+VS_PAGE};

/* No other reader holds a ticket. */
static void vs_start(void)
{
    struct v8_image_c *c=&controller;
    if (vs.live || vs.held || vs.token || !MR_SP_JOINED) v8c_retain(c,242);
    jvs_boundary();
    if (!vs.open) {
        vs.source[0]=VS_LOW;
        vs.source[1]=VS_HIGH;
        vs.size[0]=vs.size[1]=VS_PAGE;
        for (unsigned i=0;i<JV_LEN(vs_slots);i++) {
            unsigned slot=vs_slots[i];
            if (mf_length[slot] || mf_down[slot].base || mr_size[slot]!=VS_WIDE)
                v8c_retain(c,242);
            vs.source[2+i]=mr_base[slot];
            vs.size[2+i]=VS_WIDE;
        }
        vs.used=VS_WIDE;
        vs.page=VS_PAGES-1;
    }
    for (unsigned i=0;i<4;i++) vs.guard[i]=v8c_peek(c,vs_guards[i]);
    /* From here on the reader keeps both landings free of cached lines. */
    data_cache_writeback_invalidate_all();
    sc_previous[0]=sc_previous[1]=0;
    if (vs.open) vq_resume(); else vq_open(c);
    vs.open=true;
    vs_mark=vs_sample();
}

static void vs_stop(void)
{
    struct v8_image_c *c=&controller;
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
}

/* Between the waves of a token the queue keeps PI, so the slots' guard words
 * wait for the session's end. */
static bool vs_running(void) { return vs.token; }

/* Packets are used in queue order, one at a time. */
static void *vs_take(void)
{
    if (vs.held || !MR_SP_JOINED) v8c_retain(&controller,243);
    vq_wait(vq.released);
    VQ_EVENT(VR_TAKE);
    vs.held=true;
    return vq.pi[VQ_AT(vq.released)].ram;
}

/* The CPU reads only the scales that end each tile. Drop those lines, then let
 * the next PI read have the landing. */
static void vs_give(unsigned bytes)
{
    if (!vs.held || !MR_SP_JOINED) v8c_retain(&controller,244);
    VQ_EVENT_GIVE();
    VQ_EVENT(VR_GIVE);
    uint8_t *ram=vq.pi[VQ_AT(vq.released)].ram;
    unsigned next=1;
    while (next<JV_LEN(sc_shapes) && sc_shapes[next].bytes!=bytes) next++;
    if (next==JV_LEN(sc_shapes)) v8c_retain(&controller,244);
    const struct sc_shape *s=&sc_shapes[next];
    for (unsigned tile=0;tile<s->tiles;tile++)
        for (unsigned j=s->offset;j<s->stride;j+=16) SC_LINE(ram+tile*s->stride+j);
    vs.held=false;
    vq_release();
    VQ_EVENT(VR_FILL);
    vs_fill();
    VQ_EVENT(VR_CODE);
}

/* Routing is done. */
static void vs_begin(void)
{
    struct v8_image_c *c=&controller;
    if (!mr_wave.active || mr_wave.next || vs.live || vs.held || !MR_SP_JOINED)
        v8c_retain(c,242);
    vs.count=mr_wave.limit/MRD_PACKETS;
    if (!vs.token) {
        vs_start();
        for (unsigned i=0;i<vs.count;i++) mr_guard(c,vs_slot(mr_wave.batch[i]),true);
    }
    if (vq.released!=vq.pi_put || vs.dense!=vs.dense_end) v8c_retain(c,242);
    vs.live=true;
    vs.first=vq.pi_put;
    vs.batch=vs.band=0;
    mr_wave.started=true;
    VQ_EVENT(VR_ROUTED);
    vs_fill();
    VQ_EVENT(VR_CODE);
}

static const void *vs_read(unsigned expert,unsigned ordinal)
{
    unsigned at=mr_wave.next;
    if (!vs.live || at>=mr_wave.limit || at%MRD_PACKETS!=ordinal || vs.first+at!=vq.released ||
        mr_wave.batch[at/MRD_PACKETS]!=expert ||
        !mrd_lookup(mr_wave.layer,expert,ordinal,&vs.packet) ||
        owner!=(vs.packet.role==MRD_DOWN ? 7u : 5u)) v8c_retain(&controller,243);
    tbmt_read_begin();
    void *ram=vs_take();
    tbmt_read_end();
    unsigned slot=vs_slot(expert);
    bool home=vs_home(slot,ordinal,&vs.packet)!=0;
    mr_join(home ? 4 : 3,home && mr_ready[slot]==expert,vs.packet.padded);
    packet_ready(&controller,ram,vs.packet.padded);
    if (owner==5) ++current.reads;
    return ram;
}

static void vs_release(void)
{
    unsigned at=mr_wave.next-1u,ordinal=at%MRD_PACKETS;
    unsigned id=mr_wave.slot_by_expert[mr_wave.batch[at/MRD_PACKETS]];
    if (!vs.live || (mr_wave.released[id]&(1u<<ordinal))) v8c_retain(&controller,244);
    mr_wave.released[id]|=1u<<ordinal;
    vs_give(vs.packet.padded);
}

static void vs_end(void)
{
    if (!vs.live || vs.held || vs.batch!=vs.count || mr_wave.next!=mr_wave.limit)
        v8c_retain(&controller,245);
    vs.live=false;
    if (!vs.token) vs_stop();
}

/* Attention and head of a decode token. */
static bool vs_attention(unsigned layer,unsigned role,unsigned requests)
{
    if (rh.phase<2) return false;
    if (owner!=3 || layer>=MRP_LAYERS || role>=4 || rq.filled!=RQ_BANDS || vs.live || vs.held ||
        !requests || requests>RQ_BANDS-rq.visited) v8c_retain(&controller,243);
    if (!rq.visited) {
        vs_start();
        vs.dense=0;
        vs.dense_end=RQ_BANDS/MRP_LAYERS;
        vs.batch=vs.count=0;
        vs.token=true;
        VQ_EVENT(VR_FILL);
        vs_fill();
        VQ_EVENT(VR_CODE);
    }
    if (!vs.token || rq.visited+requests>vs.dense_end) v8c_retain(&controller,243);
    return true;
}

static const void *vs_dense(const struct jvt_packet *p,uint8_t *home)
{
    if (!vs.token || vs.live) v8c_retain(&controller,243);
    tbmt_read_begin();
    void *ram=home ? home : vs_take();
    tbmt_read_end();
    /* The close check counts one controller call for each of these. */
    ++controller.calls;
    ++controller.armed;
    ++controller.restored;
    packet_ready(&controller,ram,p->bytes);
    return ram;
}

static const void *vs_attention_read(void)
{
    const struct jvt_packet *p=jvt_attn_keys+rq.visited;
    struct jv_counts *counts=&jva_counts[rh.phase].traffic;
    if (rq.visited>=RQ_BANDS || owner!=3) v8c_retain(&controller,243);
    const struct jpk_band *band=jpk_find(p->lba,p->source,p->bytes);
    ++rq.visited;
    ++rq.hits;
    rq.hit_bytes+=p->bytes;
    if (band) {
        if (jpk_active || !jpk_ready[band-jpk_bands] || !jpk_guard(band,false))
            v8c_retain(&controller,243);
        jpk_active=band;
        jpk_kind=JPK_HIT;
        VQ_EVENT(VR_RESIDENT);
        return jpk_addr(band);
    }
    jva_counts[rh.phase].bytes+=p->bytes;
    ++counts->pi;
    ++counts->join;
    ++counts->use;
    if (vq.released&1u) ++counts->slot1; else ++counts->slot0;
    return vs_dense(p,NULL);
}

static void vs_attention_release(void)
{
    if (jpk_active) {
        VQ_EVENT_GIVE();
        jpk_release();
        VQ_EVENT(VR_CODE);
        return;
    }
    ++jva_counts[rh.phase].traffic.release;
    vs_give(jvt_attn_keys[rq.visited-1u].bytes);
}

static const void *vs_head_read(unsigned i)
{
    if (i!=rh.visited || i>=HP_COUNT || owner!=9) v8c_retain(&controller,243);
    rh_publish(true,jvt_head_keys[i].bytes);
    uint8_t *home=vs_head_ready ? vs_head_home(i) : NULL;
    if (home) VQ_EVENT(VR_RESIDENT);
    return vs_dense(jvt_head_keys+i,home);
}

static void vs_head_release(void)
{
    unsigned i=rh.visited-1u;
    if (vs_head_ready && vs_head_home(i)) {
        VQ_EVENT_GIVE();
        VQ_EVENT(VR_CODE);
        return;
    }
    vs_give(jvt_head_keys[i].bytes);
}

/* The token's last packet is used. */
static void vs_head_end(void)
{
    if (!vs.token || vs.live || vs.held || vs.dense!=RQ_BANDS+HP_COUNT ||
        rq.visited!=RQ_BANDS || rh.visited!=HP_COUNT) v8c_retain(&controller,245);
    vs.token=false;
    vs_stop();
#if VS_HEADS
    vs_head_ready=true;
#endif
}

static void vs_close(void)
{
    if (!vs.open) return;
    if (vs.live || vs.token) v8c_retain(&controller,245);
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
#ifdef V8C_ROLL_RETRY
    debugf(TAG ",SDRETRY,errors=%u,slow=%u,lba=%u,ticks=%u\n",
           (unsigned)v8r.errors,(unsigned)v8r.slow,(unsigned)v8r.lba,(unsigned)v8r.ticks);
#endif
}
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
