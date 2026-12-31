/* One reader for a whole decode token, in the order the RSP uses the packets:
 * each layer's attention bands, then every packet of its routed wave, at last
 * the output head. The CPU appends PI reads and card reads to the PI queue
 * (v8_image_c_queue.h), which starts them from the PI interrupt. Attention and
 * head need no routing, so they are appended right behind the wave before them.
 * In the prompt only the waves come through here.
 *
 * With VS_EARLY, vs_early() appends the first packets of guessed experts behind a
 * layer's attention, before its routing is known. The card pages are idle then, so
 * this takes no memory. Right guesses run first; vs_settle() drops the others.
 *
 * A card read joins neighbours on the card while they fit one page, so the original
 * layout and the read-order layout both work.
 *
 * Two 56 KB pages lie in the drained scratch window. Each of the others takes
 * the place of two neighbouring resident pairs of the lowest ranks (vs_slots),
 * whose guard words keep guarding it. */
#ifdef T64_READ_ORDER
enum { VS_SECTORS=256 };                /* one card read: VQ_ADMITTED */
#else
enum { VS_SECTORS=V8C_MAX };
#endif
#ifndef VS_JOIN
#define VS_JOIN 4       /* the most bands in one card read; joint_wave_build.py --bands */
#endif
enum { VS_PAGES=2+JV_LEN(vs_slots), VS_PAGE=57344, VS_WIDE=2*VS_PAGE, VS_LOW=0x12000800u, VS_HIGH=0x12010400u };
_Static_assert(VS_LOW+VS_PAGE<=V8C_CART+V8C_MAX*512u-4u &&
               VS_HIGH-4u>=V8C_CART+V8C_MAX*512u+4u &&
               VS_HIGH+VS_PAGE+4u<=0x12020000u,"wave pages overlap a guard");

#ifndef VS_EARLY
#define VS_EARLY 0
#endif
enum { VS_GUESSES=4 };
static struct {
    unsigned batch,band,page,used,count;    /* append position */
    unsigned layer;                         /* of the experts being appended */
    const unsigned char *order;             /* the experts */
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

static struct {
    bool open;                              /* the experts being appended are guesses */
    unsigned char guess[VS_GUESSES];
    unsigned right;                         /* bit k: guess k was right */
    uint32_t first;                         /* its first PI read */
    unsigned char owner[VQ_SLOTS],dead[VQ_SLOTS];
    struct { uint32_t prior,last,bytes; unsigned page,used; bool paged; } card[VQ_SLOTS];   /* state before a card read */
} ve;
static struct { uint32_t waves,right,kept,dropped,undone; } ve_total[JP_PHASES+1];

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

/* A decode token knows every expert's slot before its routing. */
static unsigned vs_place(unsigned expert)
{
    if (!ve.open) return vs_slot(expert);
    for (unsigned slot=mr_start[vs.layer];slot<mr_start[vs.layer+1];slot++)
        if (mr_reserved[slot]==expert) return slot;
    v8c_retain(&controller,247);
    return 0;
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
    return vo_first[vs.layer]+expert*vo_step[vs.layer]+p->offset/512u;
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
#ifndef VS_FIT
#define VS_FIT 65536u                   /* bytes of a block that packets use, and that the added blocks have */
#define VS_BYTES(n) (n)                 /* of a packet, those that are read */
#endif
#if VS_LANDINGS&(VS_LANDINGS-1)
/* 32 bits do not hold a whole number of these rings, so the position goes back by whole rings before it wraps. */
#ifndef VS_WRAP
#define VS_WRAP 0x40000000u
#endif
static void vs_unwind(void)
{
    if (vs.ring<VS_WRAP) return;
    /* What the queue holds may reach back this many rings, and a dropped guess returns there. */
    const uint32_t cut=(vs.ring/VS_RING-VQ_SLOTS*VS_BLOCK/VS_RING-1u)*VS_RING;
    vs.ring-=cut;
    for (unsigned i=0;i<VQ_SLOTS;i++) vs.from[i]-=cut;
}
#else
static void vs_unwind(void) {}
#endif

/* May the CPU take `bytes` at `ram` for a packet? */
static bool vs_landing(const void *ram,unsigned bytes)
{
    for (unsigned i=0;i<VS_LANDINGS+VS_HEADS;i++) {
#if VS_HEADS
        uintptr_t at=(uintptr_t)(i<VS_LANDINGS ? vs_block(i) : vs_heads[i-VS_LANDINGS].bytes);
#else
        uintptr_t at=(uintptr_t)vs_block(i);
#endif
        if ((uintptr_t)ram-at<VS_FIT && (uintptr_t)ram-at+bytes<=VS_FIT) return true;
    }
    return false;
}

static bool vs_pi(uint32_t source,uint32_t bytes,uint32_t ready)
{
    vs_unwind();
    uint32_t at=vq.pi_put,from=vs.ring;
    if (at-vq.released>=VQ_SLOTS) return false;     /* vs.from serves used packets too */
    /* A returned packet's place is free. Past VQ_SLOTS packets its start is no longer in the table. */
    if ((int32_t)(vq.released-vs.tail)>0) vs.tail=vq.released;
    bytes=VS_BYTES(bytes);
    if (from%VS_BLOCK+bytes>VS_FIT) from+=VS_BLOCK-from%VS_BLOCK;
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
        if (ve.open && vs.batch*MRD_PACKETS+vs.band>=VS_EARLY) return;
        unsigned expert=vs.order[vs.batch],slot=vs_place(expert);
        struct mrd_transfer p[VS_JOIN];
        if (!mrd_lookup(vs.layer,expert,vs.band,p)) v8c_retain(&controller,241);
        uint32_t home=vs_home(slot,vs.band,p),source=home,bytes=p[0].padded,ready=0;
        unsigned n=1;
        if (!home || mr_ready[slot]!=expert) {
            uint32_t room=VS_WIDE,after=0;
            if (VS_EARLY) {
                ve.card[VQ_AT(vq.sd_put)].page=vs.page;
                ve.card[VQ_AT(vq.sd_put)].used=vs.used;
                ve.card[VQ_AT(vq.sd_put)].prior=vs.prior;
                ve.card[VQ_AT(vq.sd_put)].paged=!home;
            }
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
                if (!mrd_lookup(vs.layer,expert,vs.band+n,p+n))
                    v8c_retain(&controller,241);
                if (vs_lba(expert,p+n)!=vs_lba(expert,p)+bytes/512u || bytes+p[n].padded>room ||
                    vs_home(slot,vs.band+n,p+n)!=(home ? home+bytes : 0)) break;
                bytes+=p[n].padded;
            }
            if (!home) {
                source=vs.source[vs.page]+vs.used;
                after=vs.prior;
                vs.used+=bytes;
                if (VS_EARLY) ve.card[VQ_AT(vq.sd_put)].last=vs.last[vs.page];
                vs.last[vs.page]=vq.pi_put+n;
            }
            if (!vq_sd(vs_lba(expert,p),bytes/512u,source,after)) v8c_retain(&controller,241);
            jvs_bytes+=bytes;
            if (VS_EARLY) ve.card[VQ_AT(vq.sd_put-1u)].bytes=bytes;
            ready=vq.sd_put;
        }
        for (unsigned i=0;i<n;i++) {
            if (ve.open) ve.owner[VQ_AT(vq.pi_put)]=(unsigned char)vs.batch;
            if (!vs_pi(source,p[i].padded,ready)) v8c_retain(&controller,241);
            source+=p[i].padded;
        }
        if ((vs.band+=n)==MRD_PACKETS) { vs.band=0; ++vs.batch; }
        vq_poll();
        if (vs.token && !ve.open && vs.batch==vs.count) {
            vs.dense_end+=vs.dense_end<RQ_BANDS ? RQ_BANDS/MRP_LAYERS : HP_COUNT;
            vs_fill_dense();
        }
    }
}

/* Packets of wrong guesses at the head of the queue give their landings back. */
static void vs_skip(bool wait)
{
    if (!VS_EARLY) return;
    while (vq.released!=vq.pi_put && ve.dead[VQ_AT(vq.released)] && (wait || vq.pi_done!=vq.released)) {
        vq_wait(vq.released);
        ve.dead[VQ_AT(vq.released)]=0;
        ++vs.first;
        vq_release();
    }
}

/* Is a decode token under way, with its last wave done? */
bool vs_early_open(void) { return VS_EARLY && vs.token && !vs.live && !ve.open && vs.dense==vs.dense_end; }

/* Start on the experts a layer will probably need, best guess first, behind its
 * attention. False: not now. */
bool vs_early(unsigned layer,const unsigned char *guess)
{
    if (!vs_early_open() || vs.held || layer>=MRP_LAYERS || vs.batch!=vs.count) return false;
    for (unsigned k=0;k<VS_GUESSES;k++) ve.guess[k]=guess[k];
    ve.open=true;
    ve.first=vq.pi_put;
    vs.layer=layer;
    vs.order=ve.guess;
    vs.count=VS_GUESSES;
    vs.batch=vs.band=0;
    VQ_EVENT(VR_FILL);
    vs_fill();
    VQ_EVENT(VR_CODE);
    return true;
}

/* The guesses that wait for this layer's routing; the plan must run them first. */
unsigned vs_guesses(unsigned layer,unsigned char *guess)
{
    if (!ve.open) return 0;
    if (layer!=vs.layer) v8c_retain(&controller,247);
    for (unsigned k=0;k<VS_GUESSES;k++) guess[k]=ve.guess[k];
    return VS_GUESSES;
}

static bool ve_dead(uint32_t i)
{
    bool dead=!(ve.right>>ve.owner[VQ_AT(i)]&1u);
    ve.dead[VQ_AT(i)]=dead;
    return dead;
}

/* The routing is known: keep what is right and was begun, and go on from there. */
static void vs_settle(void)
{
    struct v8_image_c *c=&controller;
    unsigned right=0;
    ve.right=0;
    for (unsigned k=0;k<VS_GUESSES;k++)
        for (unsigned j=0;j<vs.count;j++)
            if (mr_wave.batch[j]==ve.guess[k]) {
                /* The plan runs right guesses first, in the order of the guesses. */
                if (j!=right++) v8c_retain(c,247);
                ve.right|=1u<<k;
            }
    uint32_t put=vq.pi_put,cards=vq.sd_put;
    vq_cut(ve.first,ve_dead);
    uint32_t live=0;
    for (uint32_t i=ve.first;i!=vq.pi_put;++i) live+=!ve.dead[VQ_AT(i)];
    ve_total[rh.phase].waves++;
    ve_total[rh.phase].right+=right;
    ve_total[rh.phase].kept+=live;
    ve_total[rh.phase].dropped+=vq.pi_put-ve.first-live;
    ve_total[rh.phase].undone+=put-vq.pi_put;
    while (cards!=vq.sd_put) {
        unsigned at=VQ_AT(--cards);
        if (ve.card[at].paged) vs.last[vs.page]=ve.card[at].last;
        vs.page=ve.card[at].page;
        vs.used=ve.card[at].used;
        vs.prior=ve.card[at].prior;
        jvs_bytes-=ve.card[at].bytes;
    }
    if (put!=vq.pi_put) {
        vs.ring=vs.from[VQ_AT(vq.pi_put)];
        vs.tail=vq.pi[VQ_AT(vq.pi_put)].need;
    }
    ve.open=false;
    vs.first=ve.first;
    vs.batch=live/MRD_PACKETS;
    vs.band=live%MRD_PACKETS;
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
    vs_skip(true);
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
    vs_skip(false);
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
    if (vq.released!=(ve.open ? ve.first : vq.pi_put) || vs.dense!=vs.dense_end) v8c_retain(c,242);
    vs.live=true;
    vs.first=vq.pi_put;
    vs.batch=vs.band=0;
    if (ve.open) vs_settle();
    vs.layer=mr_wave.layer;
    vs.order=mr_wave.batch;
    vs_skip(false);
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
        const __typeof__(ve_total[0]) *e=&ve_total[i];
        if (VS_EARLY) debugf(TAG ",EARLY,i=%u,waves=%u,right=%u,kept=%u,dropped=%u,undone=%u\n",i,(unsigned)e->waves,
                             (unsigned)e->right,(unsigned)e->kept,(unsigned)e->dropped,(unsigned)e->undone);
    }
#ifdef V8C_ROLL_RETRY
    debugf(TAG ",SDRETRY,errors=%u,slow=%u,lba=%u,ticks=%u\n",
           (unsigned)v8r.errors,(unsigned)v8r.slow,(unsigned)v8r.lba,(unsigned)v8r.ticks);
#endif
}
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
