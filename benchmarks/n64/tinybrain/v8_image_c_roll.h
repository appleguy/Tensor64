#ifndef T64_V8_IMAGE_C_ROLL_H
#define T64_V8_IMAGE_C_ROLL_H
#if defined(V8C_ROLL_PLANNED) && (!defined(V8C_ROLL_SESSION) || !defined(V8C_ROLL_PREFETCH))
#error "Generated queues require the drained handback session and explicit landing grants"
#endif
#ifndef V8R_CREDITS
#define V8R_CREDITS 4u
#elif V8R_CREDITS != 4 && (V8R_CREDITS != 8 || !defined(V8C_ROLL_PLANNED))
#error "Eight credits require a generated session with explicit guarded pages"
#endif
/* Guarded LIST only. Include after Image C, ahead, head PI and any pages
 * adapter. The caller exclusively owns the descriptor ring and cart scratch,
 * checks each bypass against its live manifest, and holds the primary packet
 * through all SP DMA and CPU folds. No MCU SD until finish. A SESSION
 * guest can switch to singleton fills and resident PI at a drained prefix. */
#ifndef V8C_ROLL_RAM
extern void *tbmd_packet(void);
#define V8C_ROLL_RAM tbmd_packet()
#endif

enum {
    V8R_RING=0x1fff0800u, V8R_TAIL=0x1fff0054u, V8R_BASE=0x12000800u,
    V8R_STEP=0x8000u, V8R_SIZE=0x7000u, V8R_ON=0x80000000u, V8R_BUSY=0x8000u,
#if defined(V8C_ROLL_STEP5R2_PHASE4) && V8C_ROLL_STEP5R2_PHASE4
#ifndef V8C_ROLL_PLANNED
#error "step5r2 phase 4 requires a planned rolling session"
#endif
    /* Volatile LIST selection. Check the rate echo before the first TAIL
     * and at every prefix, including the exact drain before OFF. */
    V8R_START=0x5d415353u, V8R_ECHO=0x80400000u,
    V8R_LIVE=V8R_ON|V8R_BUSY|0x0fc00000u, V8R_OFF_MASK=0xffc08000u
#else
    V8R_START=0x5353u, V8R_ECHO=V8R_ON,
    V8R_LIVE=V8R_ON|V8R_BUSY, V8R_OFF_MASK=0xf0008000u
#endif
};
_Static_assert(V8C_MAX==128 && V8R_BASE-4>V8C_CART &&
    V8R_BASE+V8R_STEP+V8R_SIZE+4<V8C_CART+65536 &&
    V8R_BASE+2*V8R_STEP-4>V8C_CART+65536 &&
    V8R_BASE+3*V8R_STEP+V8R_SIZE+4<=0x12020000u,"LIST pages or guards overlap");

struct v8c_roll_page {
    uint32_t key,lba,sectors,seq;
    bool ready;
};
#ifdef V8C_ROLL_SPLIT
#ifndef V8C_ROLL_PLANNED
#error "Split fills require checked session tickets"
#endif
/* Optional planned cache actions replace legacy preparation and accounting.
 * Both accept const struct v8c_roll_transfer *, own line-exclusive lease and
 * ticket validation, and return true only after the cache barrier. */
#if defined(V8C_SPLIT_PRE_WRITE) != defined(V8C_SPLIT_POST_WRITE)
#error "Split cache actions require both write boundaries"
#endif
#if defined(V8C_SPLIT_PRE_WRITE) && (defined(V8C_SPLIT_PREPARE) || defined(V8C_SPLIT_ACCOUNT))
#error "Select either planned cache actions or legacy split preparation"
#endif
struct v8c_roll_transfer {
    uint32_t key,lba,sectors,source;
    void *ram;
};
#endif
#ifdef V8C_ROLL_PREFETCH
/* The guest validates each live manifest entry. The controller binds a
 * nonzero ticket to an exact extent, guarded page and private RAM base.
 * A restored PI frees the page. Only a consumer release frees the RAM. */
struct v8c_roll_grant {
    void *base;
    uint32_t bytes,key;
};
#endif
struct v8c_roll_state {
    struct v8_image_c *owner;
    struct v8c_roll_page pages[V8R_CREDITS];
    void *ram;
    uint32_t guard[V8R_CREDITS][2],epoch,posted,head,joined,pending_page;
    uint64_t setup,publish,wait,close,settle;
#ifdef V8C_ROLL_SESSION
    uint32_t refreshed,refreshes,singletons,serial_lba,serial_sectors,serial_source;
    uint64_t serial_select,serial_wait;
#ifdef V8C_ROLL_PLANNED
    void *planned_ram;
    bool closed;
#ifdef V8C_ROLL_SPLIT
    struct v8c_roll_transfer next,held;
    bool ready;
    uint32_t cache_code,cache_cost;
#endif
#endif
#endif
#ifdef V8C_ROLL_PREFETCH
    struct v8c_roll_grant grant[2];
    uint32_t issued,busy;
    uint64_t span,pi_wait;
#endif
};
static struct v8c_roll_state v8c_roll;

static inline bool v8c_roll_pending(void) { return v8c_roll.ram!=NULL; }
static inline uint32_t v8c_roll_source(unsigned page) { return V8R_BASE+page*V8R_STEP; }
#if V8R_CREDITS == 8
_Static_assert(sizeof v8r_sources / sizeof v8r_sources[0] == V8R_CREDITS, "missing explicit page LUT");
#endif

#ifdef V8C_ROLL_SPLIT
static inline bool v8c_roll_split_owned(void)
{
    return v8c_roll.next.key || v8c_roll.held.key;
}
#endif

static inline void v8c_roll_check_idle(struct v8_image_c *c)
{
    if (v8c_roll.owner!=c || v8c_roll.epoch!=c->epoch || v8c_roll_pending() ||
        v8c_hp_pending() || v8c_ahead_pending()
#ifdef V8C_ROLL_SESSION
        || v8c_roll.serial_sectors
#endif
#ifdef T64_V8_IMAGE_C_PAGES_H
        || v8c_pages.owner
#endif
        ) v8c_retain(v8c_roll.owner ? v8c_roll.owner : c,250);
    v8c_ahead_check(c);
}

static inline void v8c_roll_check(struct v8_image_c *c)
{
#ifdef V8C_ROLL_SPLIT
    if (v8c_roll_split_owned()) v8c_retain(v8c_roll.owner,270);
#endif
    v8c_roll_check_idle(c);
}

#ifdef V8C_ROLL_PREFETCH
static inline bool v8c_roll_valid_ram(void *base,uint32_t bytes)
{
    return base && bytes && bytes<=V8C_MAX*512u && !(bytes&15u) &&
        v8c_landing(base,bytes);
}

/* Pass NULL,0 for a single landing. Grants stay fixed across batches. */
static inline void v8c_roll_begin_pi(struct v8_image_c *c,void *a,uint32_t na,
                                     void *b,uint32_t nb)
#else
static inline void v8c_roll_begin(struct v8_image_c *c)
#endif
{
    uint32_t start=v8c_clock();
    if (v8c_roll.owner) v8c_retain(v8c_roll.owner,250);
#ifdef V8C_ROLL_PLANNED
    if (v8c_roll.closed) v8c_retain(c,266);
#endif
    v8c_roll=(struct v8c_roll_state){.owner=c,.epoch=c->epoch};
#ifdef V8C_ROLL_PREFETCH
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    if (!v8c_roll_valid_ram(a,na) || (!b && nb) ||
        (b && (!v8c_roll_valid_ram(b,nb) || (x<=y ? y-x<na : x-y<nb))))
        v8c_retain(c,250);
    v8c_roll.grant[0]=(struct v8c_roll_grant){a,na,0};
    v8c_roll.grant[1]=(struct v8c_roll_grant){b,nb,0};
#endif
    v8c_roll_check(c);
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b00 || (v8c_peek(c,V8C_LIST)&V8R_LIVE))
        v8c_retain(c,251);
    for (unsigned i=0;i<V8R_CREDITS;i++) {
        uint32_t a=v8c_roll_source(i);
        v8c_roll.guard[i][0]=v8c_peek(c,a-4);
        v8c_roll.guard[i][1]=v8c_peek(c,a+V8R_SIZE);
    }
    v8c_poke(c,V8C_MODE,0x53430006);
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b06) v8c_retain(c,251);
#ifdef V8C_ROLL_SESSION
    v8c_roll.refreshed=start;
#endif
    v8c_poke(c,V8C_LIST,V8R_START);
    if (v8c_peek(c,V8C_LIST)!=V8R_ECHO || c->epoch!=sc64aux_pi_reset_count())
        v8c_retain(c,251);
    v8c_roll.setup=v8c_clock()-start;
    c->select_ticks+=v8c_roll.setup;
}

/* Unwrap the completed prefix against the previous observation. A stale
 * backward HEAD cannot fit between head and posted (at most four jobs). */
static inline void v8c_roll_observe(struct v8_image_c *c,uint32_t need,bool drain)
{
    uint32_t start=v8c_clock(),tail=v8c_roll.posted&63u;
    for (;;) {
        uint32_t raw=v8c_peek(c,V8C_LIST);
        uint32_t head=v8c_roll.head+(((raw>>16)-v8c_roll.head)&63u);
        /* LIST[27:24] is the live sequencer state, not an error. */
        if ((raw&~0x0f3f8000u)!=(V8R_ECHO|tail) || head>v8c_roll.posted ||
            sc64aux_pi_reset_count()!=v8c_roll.epoch || v8c_clock()-start>TICKS_FROM_MS(1000))
            v8c_retain(c,252);
        v8c_roll.head=head;
        if (drain ? raw==(V8R_ECHO|(tail<<16)|tail) : head>=need) return;
    }
}

/* One descriptor and one HEAD credit per destination, including when
 * guarded s33 carries CMD18 over an already published successor. */
static inline void v8c_roll_post(struct v8_image_c *c,uint32_t lba,uint32_t sectors,
                                 uint32_t source,bool hint)
{
    uint32_t a=V8R_RING+16*(v8c_roll.posted&63u);
    v8c_poke(c,a,((sectors-1)<<4)|5u|(hint ? 0x1000u : 0u));
    v8c_poke(c,a+4,source-0x10000000u);
    v8c_poke(c,a+8,sectors*512u);
    v8c_poke(c,a+12,lba);
    v8c_poke(c,V8R_TAIL,(++v8c_roll.posted)&63u);
    ++c->stages;
}

#ifdef V8C_ROLL_SESSION
/* Mode 6 expires in 2^30 cartridge clocks. Never rearm a lost mode. */
static inline void v8c_roll_refresh(struct v8_image_c *c,uint32_t now)
{
    if (now-v8c_roll.refreshed<TICKS_FROM_MS(4000)) return;
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b06) v8c_retain(c,259);
    v8c_poke(c,V8C_MODE,0x53430006);
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b06 || sc64aux_pi_reset_count()!=c->epoch)
        v8c_retain(c,259);
    v8c_roll.refreshed=now;
    ++v8c_roll.refreshes;
}

/* No rolling ticket can survive a switch to a different reader. The
 * singleton slot and detached resident controller exclude one another. */
static inline void v8c_roll_drained(struct v8_image_c *c)
{
#ifdef V8C_ROLL_PREFETCH
    if (v8c_roll.grant[0].key || v8c_roll.grant[1].key) v8c_retain(c,260);
#endif
    if (v8c_roll.posted!=v8c_roll.joined) v8c_retain(c,260);
    v8c_roll_observe(c,v8c_roll.posted,true);
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b06) v8c_retain(c,259);
    v8c_roll_refresh(c,v8c_clock());
}

static inline void v8c_roll_boundary(struct v8_image_c *c)
{
    v8c_roll_check(c);
    v8c_roll_drained(c);
}

static inline void v8c_roll_restored(struct v8_image_c *c)
{
    if (v8c_roll.owner!=c || v8c_roll.epoch!=c->epoch ||
        v8c_tuple()!=V8C_BOOT || c->last_mode>>16!=0x5b06 ||
        v8c_roll_pending() || c->failure || c->armed!=c->calls+1 ||
        c->restored!=c->calls) v8c_retain(c,261);
#if defined(V8C_ROLL_CONTINUE) && V8C_ROLL_CONTINUE
    if (v8c_hp_pending() && v8c_hp.expert_phase && v8c_roll.joined!=v8c_roll.posted) {
        v8c_roll_observe(c,0,false);
        return;
    }
#endif
    v8c_roll_observe(c,v8c_roll.posted,true);
}

/* Native scratch deliberately overlays the first two drained pages. Check
 * the old guards before reuse. Only words inside the exact new DMA span
 * can become new baselines. The outer allocation guards never move. */
static inline void v8c_roll_scratch(struct v8_image_c *c,uint32_t replaced)
{
    if (v8c_peek(c,V8C_CART-4)!=c->guard[0] ||
        v8c_peek(c,V8C_CART+V8C_MAX*512u)!=c->guard[1]) v8c_retain(c,262);
    for (unsigned page=0;page<2;page++) {
        for (unsigned side=0;side<2;side++) {
            uint32_t base=v8c_roll_source(page);
            uint32_t a=side ? base+V8R_SIZE : base-4;
            uint32_t word=v8c_peek(c,a);
            if (a-V8C_CART<replaced) v8c_roll.guard[page][side]=word;
            else if (word!=v8c_roll.guard[page][side]) v8c_retain(c,262);
        }
    }
}

#ifdef V8C_ROLL_PLANNED
/* A compound queue action owns one whole singleton until the matching PI
 * restores. Reuse the serial reservation so a second grant, split PI, ring
 * post, phase boundary or handback cannot pass an unclaimed action. */
static inline void v8c_roll_fill(struct v8_image_c *c,uint32_t lba,uint32_t sectors,
                                 uint32_t source,void *ram)
{
    v8c_roll_check(c);
    if (v8c_roll.posted!=v8c_roll.joined || v8c_roll.grant[0].key ||
        v8c_roll.grant[1].key || !v8c_admitted(lba,sectors) ||
        !ram || !v8c_landing(ram,sectors*512u) ||
        (source==V8C_CART)!=(lba<V8C_PACKED_FIRST))
        v8c_retain(c,267);
    v8c_roll.serial_lba=lba;
    v8c_roll.serial_sectors=sectors;
    v8c_roll.serial_source=source;
    v8c_roll.planned_ram=ram;
}

static inline void v8c_roll_native(struct v8_image_c *c,uint32_t lba,uint32_t sectors,
                                   void *ram)
{
    v8c_roll_fill(c,lba,sectors,V8C_CART,ram);
}
#endif

/* Caller has resolved the file, exact owner, slot and fill state via
 * rh/rq/mr_address. Replace I+s, retaining the caller's PI/cache path.
 * A singleton owns the entire source until its matching restored join. */
static inline void v8c_roll_serial_begin(struct v8_image_c *c,uint32_t lba,
                                         uint32_t sectors,uint32_t source,bool hit
#ifdef V8C_ROLL_PLANNED
                                         ,void *ram
#endif
                                         )
{
    uint32_t t=v8c_clock();
#ifdef V8C_ROLL_PLANNED
    if (v8c_roll.owner!=c || hit || !ram || v8c_roll.planned_ram!=ram ||
        v8c_roll.serial_lba!=lba || v8c_roll.serial_sectors!=sectors ||
        v8c_roll.serial_source!=source) v8c_retain(c,268);
    v8c_roll.planned_ram=NULL;
    v8c_roll.serial_sectors=0;
#endif
    v8c_roll_boundary(c);
    bool scratch=source==V8C_CART;
    if (!v8c_admitted(lba,sectors) || (source&511u) ||
        (scratch ? hit || lba>=V8C_PACKED_FIRST :
         lba<V8C_PACKED_FIRST || source<0x10100004u ||
         source>0x13800000u-4u-sectors*512u ||
         (source<0x12020000u && source+sectors*512u>0x12000000u)))
        v8c_retain(c,263);
    v8c_roll.serial_source=source;
    v8c_roll.serial_lba=lba;
    v8c_roll.serial_sectors=sectors;
    if (scratch) v8c_roll_scratch(c,0);
    if (!hit) {
        v8c_roll_post(c,lba,sectors,source,false);
        ++v8c_roll.singletons;
    }
    uint32_t selected=v8c_clock();
    c->select_ticks+=selected-t;
    v8c_roll.serial_select+=selected-t;
    if (!hit) {
        v8c_roll_observe(c,v8c_roll.posted,true);
        uint32_t elapsed=v8c_clock()-selected;
        c->sd_ticks+=elapsed;
        v8c_roll.serial_wait+=elapsed;
        if (scratch) v8c_roll_scratch(c,sectors*512u);
    }
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b06) v8c_retain(c,259);
}

static inline void v8c_roll_serial_end(struct v8_image_c *c,uint32_t lba,
                                       uint32_t sectors,uint32_t source)
{
    if (!sectors || v8c_roll.serial_sectors!=sectors || v8c_roll.serial_lba!=lba ||
        v8c_roll.serial_source!=source || v8c_hp_pending()) v8c_retain(c,264);
    v8c_roll_restored(c);
    v8c_roll.joined=v8c_roll.posted;
    v8c_roll.serial_sectors=0;
}
#endif

static inline void v8c_roll_submit_next(struct v8_image_c *c,uint32_t key,uint32_t lba,
                                        uint32_t sectors,unsigned page,
                                        uint32_t next_lba,uint32_t next_sectors)
{
    uint32_t t=v8c_clock(),seq=v8c_roll.posted;
    v8c_roll_check(c);
#ifdef V8C_ROLL_PLANNED
    /* tick-session-v1 selects hint=false. Adjacency is not permission. */
    if (next_lba || next_sectors) v8c_retain(c,269);
#endif
#ifdef V8C_ROLL_PREFETCH
    /* Page ownership comes from the checked action stream. Batch length and
     * queue depth are independent. The physical aperture still bounds DMA. */
    if (!key || page>=V8R_CREDITS || v8c_roll.pages[page].key || seq-v8c_roll.joined>=V8R_CREDITS ||
        key==v8c_roll.grant[0].key || key==v8c_roll.grant[1].key ||
        !sectors || sectors>V8R_SIZE/512u ||
#else
    uint32_t band=key&255u;
    if (page!=(seq&3u) || v8c_roll.pages[page].key || seq-v8c_roll.joined>=V8R_CREDITS ||
        !(key>>24) || (key>>24)>4 || ((key>>16)&255u)>=12 || ((key>>8)&255u)>=24 ||
        band>=28 || (band<16 ? sectors!=56 : (sectors!=37 && sectors!=53)) ||
#endif
        lba<V8C_PACKED_FIRST || !v8c_admitted(lba,sectors))
        v8c_retain(c,253);
    for (unsigned i=0;i<V8R_CREDITS;i++) if (v8c_roll.pages[i].key==key) v8c_retain(c,253);
    v8c_roll_observe(c,0,false);
#ifdef V8C_ROLL_SESSION
    v8c_roll_refresh(c,t);
#endif
    v8c_roll.pages[page]=(struct v8c_roll_page){key,lba,sectors,seq,false};
    /* The caller supplies the next live job, never a proposed wider read.
     * The FPGA checks the actual next descriptor and the last-block hold. */
    bool hint=sectors>1 && next_sectors>1 && next_sectors<=V8R_SIZE/512u &&
              lba+sectors==next_lba && v8c_admitted(next_lba,next_sectors);
    v8c_roll_post(c,lba,sectors,v8c_roll_source(page),hint);
    uint32_t cost=v8c_clock()-t;
    c->select_ticks+=cost;
    v8c_roll.publish+=cost;
}

static inline void v8c_roll_submit(struct v8_image_c *c,uint32_t key,uint32_t lba,
                                   uint32_t sectors,unsigned page)
{
    v8c_roll_submit_next(c,key,lba,sectors,page,0,0);
}

static inline struct v8c_roll_page *v8c_roll_match(struct v8_image_c *c,uint32_t key,
                                                   uint32_t lba,uint32_t sectors,unsigned page)
{
    if (!key || page>=V8R_CREDITS || v8c_roll.owner!=c) v8c_retain(c,254);
    struct v8c_roll_page *p=&v8c_roll.pages[page];
    if (p->key!=key || p->lba!=lba || p->sectors!=sectors
#ifndef V8C_ROLL_PREFETCH
        || (p->seq&3u)!=page
#endif
        )
        v8c_retain(c,254);
    return p;
}

static inline void v8c_roll_ready(struct v8_image_c *c,uint32_t key,uint32_t lba,
                                  uint32_t sectors,unsigned page)
{
    uint32_t t=v8c_clock();
    v8c_roll_check(c);
    struct v8c_roll_page *p=v8c_roll_match(c,key,lba,sectors,page);
    if (p->ready) v8c_retain(c,254);
    v8c_roll_observe(c,p->seq+1,false);
    p->ready=true;
    uint32_t cost=v8c_clock()-t;
    c->sd_ticks+=cost;
    v8c_roll.wait+=cost;
}

static inline void v8c_roll_start(struct v8_image_c *c,uint32_t key,uint32_t lba,
                                  uint32_t sectors,unsigned page,void *ram)
{
    v8c_roll_check(c);
    struct v8c_roll_page *p=v8c_roll_match(c,key,lba,sectors,page);
#ifdef V8C_ROLL_PREFETCH
    struct v8c_roll_grant *g=&v8c_roll.grant[ram!=v8c_roll.grant[0].base];
    if (!p->ready || !ram || g->base!=ram || g->key || sectors*512u>g->bytes)
        v8c_retain(c,255);
    g->key=key;
#else
    if (!p->ready || ram!=V8C_ROLL_RAM || !v8c_landing(ram,sectors*512u))
        v8c_retain(c,255);
#endif
    uint32_t t=v8c_clock();
    data_cache_hit_writeback_invalidate(ram,sectors*512u);
    uint32_t clean=v8c_clock();
    v8c_roll_observe(c,p->seq+1,false);
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b06) v8c_retain(c,255);
    v8c_roll.pending_page=page;
    v8c_roll.ram=ram;
    ++c->armed;
    v8c_tune(V8C_PWD0);
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,255);
    v8c_idle(c);
    uint32_t issued=v8c_clock();
    dma_read_raw_async(ram,v8c_roll_source(page),sectors*512u);
    c->first_pi=*PI_STATUS;
    if ((c->first_pi&5u)!=1u) v8c_retain(c,255);
#ifdef V8C_ROLL_PREFETCH
    v8c_roll.issued=issued;
#endif
    c->cache_ticks+=clean-t;
    c->arm_ticks+=issued-clean;
    c->pi_ticks+=v8c_clock()-issued;
}

static inline void v8c_roll_join(struct v8_image_c *c,uint32_t key,uint32_t lba,
                                 uint32_t sectors,unsigned page,void *ram)
{
    uint32_t t=v8c_clock();
#ifdef V8C_ROLL_PREFETCH
    uint32_t status_at_join=*PI_STATUS;
#endif
    struct v8c_roll_page *p=v8c_roll_match(c,key,lba,sectors,page);
    if (!v8c_roll_pending() || v8c_roll.pending_page!=page || v8c_roll.ram!=ram ||
        !p->ready || v8c_tuple()!=V8C_PWD0) v8c_retain(c,256);
    v8c_idle(c);
    uint32_t idle=v8c_clock();
    *PI_STATUS=2;
    MEMORY_BARRIER();
    v8c_idle(c);
    uint32_t joined=v8c_clock();
    v8c_tune(V8C_BOOT);
    if (v8c_tuple()!=V8C_BOOT) v8c_retain(c,256);
    c->last_mode=v8c_peek(c,V8C_MODE);
    if (c->last_mode>>16!=0x5b06) v8c_retain(c,256);
    v8c_roll_observe(c,p->seq+1,false);
#ifdef V8C_ROLL_PREFETCH
    /* span includes intervening compute. Only exposed wait is added to
     * pi_ticks here, as in the one-landing controller. */
    v8c_roll.span+=idle-v8c_roll.issued;
    v8c_roll.pi_wait+=idle-t;
    v8c_roll.busy+=status_at_join&1u;
#endif
    ++c->calls;
    ++c->restored;
    c->sectors+=sectors;
    ++v8c_roll.joined;
    p->key=0;
    v8c_roll.ram=NULL;
    c->pi_ticks+=idle-t;
    c->join_ticks+=joined-idle;
    c->restore_ticks+=v8c_clock()-joined;
}

#ifdef V8C_ROLL_PREFETCH
/* Caller has joined all SP DMA and completed the final CPU fold. This
 * operation touches RAM only, including while another PI is in flight. */
static inline void v8c_roll_release(struct v8_image_c *c,uint32_t key,void *ram)
{
    struct v8c_roll_grant *g=&v8c_roll.grant[ram!=v8c_roll.grant[0].base];
    if (v8c_roll.owner!=c || !key || !ram || ram!=g->base || g->key!=key ||
        ram==v8c_roll.ram || c->failure)
        v8c_retain(v8c_roll.owner ? v8c_roll.owner : c,258);
    g->key=0;
}
#endif

#if defined(V8C_ROLL_CONTINUE) && V8C_ROLL_CONTINUE
#if !defined(V8C_ROLL_PLANNED) || !defined(V8C_EXPERT_PI) || !V8C_EXPERT_PI
#error "Expert continuation requires planned rolling PI and resident expert PI"
#endif
/* The live wave authorizes each ordinal. Its low ten bits distinguish all
 * 24 x 28 demands. A selected but unfilled resident band is never a miss
 * ticket. The guest advances the wave once after each restored suffix PI. */
static inline uint32_t v8c_cont_key(struct v8_image_c *c,unsigned ordinal)
{
    if (!rh.phase || rh.phase>=2048 || !mr_wave.active || mr_wave.layer>=32 ||
        ordinal>=mr_wave.limit || ordinal>=1024 || ordinal/MR_BANDS>=MR_EMPTY)
        v8c_retain(c,280);
    unsigned e=mr_wave.batch[ordinal/MR_BANDS];
    if (e>=MR_EMPTY) v8c_retain(c,280);
    return 0x80000000u | (rh.phase<<20) | (mr_wave.layer<<15) | (e<<10) | ordinal;
}

static inline uint32_t v8c_cont_packet(struct v8_image_c *c,unsigned ordinal,
                                        struct mrd_transfer *p)
{
    uint32_t key=v8c_cont_key(c,ordinal);
    unsigned e=mr_wave.batch[ordinal/MR_BANDS], j=ordinal%MR_BANDS;
    unsigned id=mr_wave.slot_by_expert[e];
    if (ordinal<mr_wave.next || !mrd_lookup(mr_wave.layer,e,j,p) ||
        p->padded!=p->sectors*512u) v8c_retain(c,280);
    if (id<mr_wave.count) {
        unsigned slot=mr_wave.slot+id;
        if (id>=MR_MAX_QUOTA || slot>=MR_COUNT || mr_wave.next_id[id]!=e ||
            (mr_prefix_mask(slot)&(1u<<j))) v8c_retain(c,280);
    }
    return key;
}

/* Only xp may pass an outstanding rolling prefix. Recheck the entire
 * guarded slot, not just the current PI payload. No LIST or mode PIO
 * between PWD0 issue and restored join. */
static inline void v8c_cont_boundary(struct v8_image_c *c,unsigned slot,void *ram,unsigned bytes)
{
    v8c_roll_check(c);
    struct v8c_roll_grant *g=&v8c_roll.grant[ram!=v8c_roll.grant[0].base];
    unsigned lo,hi,live=0;
    if (g->base!=ram || g->key || g->bytes<bytes || !mrp_guard_span(slot,&lo,&hi))
        v8c_retain(c,281);
    if (v8c_roll.posted==v8c_roll.joined) {
        v8c_roll_drained(c);
        return;
    }
    for (unsigned i=0;i<V8R_CREDITS;i++) {
        unsigned a=v8c_roll_source(i);
        if (lo<a+V8R_SIZE+4u && hi>a-4u) v8c_retain(c,281);
        struct v8c_roll_page *p=&v8c_roll.pages[i];
        if (!p->key) continue;
        struct mrd_transfer m;
        if (p->key!=v8c_cont_packet(c,p->key&1023u,&m) || p->lba!=m.lba ||
            p->sectors!=m.sectors || p->seq<v8c_roll.joined || p->seq>=v8c_roll.posted)
            v8c_retain(c,281);
        ++live;
    }
    if (live!=v8c_roll.posted-v8c_roll.joined) v8c_retain(c,281);
    v8c_roll_observe(c,0,false);
    v8c_roll_refresh(c,v8c_clock());
}

static inline void v8c_cont_submit(struct v8_image_c *c,unsigned ordinal,unsigned page)
{
    struct mrd_transfer p;
    uint32_t key=v8c_cont_packet(c,ordinal,&p);
    for (unsigned i=0;i<V8R_CREDITS;i++) {
        uint32_t prev=v8c_roll.pages[i].key;
        if (prev && ((prev&1023u)>=ordinal || prev!=v8c_cont_key(c,prev&1023u)))
            v8c_retain(c,282);
    }
    v8c_roll_submit(c,key,p.lba,p.sectors,page);
}

static inline void v8c_cont_ready(struct v8_image_c *c,unsigned ordinal,unsigned page)
{
    struct mrd_transfer p;
    uint32_t key=v8c_cont_packet(c,ordinal,&p);
    v8c_roll_ready(c,key,p.lba,p.sectors,page);
}

static inline uint32_t v8c_cont_current(struct v8_image_c *c,unsigned ordinal,unsigned page,
                                         struct mrd_transfer *p)
{
    uint32_t key=v8c_cont_packet(c,ordinal,p);
    if (ordinal!=mr_wave.next || owner!=(p->role==MRD_DOWN ? 7u : 5u) ||
        page>=V8R_CREDITS || v8c_roll.pages[page].seq!=v8c_roll.joined) v8c_retain(c,283);
    return key;
}

static inline void v8c_cont_start(struct v8_image_c *c,unsigned ordinal,unsigned page,void *ram)
{
    struct mrd_transfer p;
    uint32_t key=v8c_cont_current(c,ordinal,page,&p);
    v8c_roll_start(c,key,p.lba,p.sectors,page,ram);
}

static inline void v8c_cont_join(struct v8_image_c *c,unsigned ordinal,unsigned page,void *ram)
{
    struct mrd_transfer p;
    uint32_t key=v8c_cont_current(c,ordinal,page,&p);
    v8c_roll_join(c,key,p.lba,p.sectors,page,ram);
}

static inline void v8c_cont_release(struct v8_image_c *c,unsigned ordinal,void *ram)
{
    v8c_roll_release(c,v8c_cont_key(c,ordinal),ram);
}
#endif

static inline void v8c_roll_finish(struct v8_image_c *c)
{
    uint32_t t=v8c_clock();
    v8c_roll_check(c);
#ifdef V8C_ROLL_PREFETCH
    if (v8c_roll.grant[0].key || v8c_roll.grant[1].key) v8c_retain(c,257);
#endif
    if (v8c_roll.joined!=v8c_roll.posted) v8c_retain(c,257);
    v8c_roll_observe(c,v8c_roll.posted,true);
    v8c_poke(c,V8C_LIST,0);
    while (v8c_peek(c,V8C_LIST)&V8R_LIVE)
        if (v8c_clock()-t>TICKS_FROM_MS(1500)) v8c_retain(c,257);
    uint32_t off=v8c_clock();
    while (v8c_clock()-off<TICKS_FROM_MS(5)) {}
    v8c_roll.settle=v8c_clock()-off;
    if (v8c_peek(c,V8C_LIST)&V8R_OFF_MASK) v8c_retain(c,257);
    v8c_poke(c,V8C_MODE,0x53430000);
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b00 || c->epoch!=sc64aux_pi_reset_count())
        v8c_retain(c,257);
    for (unsigned i=0;i<V8R_CREDITS;i++) {
        uint32_t a=v8c_roll_source(i);
        if (v8c_peek(c,a-4)!=v8c_roll.guard[i][0] ||
            v8c_peek(c,a+V8R_SIZE)!=v8c_roll.guard[i][1]) v8c_retain(c,257);
    }
    v8c_roll.close=v8c_clock()-t;
    c->select_ticks+=v8c_roll.close;
#ifdef V8C_ROLL_PLANNED
    v8c_roll.closed=true;
#endif
    v8c_roll.owner=NULL;
}

#ifdef V8C_ROLL_SPLIT
/* Cold retained packets only. The guest resolves the live identity, checks
 * the cart lease/guards and supplies one ticket per packet. A successor SD
 * can run during the previous consumer. Neither PI nor a switch of reader
 * can pass that consumer's final release. No SC register access during PI. */
static inline void v8c_roll_split_match(struct v8_image_c *c,
        const struct v8c_roll_transfer *t,const struct v8c_roll_transfer *saved)
{
    if (c!=v8c_roll.owner || !t || !saved->key || saved->key!=t->key ||
        saved->lba!=t->lba || saved->source!=t->source ||
        saved->sectors!=t->sectors || saved->ram!=t->ram ||
        c->failure || c->epoch!=v8c_roll.epoch)
        v8c_retain(v8c_roll.owner ? v8c_roll.owner : c,271);
}

static inline void v8c_roll_split_submit(struct v8_image_c *c,const struct v8c_roll_transfer *t)
{
    uint32_t begin=v8c_clock();
    v8c_roll_check_idle(c);
    const struct v8c_roll_transfer *h=&v8c_roll.held;
    if (!t || !t->key || v8c_roll.next.key || t->key==h->key ||
        t->lba<V8C_PACKED_FIRST || !v8c_admitted(t->lba,t->sectors) ||
        t->ram!=v8c_roll.grant[0].base || t->sectors*512u>v8c_roll.grant[0].bytes ||
        (t->source&511u) || t->source<0x10100004u ||
        t->source>0x13800000u-4u-t->sectors*512u ||
        (t->source<0x12020000u && t->source+t->sectors*512u>0x12000000u) ||
        (h->key && t->source<h->source+h->sectors*512u && h->source<t->source+t->sectors*512u))
        v8c_retain(c,272);
    v8c_roll_drained(c);
    v8c_roll.next=*t;
    v8c_roll_post(c,t->lba,t->sectors,t->source,false);
    ++v8c_roll.singletons;
    uint32_t cost=v8c_clock()-begin;
    v8c_roll.serial_select+=cost;
    c->select_ticks+=cost;
}

static inline void v8c_roll_split_ready(struct v8_image_c *c,const struct v8c_roll_transfer *t)
{
    uint32_t begin=v8c_clock();
    v8c_roll_split_match(c,t,&v8c_roll.next);
    if (v8c_roll.held.key || v8c_roll.ready) v8c_retain(c,273);
    v8c_roll_check_idle(c);
    v8c_roll_observe(c,v8c_roll.posted,true);
    v8c_roll.ready=true;
    uint32_t cost=v8c_clock()-begin;
    v8c_roll.serial_wait+=cost;
    c->sd_ticks+=cost;
}

static inline void v8c_roll_split_start(struct v8_image_c *c,const struct v8c_roll_transfer *t)
{
    v8c_roll_split_match(c,t,&v8c_roll.next);
    v8c_roll_check_idle(c);
    if (!v8c_roll.ready || v8c_roll.held.key) v8c_retain(c,274);
    uint32_t begin=v8c_clock(),n=t->sectors*512u;
#ifdef V8C_SPLIT_PRE_WRITE
    if (!V8C_SPLIT_PRE_WRITE(t)) v8c_retain(c,276);
#elif defined(V8C_SPLIT_PREPARE)
    v8c_roll.cache_code=V8C_SPLIT_PREPARE(t->ram,n);
#else
    data_cache_hit_writeback_invalidate(t->ram,n);
#endif
    uint32_t clean=v8c_clock();
    v8c_roll.cache_cost=clean-begin;
    v8c_roll_observe(c,v8c_roll.posted,true);
    if (v8c_peek(c,V8C_MODE)>>16!=0x5b06) v8c_retain(c,274);
    v8c_roll.ram=t->ram;
    v8c_roll.pending_page=V8R_CREDITS; /* No rolling page can claim this transfer. */
    ++c->armed;
    v8c_tune(V8C_PWD0);
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,274);
    v8c_idle(c);
    uint32_t issued=v8c_clock();
    dma_read_raw_async(t->ram,t->source,n);
    c->first_pi=*PI_STATUS;
    if ((c->first_pi&5u)!=1u) v8c_retain(c,113);
    c->pi_ticks+=v8c_clock()-issued;
    c->cache_ticks+=v8c_roll.cache_cost;
    c->arm_ticks+=issued-clean;
}

static inline void v8c_roll_split_join(struct v8_image_c *c,const struct v8c_roll_transfer *t)
{
    uint32_t begin=v8c_clock();
    v8c_roll_split_match(c,t,&v8c_roll.next);
    if (v8c_roll.ram!=t->ram || v8c_tuple()!=V8C_PWD0) v8c_retain(c,275);
    v8c_idle(c);
    uint32_t idle=v8c_clock();
    *PI_STATUS=2;
    MEMORY_BARRIER();
    v8c_idle(c);
    uint32_t joined=v8c_clock();
    v8c_tune(V8C_BOOT);
    if (v8c_tuple()!=V8C_BOOT) v8c_retain(c,275);
    c->last_mode=v8c_peek(c,V8C_MODE);
    v8c_roll.ram=NULL;
    v8c_roll_restored(c);
    ++v8c_roll.joined;
    ++c->calls;
    ++c->restored;
    c->sectors+=t->sectors;
    c->pi_ticks+=idle-begin;
    c->join_ticks+=joined-idle;
    c->restore_ticks+=v8c_clock()-joined;
#ifdef V8C_SPLIT_POST_WRITE
    uint32_t post=v8c_clock();
    if (!V8C_SPLIT_POST_WRITE(t)) v8c_retain(c,277);
    c->cache_ticks+=v8c_clock()-post;
#elif defined(V8C_SPLIT_ACCOUNT)
    V8C_SPLIT_ACCOUNT(v8c_roll.cache_code,t->sectors*512u,v8c_roll.cache_cost);
#endif
    v8c_roll.held=v8c_roll.next;
    v8c_roll.next.key=0;
    v8c_roll.ready=false;
}

/* The guest has completed the last CPU fold or scan. KEEP follows this
 * release, never the intermediate cart-to-PI acknowledgement. */
static inline void v8c_roll_split_release(struct v8_image_c *c,const struct v8c_roll_transfer *t)
{
    v8c_roll_split_match(c,t,&v8c_roll.held);
    v8c_roll_check_idle(c);
    if ((*SP_STATUS&(SP_STATUS_DMA_BUSY|SP_STATUS_DMA_FULL|SP_STATUS_HALTED))!=SP_STATUS_HALTED)
        v8c_retain(c,232);
    v8c_roll.held.key=0;
}
#endif
#endif

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
