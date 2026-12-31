#ifndef T64_V8_IMAGE_C_QUEUE_H
#define T64_V8_IMAGE_C_QUEUE_H
/* PI queue driven by the PI interrupt, after N1's loader (sc64/n1/n1_rsp.h).
 * Include after v8_image_c_roll.h. Off unless a guest includes and opens it.
 *
 * The CPU appends SD reads and PI reads in order and never starts either.
 * When a PI read ends, the interrupt starts the next one at once if it can
 * (vq_ready). Otherwise it restores boot timing, looks at LIST, posts SD reads
 * whose cartridge page is free, and starts the next PI read. Everything is a
 * running count, so page size, page count, packets per page and landings are
 * the planner's choice:
 *   SD read s may be posted once `after` PI reads have ended (page is free).
 *   PI read p may start once SD read `sd`-1 is complete (sd 0: resident) and
 *   the CPU has released `need` packets (landing is free).
 * Packets are consumed and released in queue order. One that is no longer wanted
 * keeps its place with length zero (vq_cut) and passes without a transfer.
 *
 * Rules for the guest:
 * - Between vq_open and vq_close the queue owns PI and LIST. The older readers
 *   may run only after vq_drain and before the next vq_sd/vq_pi.
 * - Landings hold no cached lines when their packet is released. The queue does
 *   no cache work: invalidate the lines the CPU read, then call vq_release.
 *   At vq_open the guest invalidates each landing once.
 * - If SD is behind, no PI runs and so no interrupt comes. Call vq_poll at each
 *   RSP join; it is one load and a branch while a read is in flight. */
#if !defined(V8C_ROLL_SESSION) || !defined(V8C_ROLL_PLANNED)
#error "The PI queue needs the planned handback session"
#endif
#ifndef VQ_SLOTS
#define VQ_SLOTS 64u
#endif
_Static_assert(!(VQ_SLOTS&(VQ_SLOTS-1)),"queue length must be a power of two");
/* A guest with a card area of its own names the check for it. */
#ifndef VQ_ADMITTED
#define VQ_ADMITTED v8c_admitted
#endif
#define VQ_AT(i) ((i)&(VQ_SLOTS-1))
/* Least Count ticks between two looks at LIST while PI waits for the card. */
#ifndef VQ_LOOK_GAP
#define VQ_LOOK_GAP 0u
#endif
/* An event build (queue_events.inc) defines these hooks. */
#ifndef VQ_EVENT
#define VQ_EVENT(code) ((void)0)
#define VQ_EVENT_ONE(code,value) ((void)0)
#define VQ_EVENT_LOOK(count) ((void)0)
#define VQ_EVENT_STATE(state,code) ((void)0)
#define VQ_EVENT_CLEAR(state) ((void)0)
#define VQ_EVENT_GIVE() ((void)0)
#define VQ_EVENT_STEP(ticks) ((void)0)
#endif

struct vq_sd_item { uint32_t lba,source,after; uint16_t sectors; };
struct vq_pi_item { void *ram; uint32_t source,bytes,sd,need; };
enum { VQ_EMPTY, VQ_CARD, VQ_LANDING, VQ_STALLS };
static struct {
    struct v8_image_c *owner;
    struct vq_sd_item sd[VQ_SLOTS];
    struct vq_pi_item pi[VQ_SLOTS];
    uint32_t base;                      /* LIST sequence of SD read 0 */
    volatile uint32_t sd_put,pi_put,released;       /* CPU writes */
    volatile uint32_t sd_posted,sd_done,pi_done;    /* step writes */
    volatile bool busy;
    unsigned stall;
    uint32_t since,irqs,kicks,late;
    uint64_t idle[VQ_STALLS],busy_ticks,wait_ticks,step_ticks;
} vq;

static inline void vq_pass(void)
{
    while (vq.pi_done!=vq.pi_put && !vq.pi[VQ_AT(vq.pi_done)].bytes) vq.pi_done=vq.pi_done+1;
}

/* Can the next packet start without a word to the cartridge? Its data is known to
 * be there, its landing is free, no card read is due and mode 6 is fresh. */
static inline bool vq_ready(uint32_t now)
{
    if (vq.pi_done==vq.pi_put) return false;
    const struct vq_pi_item *p=&vq.pi[VQ_AT(vq.pi_done)];
    return p->sd<=vq.sd_done && p->need<=vq.released &&
           (vq.sd_posted==vq.sd_put || vq.sd[VQ_AT(vq.sd_posted)].after>vq.pi_done) &&
           now-v8c_roll.refreshed<TICKS_FROM_MS(4000);
}

/* PI idle at PWD0. */
static inline void vq_start(struct v8_image_c *c)
{
    const struct vq_pi_item *p=&vq.pi[VQ_AT(vq.pi_done)];
    uint32_t issued=v8c_clock();
    dma_read_raw_async(p->ram,p->source,p->bytes);
    VQ_EVENT(VR_PI_START);
    VQ_EVENT_CLEAR(vr_pi);
    vq.idle[vq.stall]+=issued-vq.since;
    vq.since=issued;
    vq.busy=true;
    c->first_pi=*PI_STATUS;
    /* A short read may already be over; only an error is fatal. */
    if (c->first_pi&4u) v8c_retain(c,291);
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,290);
}

/* PI idle at boot timing, PI interrupt masked. */
static inline void vq_step(struct v8_image_c *c,uint32_t now)
{
    v8c_roll_refresh(c,now);
    vq_pass();
    if (vq.sd_posted!=vq.sd_done) {
        v8c_roll_observe(c,0,false);
        VQ_EVENT_LOOK(v8c_roll.head-vq.base-vq.sd_done);
        vq.sd_done=v8c_roll.head-vq.base;
    }
    while (vq.sd_posted!=vq.sd_put && vq.sd_posted-vq.sd_done<63u) {
        const struct vq_sd_item *s=&vq.sd[VQ_AT(vq.sd_posted)];
        if (s->after>vq.pi_done) break;
        v8c_roll_post(c,s->lba,s->sectors,s->source,false);
        vq.sd_posted=vq.sd_posted+1;
        VQ_EVENT_CLEAR(vr_card);
        VQ_EVENT(VR_CARD_POST);
    }
    VQ_EVENT_STATE(vr_card,vq.sd_posted==vq.sd_put ? VR_CARD_EMPTY :
                   vq.sd_posted-vq.sd_done>=63u ? VR_CARD_FULL : VR_CARD_PAGE);
    unsigned stall=VQ_EMPTY;
    if (vq.pi_done!=vq.pi_put) {
        const struct vq_pi_item *p=&vq.pi[VQ_AT(vq.pi_done)];
        if (p->sd>vq.sd_done) stall=VQ_CARD;
        else if (p->need>vq.released) stall=VQ_LANDING;
        else {
            v8c_tune(V8C_PWD0);
            vq_start(c);
            return;
        }
    }
    /* Charge the time so far to the old cause before naming the new one. */
    uint32_t t=v8c_clock();
    vq.idle[vq.stall]+=t-vq.since;
    vq.since=t;
    vq.stall=stall;
    VQ_EVENT_STATE(vr_pi,VR_PI_EMPTY+stall);
}

/* The SDK clears the PI interrupt before it calls this. */
static void vq_irq(void)
{
    struct v8_image_c *c=vq.owner;
    if (!c || !vq.busy || (*PI_STATUS&3u)) return;
    uint32_t t=v8c_clock();
    VQ_EVENT(VR_PI_END);
    vq.busy_ticks+=t-vq.since;
    vq.since=t;
    vq.stall=VQ_EMPTY;                  /* gap from here to the next start */
    vq.busy=false;
    MEMORY_BARRIER();
    vq.pi_done=vq.pi_done+1;
    ++vq.irqs;
    vq_pass();
    if (vq_ready(t)) vq_start(c);
    else {
        if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,292);
        v8c_tune(V8C_BOOT);
        c->last_mode=v8c_peek(c,V8C_MODE);
        if (c->last_mode>>16!=0x5b06) v8c_retain(c,292);
        vq_step(c,t);
    }
    vq.step_ticks+=v8c_clock()-t;
}

static inline void vq_kick(void)
{
    struct v8_image_c *c=vq.owner;
    disable_interrupts();
    if (!vq.busy) {
        uint32_t t=v8c_clock();
        ++vq.kicks;
#ifdef T64_EVENTS
        uint32_t posted=vq.sd_posted;
#endif
        vq_pass();
        if (vq_ready(t)) {
            v8c_tune(V8C_PWD0);
            vq_start(c);
        } else vq_step(c,t);
        vq.step_ticks+=v8c_clock()-t;
#ifdef T64_EVENTS
        if (vq.busy || vq.sd_posted!=posted) VQ_EVENT_STEP(v8c_clock()-t);
#endif
    }
    enable_interrupts();
}

static inline void vq_poll(void)
{
    if (VQ_LOOK_GAP && !vq.busy && vq.stall==VQ_CARD && v8c_clock()-vq.since<VQ_LOOK_GAP) return;
    if (!vq.busy && (vq.pi_done!=vq.pi_put || vq.sd_posted!=vq.sd_put)) vq_kick();
}

static inline void vq_open(struct v8_image_c *c)
{
    v8c_roll_boundary(c);
    if (vq.owner) v8c_retain(c,293);
    memset(&vq,0,sizeof vq);
    vq.owner=c;
    vq.base=v8c_roll.posted;
    vq.since=v8c_clock();
    *PI_STATUS=2;
    register_PI_handler(vq_irq);
    set_PI_interrupt(1);
}

/* False: no room yet. Release a packet, then try again. `source` is the bus
 * address. The planner proves that a page is not written before its last PI
 * read has ended; here only counts and ranges are checked. */
static inline bool vq_sd(uint32_t lba,uint32_t sectors,uint32_t source,uint32_t after)
{
    struct v8_image_c *c=vq.owner;
    if (vq.sd_put-vq.sd_posted>=VQ_SLOTS) return false;
    if (!VQ_ADMITTED(lba,sectors) || (source&7u) || source<0x10000000u ||
        source>0x14000000u-sectors*512u) v8c_retain(c,294);
    vq.sd[VQ_AT(vq.sd_put)]=(struct vq_sd_item){lba,source,after,sectors};
    MEMORY_BARRIER();                   /* entry before count: vq_irq reads both */
    vq.sd_put=vq.sd_put+1;
    VQ_EVENT_ONE(VR_CARD_APPEND,sectors);
    return true;
}
static inline bool vq_pi(void *ram,uint32_t source,uint32_t bytes,uint32_t sd,uint32_t need)
{
    struct v8_image_c *c=vq.owner;
    if (vq.pi_put-vq.pi_done>=VQ_SLOTS) return false;
    if (!bytes || (bytes&7u) || (source&1u) || !v8c_landing(ram,bytes) ||
        sd>vq.sd_put || need>vq.pi_put) v8c_retain(c,295);
    vq.pi[VQ_AT(vq.pi_put)]=(struct vq_pi_item){ram,source,bytes,sd,need};
    MEMORY_BARRIER();
    vq.pi_put=vq.pi_put+1;
    VQ_EVENT_ONE(VR_PI_APPEND,bytes/16u|(sd ? 0x8000u : 0));
    return true;
}

/* Take back card reads that were not posted, and the PI reads from the first one
 * that needs such a card read. `dead(i)` names PI reads nobody will use: those not
 * yet started are not made. Every PI read from `from` on is asked about once. */
static inline void vq_cut(uint32_t from,bool (*dead)(uint32_t))
{
    disable_interrupts();
    uint32_t started=vq.pi_done+(vq.busy ? 1u : 0u),cut=started;
    while (cut!=vq.pi_put && vq.pi[VQ_AT(cut)].sd<=vq.sd_posted) ++cut;
    VQ_EVENT_ONE(VR_CUT,(vq.sd_put-vq.sd_posted)<<8|(vq.pi_put-cut));
    vq.pi_put=cut;
    vq.sd_put=vq.sd_posted;
    for (uint32_t i=from;i!=cut;++i)
        if (dead(i)) {
            bool ahead=i-started<VQ_SLOTS;
            if (ahead) vq.pi[VQ_AT(i)].bytes=0;
            VQ_EVENT_ONE(VR_DEAD,(ahead ? 0x8000u : 0)|(cut-i));
        }
    enable_interrupts();
}

/* Wait for PI read i (counted from vq_open) and return its landing. */
static inline void vq_wait(uint32_t i)
{
    if (vq.pi_done>i) return;
    struct v8_image_c *c=vq.owner;
    if (i>=vq.pi_put) v8c_retain(c,296);
    uint32_t t=v8c_clock();
    ++vq.late;
    VQ_EVENT(VR_WAIT);
    while (vq.pi_done<=i) {
        vq_poll();
        if (v8c_clock()-t>TICKS_FROM_MS(1000)) v8c_retain(c,297);
    }
    vq.wait_ticks+=v8c_clock()-t;
}
static inline void vq_release(void)
{
    if (vq.released>=vq.pi_done) v8c_retain(vq.owner,298);
    MEMORY_BARRIER();
    vq.released=vq.released+1;
    vq_poll();
}

/* All appended work done and released: the older readers may run. */
static inline void vq_drain(void)
{
    struct v8_image_c *c=vq.owner;
    uint32_t t=v8c_clock(),pages=vq.sd_put+vq.base-v8c_roll.joined;
    if (vq.released!=vq.pi_put) v8c_retain(c,299);
    while (vq.busy || vq.sd_posted!=vq.sd_put || vq.sd_done!=vq.sd_put) {
        if (!vq.busy) vq_kick();
        if (v8c_clock()-t>TICKS_FROM_MS(1000)) v8c_retain(c,299);
    }
    /* The base controller counts one PI per SD read. */
    c->calls+=pages;
    c->armed+=pages;
    c->restored+=pages;
    v8c_roll.joined=v8c_roll.posted;
    set_PI_interrupt(0);                /* the older readers poll */
}
/* After older readers used LIST: take its sequence up again. */
static inline void vq_resume(void)
{
    v8c_roll_boundary(vq.owner);
    if (vq.busy || vq.sd_done!=vq.sd_put || vq.released!=vq.pi_put)
        v8c_retain(vq.owner,299);
    vq.base=v8c_roll.posted-vq.sd_put;
    vq.stall=VQ_EMPTY;
    vq.since=v8c_clock();
    *PI_STATUS=2;
    set_PI_interrupt(1);
}
static inline void vq_close(void)
{
    struct v8_image_c *c=vq.owner;
    vq_drain();
    unregister_PI_handler(vq_irq);
    vq.owner=NULL;
    v8c_roll_boundary(c);
}
#endif
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
