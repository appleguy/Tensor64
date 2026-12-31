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
 *   RSP join; it is one load and a branch while a read is in flight.
 *
 * VQ_QUICK gives the PI interrupt an entry of its own (vq_quick below). While a
 * read runs, vq_arm writes down the one after it; the entry starts that at once
 * and does the counting while the bus works. Card reads are posted without the
 * mode and timing checks of the older readers; LIST still has to echo. */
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
/* 0x1000: every card read may go on into the next one. The cartridge does that when the next
 * entry is there before the last sector and starts where this read ends; it then sends neither
 * the stop nor a new read command, about 0.3 ms inside the card. Else it reads as without. */
#ifndef VQ_JOIN
#define VQ_JOIN 0u
#endif
/* Card reads that may be posted before the interrupt stops the bus for them. A visit costs far
 * more than a post. If the next PI read waits for the card, or none is left, what can be posted is. */
#ifndef VQ_BATCH
#define VQ_BATCH 1u
#endif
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

/* With `ended` PI reads over: are VQ_BATCH card reads, or all there are, free to post? */
static inline bool vq_due(uint32_t ended)
{
    uint32_t n=vq.sd_put-vq.sd_posted;
    if (!n) return false;
    if (n>VQ_BATCH) n=VQ_BATCH;
    return vq.sd[VQ_AT(vq.sd_posted+n-1u)].after<=ended;
}

/* The read after the running one, if nothing stands in its way; ram 0: go through vq_irq. */
struct vq_armed { void *ram; uint32_t source,last,unused; };
#ifdef VQ_QUICK
_Alignas(16) struct vq_armed vq_next;
static inline uint32_t vq_hold(void)
{
    uint32_t status=C0_STATUS();
    C0_WRITE_STATUS(status&~1u);
    __asm__ volatile("nop\nnop\nnop\nnop" ::: "memory");
    return status;
}
static inline void vq_let(uint32_t status)
{
    MEMORY_BARRIER();
    C0_WRITE_STATUS(status);
}
/* Interrupts off. The same conditions as vq_ready once the running read has ended. */
static inline void vq_arm(uint32_t now)
{
    uint32_t i=vq.pi_done+1;
    vq_next.ram=NULL;
    if (!vq.busy || i==vq.pi_put) return;
    const struct vq_pi_item *p=&vq.pi[VQ_AT(i)];
    if (!p->bytes || p->sd>vq.sd_done || p->need>vq.released ||
        vq_due(i) ||
        now-v8c_roll.refreshed>=TICKS_FROM_MS(4000)) return;
    vq_next.source=p->source;
    vq_next.last=p->bytes-1;
    vq_next.ram=p->ram;
}
/* Cartridge words at boot timing. */
static inline void vq_settle(void) { while (*PI_STATUS&3u) {} }
static inline void vq_word(uint32_t a,uint32_t v) { v8c_write(a,v); vq_settle(); }
static inline void vq_look(struct v8_image_c *c)
{
    for (unsigned again=0;;again=1) {
        uint32_t raw=v8c_read(V8C_LIST),head=v8c_roll.head+(((raw>>16)-v8c_roll.head)&63u);
        vq_settle();
        if (__builtin_expect((raw&~0x0f3f8000u)==(V8R_ECHO|(v8c_roll.posted&63u)) && head<=v8c_roll.posted,1)) {
            v8c_roll.head=head;
            return;
        }
        /* A word misread on the bus reads right the second time. */
        c->last_sd=raw;
        if (again) v8c_retain(c,252);
    }
}
static inline void vq_post(struct v8_image_c *c,const struct vq_sd_item *s)
{
    const uint32_t entry=V8R_RING+(v8c_roll.posted&63u)*16u;
    vq_word(entry,((s->sectors-1u)<<4)|5u|VQ_JOIN);
    vq_word(entry+4,s->source-0x10000000u);
    vq_word(entry+8,s->sectors*512u);
    vq_word(entry+12,s->lba);
    vq_word(V8R_TAIL,(++v8c_roll.posted)&63u);
    ++c->stages;
}
#ifdef VQ_DMA_POST
/* Called only inside vq_step, with interrupts masked and PI idle at boot timing.
 * Consume the write's interrupt here. The fast handler counts payload reads. */
static __attribute__((noinline)) void vq_send_jobs(struct v8_image_c *c,const uint32_t *data,
                                                    unsigned slot,unsigned count)
{
    volatile uint32_t *pi=(volatile uint32_t *)0xa4600000u;
    MEMORY_BARRIER();
    pi[0]=(uint32_t)(uintptr_t)data;
    pi[1]=V8R_RING+16u*slot;
    pi[2]=16u*count-1u;
    v8c_idle(c);
    *PI_STATUS=2;
}

/* The first credit is already checked. Never hold up an empty card queue
 * or wait for more work. A filler occupies a real slot but has no SD number. */
static unsigned vq_post_ready(struct v8_image_c *c)
{
    const uint32_t begin=vq.sd_posted, done=v8c_roll.head, tail=v8c_roll.posted;
    unsigned n=vq.sd_put-begin;
    if (n>4) n=4;
    if (n>63u-(tail-done)) n=63u-(tail-done);
    if (tail==done) n=1;
    unsigned i=1;
    while (i<n && vq.sd[VQ_AT(begin+i)].after<=vq.pi_done) ++i;
    if (i==1) {
        vq_post(c,&vq.sd[VQ_AT(begin)]);
        return 1;
    }
    n=i;
    /* Place these four cache lines in the space reserved by --shift-data. */
    static _Alignas(16) uint32_t jobs[4][4] __attribute__((section(".data")));
    for (i=0;i<n;++i) {
        const struct vq_sd_item *s=&vq.sd[VQ_AT(begin+i)];
        jobs[i][0]=((s->sectors-1u)<<4)|5u|VQ_JOIN;
        jobs[i][1]=s->source-0x10000000u;
        jobs[i][2]=s->sectors*512u;
        jobs[i][3]=s->lba;
    }
    data_cache_hit_writeback(jobs,16u*n);
    const unsigned slot=tail&63u, room=64u-slot;
    vq_send_jobs(c,jobs[0],slot,n<room?n:room);
    if (n>room) vq_send_jobs(c,jobs[room],0,n-room);
    v8c_roll.posted=tail+n;
    vq_word(V8R_TAIL,(tail+n)&63u);
    c->stages+=n;
    return n;
}
#endif
#else
static inline void vq_arm(uint32_t now) { (void)now; }
#endif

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
           !vq_due(vq.pi_done) &&
           now-v8c_roll.refreshed<TICKS_FROM_MS(4000);
}

/* PI idle at PWD0. */
static inline void vq_start(struct v8_image_c *c)
{
    const struct vq_pi_item *p=&vq.pi[VQ_AT(vq.pi_done)];
    uint32_t issued=v8c_clock();
#ifdef VQ_QUICK
    volatile uint32_t *pi=(volatile uint32_t *)0xa4600000u;
    pi[0]=(uint32_t)(uintptr_t)p->ram;
    pi[1]=p->source;
    pi[3]=p->bytes-1;
#else
    dma_read_raw_async(p->ram,p->source,p->bytes);
#endif
    VQ_EVENT(VR_PI_START);
    VQ_EVENT_CLEAR(vr_pi);
    vq.idle[vq.stall]+=issued-vq.since;
    vq.since=issued;
    vq.busy=true;
    c->first_pi=*PI_STATUS;
    /* A short read may already be over; only an error is fatal. */
    if (c->first_pi&4u) v8c_retain(c,291);
#ifndef VQ_QUICK
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,290);
#endif
    vq_arm(issued);
}

#ifdef VQ_FILLER
/* A card read nobody waits for, made only when the next queued one must wait for its page.
 * It has no number: it moves the base when it ends. */
static bool VQ_FILLER(struct vq_sd_item *);
static struct { uint32_t at; bool open; } vq_extra;
#endif

/* PI idle at boot timing, PI interrupt masked. */
static inline void vq_step(struct v8_image_c *c,uint32_t now)
{
    v8c_roll_refresh(c,now);
    vq_pass();
#ifdef VQ_FILLER
    if (vq.sd_posted!=vq.sd_done || vq_extra.open) {
#else
    if (vq.sd_posted!=vq.sd_done) {
#endif
#ifdef VQ_QUICK
        vq_look(c);
#else
        v8c_roll_observe(c,0,false);
#endif
#ifdef VQ_FILLER
        if (vq_extra.open && v8c_roll.head-vq.base>vq_extra.at) {
            vq_extra.open=false;
            ++vq.base;
        }
#endif
        VQ_EVENT_LOOK(v8c_roll.head-vq.base-vq.sd_done);
        vq.sd_done=v8c_roll.head-vq.base;
    }
    while (vq.sd_posted!=vq.sd_put && vq.sd_posted-vq.sd_done<63u) {
        const struct vq_sd_item *s=&vq.sd[VQ_AT(vq.sd_posted)];
        if (s->after>vq.pi_done) break;
#if defined(VQ_QUICK) && defined(VQ_DMA_POST)
        if (v8c_roll.posted-v8c_roll.head>=63u) break;
        unsigned count=vq_post_ready(c);
        do {
            vq.sd_posted=vq.sd_posted+1;
            VQ_EVENT_CLEAR(vr_card);
            VQ_EVENT(VR_CARD_POST);
        } while (--count);
#else
#ifdef VQ_QUICK
        vq_post(c,s);
#else
        v8c_roll_post(c,s->lba,s->sectors,s->source,VQ_JOIN!=0);
#endif
        vq.sd_posted=vq.sd_posted+1;
        VQ_EVENT_CLEAR(vr_card);
        VQ_EVENT(VR_CARD_POST);
#endif
    }
#ifdef VQ_FILLER
    struct vq_sd_item extra;
    if (vq.sd_posted==vq.sd_done && !vq_extra.open && vq.pi_done!=vq.pi_put && VQ_FILLER(&extra)) {
        vq_post(c,&extra);
        vq_extra.at=vq.sd_posted;
        vq_extra.open=true;
    }
#endif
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
    if (!c || !vq.busy) return;
    const uint32_t pi=*PI_STATUS;
    if (pi&3u) return;
    if (pi&4u) v8c_retain(c,291);       /* the read ended with an error: its landing is not to be used */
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
#ifdef VQ_QUICK
        v8c_tune(V8C_BOOT);
#else
        if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,292);
        v8c_tune(V8C_BOOT);
        c->last_mode=v8c_peek(c,V8C_MODE);
        if (c->last_mode>>16!=0x5b06) v8c_retain(c,292);
#endif
        vq_step(c,t);
    }
    vq.step_ticks+=v8c_clock()-t;
}

#ifdef VQ_QUICK
/* From vq_quick, interrupts off: the read ended at `end`; the next one started at `start`,
 * or nothing was armed. No floating point here: the entry does not save its registers. */
void vq_quick_after(uint32_t end,void *started,uint32_t start)
{
    if (!started) {
        vq_irq();
        return;
    }
    VQ_EVENT(VR_PI_END);
    vq.busy_ticks+=end-vq.since;
    vq.idle[VQ_EMPTY]+=start-end;
    vq.stall=VQ_EMPTY;
    vq.since=start;
    vq.pi_done=vq.pi_done+1;
    ++vq.irqs;
    VQ_EVENT(VR_PI_START);
    VQ_EVENT_CLEAR(vr_pi);
    vq_arm(start);
    vq.step_ticks+=v8c_clock()-end;
}
/* In front of libdragon's interrupt entry while the queue is open. If PI alone is up it
 * starts the armed read, then saves what a C function may change and calls the above. */
__asm__(
"    .section .text.vq_quick,\"ax\",@progbits\n    .p2align 5\n    .globl vq_quick\n    .type vq_quick,@function\n"
"    .set push\n    .set noreorder\n    .set noat\n"
"vq_quick:\n"
"    mfc0 $26,$13\n    andi $26,$26,0x47c\n    addiu $26,$26,-0x400\n    bnez $26,8f\n    lui $26,0xa430\n"
"    lw $27,8($26)\n    lw $26,12($26)\n    and $27,$27,$26\n    addiu $27,$27,-16\n    bnez $27,8f\n    nop\n"
"    addiu $29,$29,-208\n    sd $8,32($29)\n    sd $9,40($29)\n    sd $10,48($29)\n    sd $4,56($29)\n    sd $5,64($29)\n    sd $6,72($29)\n"
"    mfc0 $4,$9\n"
"    lui $8,0xa460\n    lw $9,16($8)\n    addiu $10,$0,2\n    sw $10,16($8)\n    andi $9,$9,7\n"
"    bnez $9,1f\n    move $5,$0\n"
"    lui $27,%hi(vq_next)\n    lw $5,%lo(vq_next)($27)\n    beqz $5,1f\n    addiu $27,$27,%lo(vq_next)\n"
"    lw $9,4($27)\n    lw $10,8($27)\n    sw $5,0($8)\n    sw $9,4($8)\n    sw $10,12($8)\n    sw $0,0($27)\n"
"1:  mfc0 $6,$9\n"
"    sd $1,80($29)\n    sd $2,88($29)\n    sd $3,96($29)\n    sd $7,104($29)\n    sd $11,112($29)\n    sd $12,120($29)\n"
"    sd $13,128($29)\n    sd $14,136($29)\n    sd $15,144($29)\n    sd $24,152($29)\n    sd $25,160($29)\n    sd $31,168($29)\n"
"    mflo $8\n    mfhi $9\n    sd $8,176($29)\n    sd $9,184($29)\n"
"    mfc0 $8,$14\n    mfc0 $9,$12\n    sw $8,192($29)\n    sw $9,196($29)\n"
"    addiu $10,$0,-28\n    and $9,$9,$10\n    mtc0 $9,$12\n"
"    jal vq_quick_after\n    nop\n"
"    lw $9,196($29)\n    lw $8,192($29)\n    mtc0 $9,$12\n    nop\n    nop\n    nop\n    mtc0 $8,$14\n"
"    ld $8,176($29)\n    ld $9,184($29)\n    mtlo $8\n    mthi $9\n"
"    ld $1,80($29)\n    ld $2,88($29)\n    ld $3,96($29)\n    ld $7,104($29)\n    ld $11,112($29)\n    ld $12,120($29)\n"
"    ld $13,128($29)\n    ld $14,136($29)\n    ld $15,144($29)\n    ld $24,152($29)\n    ld $25,160($29)\n    ld $31,168($29)\n"
"    ld $8,32($29)\n    ld $9,40($29)\n    ld $10,48($29)\n    ld $4,56($29)\n    ld $5,64($29)\n    ld $6,72($29)\n"
"    addiu $29,$29,208\n    eret\n    nop\n"
"8:  j inthandler\n    nop\n"
"    .set pop\n    .size vq_quick,.-vq_quick\n    .text\n");
extern char vq_quick[];
static uint32_t vq_vector;
/* The jump at the general exception vector. */
static void vq_enter(uint32_t word)
{
    uint32_t status=vq_hold();
    void *at=(void *)(uintptr_t)(0xa0000180u-0x20000000u);
    data_cache_hit_writeback_invalidate(at,16);
    *(volatile uint32_t *)0xa0000180u=word;
    MEMORY_BARRIER();
    inst_cache_hit_invalidate(at,32);
    vq_let(status);
}
#endif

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
#ifdef VQ_QUICK
    if (vq.busy && !vq_next.ram && vq.pi_done+1!=vq.pi_put) {
        uint32_t status=vq_hold();
        vq_arm(v8c_clock());
        vq_let(status);
        return;
    }
#endif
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
#ifdef VQ_QUICK
    vq_next.ram=NULL;
    vq_vector=*(volatile uint32_t *)0xa0000180u;
    if (vq_vector>>26!=2u) v8c_retain(c,293);
    vq_enter(0x08000000u|(((uint32_t)(uintptr_t)vq_quick>>2)&0x3ffffffu));
#endif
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
#ifdef VQ_QUICK
    if (after<=vq.pi_done+1) {          /* due when the running read ends */
        uint32_t status=vq_hold();
        vq_next.ram=NULL;
        vq_let(status);
    }
#endif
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
    vq_arm(v8c_clock());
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
#ifdef VQ_FILLER
    while (vq_extra.open) {
        if (!vq.busy) vq_kick();
        if (v8c_clock()-t>TICKS_FROM_MS(1000)) v8c_retain(c,299);
    }
    pages=vq.sd_put+vq.base-v8c_roll.joined;
#endif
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
#ifdef VQ_QUICK
    vq_enter(vq_vector);
#endif
    unregister_PI_handler(vq_irq);
    vq.owner=NULL;
    v8c_roll_boundary(c);
}
#endif
/* Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c */
