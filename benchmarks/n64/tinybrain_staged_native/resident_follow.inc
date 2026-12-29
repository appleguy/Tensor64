/* TBRG on the guarded follow image. The two pairs occupy distinct 2 KiB
 * aligned SDRAM ranges. No published destination is reused until the last
 * SP/CPU consumer has returned and the previous quartet has retired. */
enum {
    FC_GATE=0x12000800u, FC_BYTES=56*512,
#ifdef EL_ROLL
    FC_UP=0x11000800u,
#else
    FC_UP=0x12010800u,
#endif
    FC_RING=0x1fff0800u, FC_TAIL=0x1fff0054u,
    FC_ON=0x80000000u, FC_BUSY=0x8000u
};
#ifdef EL_ROLL
_Static_assert(FC_GATE-4>=V8C_CART && FC_GATE+2*FC_BYTES+4<V8C_CART+65536 &&
               FC_UP-4>=0x11000000 && FC_UP+2*FC_BYTES+4<0x11010000,
               "one guarded pair per bank");
#else
_Static_assert(FC_GATE-4>=V8C_CART && FC_GATE+2*FC_BYTES+4<V8C_CART+65536 &&
               FC_UP-4>V8C_CART+65536+4 && FC_UP+2*FC_BYTES+4<=0x12020000,
               "keep scratch guards outside both pairs");
#endif
struct fc_totals {
    unsigned lists,posted,joined,hints,closed,pending,quiet;
    uint64_t setup,publish,wait,off,settle,close,pi_pending,pi_quiet;
};
static struct fc_totals fc_stat[5];
static struct {
    unsigned head,tail,guard[4],lba[16],next;
    bool active;
} fc;

#ifdef EL_WRAP
enum { FC_JOBS=80 };
static bool continuation;
static unsigned fc_raw,fc_drained;
/* Change all sixteen reused slots, preserving adjacent pairs. */
static unsigned fc_packet(unsigned seq)
{
    unsigned k=(seq&15u)^(seq>=64 ? 4u : 0u);
#ifdef EL_ROLL
    k^=continuation ? 8u : 0u;
#endif
    return k;
}
#else
enum { FC_JOBS=16 };
static unsigned fc_packet(unsigned seq) { return seq; }
#endif

static unsigned fc_guard(unsigned i)
{
    unsigned base=i<2 ? FC_GATE : FC_UP;
    return (i&1) ? base+2*FC_BYTES : base-4;
}
static unsigned fc_cart(unsigned d)
{
#ifdef EL_ROLL
    return (d&1 ? FC_UP : FC_GATE)+((d>>1)&1)*FC_BYTES;
#else
    return (d&2 ? FC_UP : FC_GATE)+(d&1)*FC_BYTES;
#endif
}
static void fc_write_desc(struct v8_image_c *c,unsigned d,bool hint)
{
    unsigned a=FC_RING+16*(d&63u);
    v8c_poke(c,a,(55u<<4)|5u|(hint?0x1000u:0));
    v8c_poke(c,a+4,fc_cart(d)-0x10000000);
    v8c_poke(c,a+8,FC_BYTES);
    v8c_poke(c,a+12,fc.lba[fc_packet(d)]);
}
static void fc_open(struct v8_image_c *c,struct fc_totals *m)
{
    if (fc.active || (v8c_peek(c,V8C_MODE)>>16)!=0x5b00 ||
        (v8c_peek(c,V8C_LIST)&(FC_ON|FC_BUSY)) || c->epoch!=sc64aux_pi_reset_count())
        v8c_retain(c,180);
    unsigned e=rx_batch[rx_next/28];
    for (unsigned d=0;d<16;d++) {
        unsigned role=(d>>1)&1, row=(d/4)*2+(d&1);
        unsigned lba=rx_map[rx_layer].lba[role]+(e*8+row)*56;
        if (lba<V8C_PACKED_FIRST || !v8c_admitted(lba,56) ||
            ((d&1) && lba!=fc.lba[d-1]+56)) v8c_retain(c,181);
        fc.lba[d]=lba;
    }
    fc.next=fc.head=fc.tail=0;
    for (unsigned i=0;i<4;i++) fc.guard[i]=v8c_peek(c,fc_guard(i));
    fc.active=true;
    v8c_poke(c,V8C_MODE,0x53430006);
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b06) v8c_retain(c,182);
    v8c_poke(c,V8C_LIST,0x5353);
    if (v8c_peek(c,V8C_LIST)!=FC_ON) v8c_retain(c,183);
#ifndef EL_WRAP
    for (unsigned d=0;d<16;d++) fc_write_desc(c,d,!(d&1));
    m->hints+=8;
#endif
    ++m->lists;
}

/* HEAD is a completed prefix. BUSY can cover a different, later buffer.
 * Only the exact terminal word certifies quiescence for reuse or STOP. */
static void fc_observe(struct v8_image_c *c, unsigned need, bool drain)
{
    unsigned t=v8c_clock();
    for (;;) {
        unsigned raw=v8c_peek(c,V8C_LIST), h=(raw>>16)&63;
#ifdef EL_WRAP
        /* At most four jobs can be pending. A backward/stale HEAD therefore
         * advances past our published tail and must never certify release. */
        h=fc.head+((h-fc.head)&63u);
        fc_raw=raw;
#endif
        unsigned tail=fc.tail&63u;
        if ((raw&0xf000003fu)!=(FC_ON|tail) || h<fc.head || h>fc.tail ||
            v8c_clock()-t>TICKS_FROM_MS(1000)) v8c_retain(c,184);
        fc.head=h;
        if (drain ? raw==(FC_ON|(tail<<16)|tail) : h>=need) return;
    }
}
#ifdef EL_ROLL
/* Post four once, then only the page whose source PI has joined and
 * restored. No CART access is allowed during the split PI interval. */
static void fc_publish(struct v8_image_c *c,unsigned released)
{
    struct fc_totals *m=fc_stat+rh.phase;
    unsigned t=v8c_clock();
    if (!fc.active || fc.next!=released || fc.head<released ||
        fc.tail!=(released ? released+3 : 0) || released+4>FC_JOBS ||
        c->epoch!=sc64aux_pi_reset_count()) v8c_retain(c,186);
    for (unsigned d=fc.tail;d<released+4;d++) {
        bool hint=continuation && !(d&1);
        fc_write_desc(c,d,hint);
        m->hints+=hint;
    }
    fc_observe(c,released,false);
    fc_drained=fc_raw; /* Last observed status immediately before TAIL. */
    m->posted+=released+4-fc.tail;
    fc.tail=released+4;
    v8c_poke(c,FC_TAIL,fc.tail&63u);
    m->publish+=v8c_clock()-t;
}
#endif
static unsigned fc_read(struct v8_image_c *c,unsigned lba,uint32_t *selected)
{
    struct fc_totals *m=fc_stat+rh.phase;
#ifdef EL_WRAP
    unsigned j=rx_next;
#else
    unsigned j=rx_next%28;
#endif
#ifdef EL_ROLL
    unsigned d=j;
#else
    unsigned d=(j&~3u)+2*(j&1)+((j>>1)&1);
#endif
    if (!j) {
        unsigned t=v8c_clock();
        fc_open(c,m);
        m->setup+=v8c_clock()-t;
    }
    if (!fc.active || j>=FC_JOBS || j!=fc.next || fc.lba[fc_packet(d)]!=lba) v8c_retain(c,185);
#ifdef EL_ROLL
    if (!j) fc_publish(c,0);
    if (fc.tail<=j || fc.tail>j+4) v8c_retain(c,186);
    *selected=v8c_clock();
    fc_observe(c,d+1,d+1==FC_JOBS);
#else
    if (!(j&3)) {
        if (fc.tail!=j || fc.head!=j) v8c_retain(c,186);
        unsigned t=v8c_clock();
#ifdef EL_WRAP
        /* The caller has joined the previous quartet's last consumer. */
        fc_observe(c,j,true);
        fc_drained=fc_raw;
        for (unsigned k=j;k<j+4;k++) {
            bool hint=continuation && !(k&1);
            fc_write_desc(c,k,hint);
            m->hints+=hint;
        }
#endif
        fc.tail+=4;
        v8c_poke(c,FC_TAIL,fc.tail&63u);
        m->publish+=v8c_clock()-t;
        m->posted+=4;
    }
    *selected=v8c_clock();
    fc_observe(c,d+1,(j&3)==3);
#endif
    m->wait+=v8c_clock()-*selected;
    ++fc.next;
    return fc_cart(d);
}
static void fc_close(struct v8_image_c *c,struct fc_totals *m)
{
    unsigned t=v8c_clock();
    unsigned final=FC_JOBS&63u;
    if (fc.head!=FC_JOBS || fc.tail!=FC_JOBS || fc.next!=FC_JOBS ||
        v8c_peek(c,V8C_LIST)!=(FC_ON|(final<<16)|final)) v8c_retain(c,187);
    m->joined+=fc.head;
    unsigned stop=v8c_clock();
    v8c_poke(c,V8C_LIST,0);
    while (v8c_peek(c,V8C_LIST)&(FC_ON|FC_BUSY))
        if (v8c_clock()-stop>TICKS_FROM_MS(500)) v8c_retain(c,188);
    unsigned off=v8c_clock();
    m->off+=off-stop;
    while (v8c_clock()-off<TICKS_FROM_MS(5)) {}
    m->settle+=v8c_clock()-off;
    if (v8c_peek(c,V8C_LIST)&0xf0008000u) v8c_retain(c,189);
    v8c_poke(c,V8C_MODE,0x53430000);
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b00 || c->epoch!=sc64aux_pi_reset_count())
        v8c_retain(c,190);
    for (unsigned i=0;i<4;i++)
        if (fc.guard[i]!=v8c_peek(c,fc_guard(i))) v8c_retain(c,191);
    ++m->closed;
    fc.active=false;
    m->close+=v8c_clock()-t;
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
