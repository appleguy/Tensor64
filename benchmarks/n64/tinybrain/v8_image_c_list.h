#ifndef T64_V8_IMAGE_C_LIST_H
#define T64_V8_IMAGE_C_LIST_H
#include "v8_image_c.h"

/* One selected expert, immutable ticket from the packed-file mapper.
 * The caller owns both cart pages, the ring and the single RDRAM grant
 * throughout. No ordinary commands or competing callbacks while active.
 * All consumers of a returned payload must join before read or finish. */
enum {
    V8L_TAIL=0x1fff0054u, V8L_RING=0x1fff0800u,
    V8L_GATE=V8C_CART, V8L_UP=0x12010800u,
    V8L_SECTORS=112, V8L_PAGE=112*512, V8L_VALID=28416,
    V8L_BUSY=0x8000u, V8L_ON=0x80000000u
};
_Static_assert(V8L_GATE+V8L_PAGE+4<=V8C_CART+128*512 &&
               V8C_CART+128*512+4<=V8L_UP-4 &&
               V8L_UP+V8L_PAGE+4<=0x12020000, "page or guard overlap");

struct v8c_list {
    struct v8_image_c *c;
    void *landing;
    bool overlap,active,handback;
    unsigned tail,head,reads;
    uint32_t lba[8],guard[4],raw;
    /* Count. Elapsed from TAIL includes all intervening work. Only exposed
     * poll, cache and PI are disjoint. PI ends at observed idle. */
    uint32_t posted[8],elapsed[8],poll[8],cache[16],pi[16],settle;
};

static inline uint32_t v8l_guard(unsigned i)
{
    unsigned base=i<2 ? V8L_GATE : V8L_UP;
    return (i&1) ? base+V8L_PAGE : base-4;
}

static inline void v8l_join(struct v8c_list *s)
{
    struct v8_image_c *c=s->c;
    uint32_t start=v8c_clock();
    if (s->head==s->tail) return;
    for (;;) {
        uint32_t raw=s->raw=v8c_peek(c,V8C_LIST);
        unsigned h=(raw>>16)&63;
        uint32_t now=v8c_clock();
        if (!(raw&V8L_ON) || (raw&0x70000000u) || (raw&63)!=s->tail ||
            (h!=s->head && h!=s->tail) || now-start>TICKS_FROM_MS(1000))
            v8c_retain(c,141);
        if (h==s->tail && !(raw&V8L_BUSY)) {
            s->elapsed[s->head]=now-s->posted[s->head];
            s->poll[s->head]=now-start;
            s->head=h;
            return;
        }
    }
}

static inline void v8l_post(struct v8c_list *s)
{
    if (s->head!=s->tail || s->tail>=8) v8c_retain(s->c,142);
    s->posted[s->tail]=v8c_clock();
    v8c_poke(s->c,V8L_TAIL,++s->tail);
}

static inline int v8c_list_begin(struct v8c_list *s,struct v8_image_c *c,
                                void *landing,const uint32_t lba[8],bool overlap)
{
    if (!s || !c || !c->active || !c->acquired || c->failure) return -1;
    if (s->c || s->active || s->handback || s->head || s->tail || s->reads ||
        !lba || !v8c_landing(landing,V8L_VALID)) return v8c_fail(c,143);
    for (unsigned i=0;i<8;i++) {
        if (lba[i]<V8C_PACKED_FIRST || !v8c_admitted(lba[i],V8L_SECTORS))
            return v8c_fail(c,144);
        for (unsigned j=0;j<i;j++)
            if (lba[i]<lba[j]+V8L_SECTORS && lba[j]<lba[i]+V8L_SECTORS)
                return v8c_fail(c,144);
        s->lba[i]=lba[i];
    }
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b00 ||
        (v8c_peek(c,V8C_LIST)&(V8L_ON|V8L_BUSY)) || c->epoch!=sc64aux_pi_reset_count())
        v8c_retain(c,145);
    s->c=c;
    s->landing=landing;
    s->overlap=overlap;
    for (unsigned i=0;i<4;i++) s->guard[i]=v8c_peek(c,v8l_guard(i));
    v8c_poke(c,V8C_MODE,0x53430006);
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b06) v8c_retain(c,146);
    v8c_poke(c,V8C_LIST,0x5353);
    if (v8c_peek(c,V8C_LIST)!=V8L_ON) v8c_retain(c,147);
    for (unsigned i=0;i<8;i++) {
        unsigned a=V8L_RING+16*i;
        v8c_poke(c,a,((V8L_SECTORS-1)<<4)|5);
        v8c_poke(c,a+4,((i&1)?V8L_UP:V8L_GATE)-0x10000000);
        v8c_poke(c,a+8,V8L_PAGE);
        v8c_poke(c,a+12,s->lba[i]);
    }
    s->active=true;
    return 0;
}

static inline int v8c_list_read(struct v8c_list *s,uint32_t lba,void *landing)
{
    if (!s || !s->active || s->c->failure) return -1;
    struct v8_image_c *c=s->c;
    unsigned i=s->reads, idx=(i/4)*2+(i&1), half=(i>>1)&1;
    if (i>=16 || landing!=s->landing || lba!=s->lba[idx]+56*half)
        return v8c_fail(c,148);
    if ((i&3)==0) {
        /* Both previous pages were consumed serially, then released. */
        v8l_post(s);
        v8l_join(s);
        v8l_post(s);
        if (!s->overlap) v8l_join(s);
    } else if ((i&3)==1) v8l_join(s);
    if (s->head<=idx || (v8c_peek(c,V8C_MODE)>>16)!=0x5b06) v8c_retain(c,149);
    unsigned cart=((i&1)?V8L_UP:V8L_GATE)+half*56*512;
    uint32_t t=v8c_clock();
    data_cache_hit_writeback_invalidate(landing,V8L_VALID);
    s->cache[i]=v8c_clock()-t;
    v8c_tune(V8C_PWD0);
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,150);
    v8c_idle(c);
    t=v8c_clock();
    dma_read_raw_async(landing,cart,V8L_VALID);
    c->first_pi=*PI_STATUS;
    if (c->first_pi&4u) v8c_retain(c,151);
    v8c_idle(c);
    s->pi[i]=v8c_clock()-t;
    *PI_STATUS=2;
    MEMORY_BARRIER();
    v8c_idle(c);
    if (v8c_tuple()!=V8C_PWD0) v8c_retain(c,152);
    v8c_tune(V8C_BOOT);
    if (v8c_tuple()!=V8C_BOOT || c->epoch!=sc64aux_pi_reset_count()) v8c_retain(c,153);
    if (!(c->first_pi&1u)) return v8c_fail(c,154);
    ++s->reads;
    return 0;
}

static inline int v8c_list_finish(struct v8c_list *s)
{
    if (!s || !s->active) return -1;
    struct v8_image_c *c=s->c;
    /* OFF is not a cancellation. Even on an early consumer failure, join
     * any published descriptor before touching the enable register. */
    v8l_join(s);
    uint32_t raw=s->raw=v8c_peek(c,V8C_LIST);
    if (raw!=(V8L_ON|(s->tail<<16)|s->tail))
        v8c_retain(c,155);
    uint32_t t=v8c_clock();
    v8c_poke(c,V8C_LIST,0);
    while (v8c_peek(c,V8C_LIST)&(V8L_ON|V8L_BUSY))
        if (v8c_clock()-t>TICKS_FROM_MS(500)) v8c_retain(c,156);
    uint32_t off=v8c_clock();
    while (v8c_clock()-off<TICKS_FROM_MS(5)) {}
    s->settle=v8c_clock()-t;
    if (v8c_peek(c,V8C_LIST)&(V8L_ON|V8L_BUSY) ||
        (v8c_peek(c,V8C_MODE)>>16)!=0x5b06) v8c_retain(c,157);
    v8c_poke(c,V8C_MODE,0x53430000);
    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b00 || c->epoch!=sc64aux_pi_reset_count())
        v8c_retain(c,158);
    bool intact=true;
    for (unsigned i=0;i<4;i++)
        if (s->guard[i]!=v8c_peek(c,v8l_guard(i))) intact=false;
    if (!intact) v8c_fail(c,159);
    s->handback=intact;
    s->active=false;
    if (s->reads!=16) v8c_fail(c,160);
    return c->failure ? -1 : 0;
}
#endif
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
