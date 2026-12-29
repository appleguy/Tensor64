#ifndef T64_JOINT_GUEST_CONSUMER_H
#define T64_JOINT_GUEST_CONSUMER_H
#include "joint_guest.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { JG_DONE=0, JG_PAUSE=1, JG_BAD=-1, JG_FAULT=-2 };
enum { JG_EMPTY=0, JG_BUSY, JG_READY, JG_USED };
enum { JG_NONE=UINT16_MAX };

struct jg_cart {
    uint16_t request;
    uint8_t state;
    bool catalog, retained, released;
};
struct jg_ram {
    uint16_t request;
    uint8_t state, cart;
};
struct jg_cursor {
    const struct jg_action *stream;
    size_t next, length;
    int failure;
    uint16_t requests, used;
    uint8_t carts, rams;
    struct jg_cart *cart;
    struct jg_ram *ram;
    bool sd, pi;
#ifdef JG_ROLLING_SD
    uint8_t posted_sd, sd_credit;
#endif
#ifdef JG_DETACHED_SD
    bool detached_sd;
#endif
};

#ifdef JG_DETACHED_SD
/* A backend may acknowledge detached READY while keeping one different
 * page's next SD command pending. PI still owns the bus until restore. */
static inline void jg_enable_detached_sd(struct jg_cursor *s)
{
    s->detached_sd=true;
}
#endif

#ifdef JG_ROLLING_SD
/* One credit per pending SD descriptor. A cart slot remains busy after
 * SD_READY until a successful PI_JOIN_RESTORE releases its source. */
static inline bool jg_enable_rolling_sd(struct jg_cursor *s, unsigned credit)
{
    if (!credit || credit>=64 || credit>s->carts || s->stream)
        return false;
#ifdef JG_DETACHED_SD
    if (s->detached_sd) return false;
#endif
    s->sd_credit=credit;
    return true;
}
#endif

typedef int (*jg_step)(void *, const struct jg_action *);

/* A fresh session can be initialized only after the previous session has
 * closed with JG_DONE. The adapter supplies acknowledged initial carry. */
static inline void jg_init(struct jg_cursor *s, uint16_t requests,
                           struct jg_cart *cart, uint8_t carts,
                           struct jg_ram *ram, uint8_t rams)
{
    *s=(struct jg_cursor){.requests=requests,.cart=cart,.carts=carts,.ram=ram,.rams=rams};
    for (unsigned i=0;i<rams;i++) ram[i]=(struct jg_ram){0};
}

static inline bool jg_allowed(const struct jg_cursor *s,const struct jg_action *a,
                              const struct jg_cart *c,const struct jg_ram *r)
{
    bool ready=c->catalog || (c->state==JG_READY && c->request==a->request);
    bool same=r->request==a->request && r->cart==a->cart;
#ifdef JG_ROLLING_SD
    if (s->sd_credit) {
        switch (a->opcode) {
        case JG_SD_ISSUE:
            return !s->pi && !c->catalog && !c->retained && c->state==JG_EMPTY &&
                   s->posted_sd<s->sd_credit;
        case JG_SD_READY:
            return !s->pi && s->posted_sd && c->state==JG_BUSY && c->request==a->request;
        case JG_PI_ISSUE:
            return !s->pi && !c->catalog && ready && r->state==JG_EMPTY;
        case JG_KEEP:
        case JG_EVICT:
            return false;
        default:
            break;
        }
    }
#endif
    switch (a->opcode) {
    case JG_SD_ISSUE:
#ifdef JG_DETACHED_SD
        return !s->sd && !s->pi && !c->catalog && !c->retained &&
               (s->detached_sd ? (c->state==JG_EMPTY || c->released) : c->state!=JG_BUSY);
#else
        return !s->sd && !s->pi && !c->catalog && !c->retained && c->state!=JG_BUSY;
#endif
    case JG_SD_READY:
#ifdef JG_DETACHED_SD
        return s->sd && (!s->detached_sd || !s->pi) && c->state==JG_BUSY && c->request==a->request;
#else
        return s->sd && c->state==JG_BUSY && c->request==a->request;
#endif
    case JG_PI_ISSUE:
#ifdef JG_DETACHED_SD
        /* READY is a different cart slot from the single BUSY command.
         * Catalog PI and every ordinary backend keep the original fence. */
        return !s->pi && (!s->sd || (s->detached_sd && !c->catalog)) &&
               ready && r->state==JG_EMPTY;
#else
        return !s->pi && !s->sd && ready && r->state==JG_EMPTY;
#endif
    case JG_PI_JOIN_RESTORE:
        return s->pi && same && r->state==JG_BUSY;
    case JG_USE:
        return same && r->state==JG_READY && a->request==s->used;
    case JG_RELEASE:
        return same && r->state==JG_USED;
    case JG_KEEP:
        return !c->catalog && ready && c->released && !c->retained && a->request<s->used;
    case JG_EVICT:
        if (s->pi || s->sd || c->catalog || !c->retained || c->request==a->request)
            return false;
        for (unsigned i=0;i<s->rams;i++)
            if (s->ram[i].state!=JG_EMPTY && s->ram[i].cart==a->cart) return false;
        return true;
    default:
        return false;
    }
}

static inline void jg_ack(struct jg_cursor *s,const struct jg_action *a,
                          struct jg_cart *c,struct jg_ram *r)
{
    switch (a->opcode) {
    case JG_SD_ISSUE:
        *c=(struct jg_cart){.request=a->request,.state=JG_BUSY};
        s->sd=true;
#ifdef JG_ROLLING_SD
        if (s->sd_credit) ++s->posted_sd;
#endif
        break;
    case JG_SD_READY:
        c->state=JG_READY;
        s->sd=false;
#ifdef JG_ROLLING_SD
        if (s->sd_credit) s->sd=--s->posted_sd!=0;
#endif
        break;
    case JG_PI_ISSUE:
        *r=(struct jg_ram){.request=a->request,.state=JG_BUSY,.cart=a->cart};
        if (!c->catalog) c->released=false;
        s->pi=true;
        break;
    case JG_PI_JOIN_RESTORE:
        r->state=JG_READY;
        s->pi=false;
#ifdef JG_ROLLING_SD
        if (s->sd_credit) *c=(struct jg_cart){0};
#endif
        break;
    case JG_USE:
        r->state=JG_USED;
        ++s->used;
        break;
    case JG_RELEASE:
        r->state=JG_EMPTY;
        if (!c->catalog && c->state==JG_READY && c->request==a->request) c->released=true;
        break;
    case JG_KEEP:
        c->retained=true;
        break;
    case JG_EVICT:
        *c=(struct jg_cart){0};
        break;
    }
}

/* Steps acknowledge completed observations. PAUSE promises no side effect
 * from the unacknowledged call. Any error is sticky, including ambiguous
 * partial execution by an issue callback. No recovery/teardown is implied. */
static inline int jg_run(struct jg_cursor *s,const struct jg_action *rows,size_t count,
                         jg_step step,void *ctx)
{
    if (s->failure) return s->failure;
    if (!step || !rows || !s->requests || !s->cart || !s->ram || s->next>count)
        return s->failure=JG_BAD;
    if (s->stream && (s->stream!=rows || s->length!=count))
        return s->failure=JG_BAD;
    s->stream=rows;
    s->length=count;
    for (;s->next<count;++s->next) {
        const struct jg_action *a=rows+s->next;
        if (a->flags || a->request>=s->requests || a->cart>=s->carts || a->ram>=s->rams)
            return s->failure=JG_BAD;
        struct jg_cart *c=s->cart+a->cart;
        struct jg_ram *r=s->ram+a->ram;
        if (!jg_allowed(s,a,c,r)) return s->failure=JG_BAD;
        int rc=step(ctx,a);
        if (rc==JG_PAUSE) return rc;
        if (rc) return s->failure=rc<0 ? rc : JG_FAULT;
        jg_ack(s,a,c,r);
    }
    if (s->sd || s->pi || s->used!=s->requests) return s->failure=JG_BAD;
#ifdef JG_ROLLING_SD
    if (s->sd_credit)
        for (unsigned i=0;i<s->carts;i++)
            if (s->cart[i].state!=JG_EMPTY) return s->failure=JG_BAD;
#endif
    for (unsigned i=0;i<s->rams;i++)
        if (s->ram[i].state!=JG_EMPTY) return s->failure=JG_BAD;
#ifdef JG_DETACHED_SD
    if (s->detached_sd)
        for (unsigned i=0;i<s->carts;i++)
            if (s->cart[i].state==JG_READY && !s->cart[i].released)
                return s->failure=JG_BAD;
#endif
    return JG_DONE;
}
#endif
/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
