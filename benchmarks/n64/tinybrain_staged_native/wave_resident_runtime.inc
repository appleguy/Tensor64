/* One checked wave, admitted after live routing. The caller owns transport
 * and supplies persistent state and scratch until quiescent handback. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum wr_op { WR_BASE, WR_SELECT, WR_SD, WR_PI, WR_JOIN, WR_CONSUME, WR_FENCE };
enum wr_space { WR_CART, WR_RAM };

struct wr_band {
    const char *id, *image, *role;
    uint32_t layer, expert, row, offset, lba, sectors, bytes, valid, pi_offset;
};
struct wr_lease {
    struct wr_band band;
    const char *id, *ready, *prior, *prior_ready;
    unsigned space, acquire, release;
    uint32_t address, size, lo, hi, guard_before, guard_after;
    bool retained;
};
struct wr_transfer { struct wr_band band; int cart; unsigned ram; };
struct wr_event { const char *id; enum wr_op op; unsigned transfer; };
struct wr_wave {
    const struct wr_lease *leases;
    const struct wr_transfer *transfers;
    const struct wr_event *events;
    unsigned nleases, ntransfers, nevents;
    bool replay_only;
};
struct wr_state {
    const struct wr_lease *lease;
    uint32_t before, after;
};
struct wr_session {
    struct wr_state *carry, *active;
    unsigned carried, capacity;
    bool failed;
};
struct wr_io {
    /* Attest the current route fence and position/rank bindings for this wave. */
    bool (*admit)(void *, const struct wr_wave *);
    bool (*grant)(void *, const struct wr_lease *);
    bool (*guard)(void *, unsigned space, uint32_t address, uint32_t *value);
    bool (*release)(void *, const struct wr_lease *);
    /* SD returns only after ready. JOIN restores PI timing and joins DMA.
     * CONSUME returns only after the designated last use (SP/DMA and fold). */
    bool (*event)(void *, const struct wr_event *, const struct wr_band *,
                  uint32_t cart, uint32_t ram);
};

static bool wr_same_band(const struct wr_band *a, const struct wr_band *b)
{
    return !strcmp(a->id,b->id) && !strcmp(a->image,b->image) && !strcmp(a->role,b->role) &&
        a->layer==b->layer && a->expert==b->expert && a->row==b->row &&
        a->offset==b->offset && a->lba==b->lba && a->sectors==b->sectors &&
        a->bytes==b->bytes && a->valid==b->valid && a->pi_offset==b->pi_offset;
}

static bool wr_guards(const struct wr_io *io, void *ctx, struct wr_state *s, bool check)
{
    const struct wr_lease *l = s->lease;
    uint32_t lo = 0, hi = 0;
    if ((l->lo<l->address && !io->guard(ctx,l->space,l->guard_before,&lo)) ||
        (l->address+l->size<l->hi && !io->guard(ctx,l->space,l->guard_after,&hi))) return false;
    if (check) return lo==s->before && hi==s->after;
    s->before=lo;
    s->after=hi;
    return true;
}

/* Pass an independently checked, immutable descriptor. Its storage must
 * survive as long as the session can reference it in carry or fault state. */
static bool wave_resident_run(struct wr_session *s, const struct wr_wave *w,
    const struct wr_band *observed, unsigned count, bool replay,
    const struct wr_io *io, void *ctx)
{
    if (s->failed || (w->replay_only && !replay) || count!=w->ntransfers ||
        w->nleases>s->capacity) return false;
    for (unsigned i=0; i<count; ++i)
        if (!wr_same_band(&w->transfers[i].band, &observed[i])) return false;
    if (!io->admit(ctx,w)) return false;

    unsigned incoming=0;
    memset(s->active,0,s->capacity*sizeof *s->active);
    for (unsigned i=0; i<w->nleases; ++i) {
        const struct wr_lease *l=w->leases+i;
        if (!io->grant(ctx,l)) return false;
        if (!l->prior) continue;
        const struct wr_state *prior=NULL;
        for (unsigned j=0; j<s->carried; ++j) {
            const struct wr_lease *p=s->carry[j].lease;
            if (!strcmp(l->prior,p->id) && !strcmp(l->prior_ready,p->ready) &&
                l->space==p->space && l->address==p->address && l->lo==p->lo &&
                l->hi==p->hi && wr_same_band(&l->band,&p->band)) prior=s->carry+j;
        }
        if (!prior) return false;
        s->active[i]=*prior;
        s->active[i].lease=l;
        ++incoming;
    }
    if (incoming!=s->carried) return false;

    for (unsigned e=0; e<w->nevents; ++e) {
        for (unsigned i=0; i<w->nleases; ++i) {
            const struct wr_lease *l=w->leases+i;
            if (l->acquire!=e) continue;
            if (!l->prior) {
                for (unsigned j=0; j<w->nleases; ++j) {
                    const struct wr_lease *other=s->active[j].lease;
                    if (other && other->space==l->space && l->lo<other->hi && other->lo<l->hi)
                        goto fault;
                }
                s->active[i].lease=l;
            }
            if (!wr_guards(io,ctx,&s->active[i],l->prior!=NULL)) goto fault;
        }
        const struct wr_event *ev=w->events+e;
        if (ev->op!=WR_FENCE && ev->op!=WR_SELECT) {
            const struct wr_band *band=NULL;
            uint32_t cart=0,ram=0;
            if (ev->op!=WR_BASE) {
                const struct wr_transfer *t=w->transfers+ev->transfer;
                band=&t->band;
                if (ev->op!=WR_SD) {
                    if (!s->active[t->ram].lease) goto fault;
                    ram=w->leases[t->ram].address;
                }
                if (ev->op==WR_SD || ev->op==WR_PI || ev->op==WR_JOIN) {
                    if (t->cart<0 || !s->active[t->cart].lease) goto fault;
                    cart=w->leases[t->cart].address;
                    if (ev->op!=WR_SD) cart+=band->pi_offset;
                }
            }
            if (!io->event(ctx,ev,band,cart,ram)) goto fault;
        }
        for (unsigned i=0; i<w->nleases; ++i) {
            const struct wr_lease *l=w->leases+i;
            if (l->release!=e) continue;
            if (!s->active[i].lease || !wr_guards(io,ctx,&s->active[i],true)) goto fault;
            if (!l->retained) {
                if (!io->release(ctx,l)) goto fault;
                s->active[i].lease=NULL;
            }
        }
    }
    s->carried=0;
    for (unsigned i=0; i<w->nleases; ++i)
        if (s->active[i].lease) s->carry[s->carried++]=s->active[i];
    return true;
fault:
    s->failed=true;
    return false;
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
