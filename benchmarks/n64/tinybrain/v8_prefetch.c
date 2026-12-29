#include "v8_prefetch.h"

static unsigned grant(unsigned count)
{
    return (1u << count) - 1u;
}

static unsigned expert(const struct v8p *p, const struct v8p_request *r)
{
    return p->route[r->position].expert[r->step.rank];
}

bool v8p_init(struct v8p *p, struct v8a_transport *t,
              const struct v8a_route *routes, unsigned n,
              const struct v8p_request *plan, unsigned count)
{
    if (!p || !t || !t->ops || t->fault || !routes || !n || n > V8P_POSITIONS ||
        !plan || !count || count > V8P_EXPERTS * 28 ||
        !t->carts || t->carts > V8A_SLOTS || !t->rams || t->rams > V8A_SLOTS)
        return false;
    *p = (struct v8p){.io=t, .route=routes, .plan=plan, .count=count, .stopped=true};
    for (unsigned i = 0; i < n; ++i) {
        if (routes[i].layer >= 12 || routes[i].layer != routes[0].layer)
            return false;
        for (unsigned j = 0; j < 4; ++j) {
            unsigned e = routes[i].expert[j];
            if (e >= V8P_EXPERTS || (p->members[e] & (1u << i))) return false;
            p->members[e] |= 1u << i;
        }
    }
    /* One bit per physical band in each expert. Reject position-major
     * duplicates instead of silently repeating their projected outputs. */
    uint32_t seen[V8P_EXPERTS] = {0};
    for (unsigned i = 0; i < count; ++i) {
        const struct v8p_request *r = &plan[i];
        unsigned role = r->step.role, row = r->step.row_start;
        if (!r->op_id || r->position >= n || r->step.rank >= 4 ||
            role > V8A_DOWN || row % 64 || row >= (role == V8A_DOWN ? 768u : 512u) ||
            (r->cart_mask & ~grant(t->carts)) || (r->ram_mask & ~grant(t->rams)))
            return false;
        unsigned e = expert(p, r);
        uint32_t bit = 1u << (role * 8 + row / 64);
        if (seen[e] & bit) return false;
        seen[e] |= bit;
    }
    p->stopped = false;
    return true;
}

/* Choose only among granted, compatible slots. Distinguish a temporary
 * hold from a band that cannot fit even after every consumer finishes. */
static int available(const struct v8a_transport *t, bool ram, unsigned mask,
                     uint32_t bytes)
{
    int result = -2;
    for (unsigned i = 0; i < (ram ? t->rams : t->carts); ++i) {
        if (mask && !(mask & (1u << i))) continue;
        if ((ram ? t->ram[i].capacity : t->cart[i].capacity) < bytes) continue;
        if ((ram ? t->rs[i].state : t->cs[i].state) == V8A_FREE) return (int)i;
        result = -1;
    }
    return result;
}

static bool issue_sd(struct v8p *p, unsigned limit, struct v8p_action *a)
{
    struct v8a_transport *t = p->io;
    if (p->sent == p->count) return true;
    const struct v8p_request *r = &p->plan[p->sent];
    a->op_id = r->op_id;
    if (p->sent >= limit) a->reason = V8P_DEPENDENCY;
    else if (t->pi >= 0) a->reason = V8P_PI_BUSY; /* SD control interlock */
    else if (t->sd >= 0) a->reason = V8P_SD_BUSY;
    else {
        const struct v8a_route *route = &p->route[r->position];
        a->reason = V8P_FAULT;
        if (!p->next_padded) {
            /* Check fit before any SD side effect. Keep the sizes on
             * backpressure. Transport resolves the live rank at issue. */
            struct v8a_band b;
            if (!t->ops->lookup(t->context, route->layer, r->step.role,
                                expert(p, r), r->step.row_start, &b)) return false;
            p->next_padded = b.padded;
            p->next_valid = b.valid;
        }
        int slot = available(t, false, r->cart_mask, p->next_padded);
        if (slot == -2 || available(t, true, r->ram_mask, p->next_valid) == -2) {
            a->reason = V8P_NO_GRANT;
            return false;
        }
        if (slot < 0) a->reason = V8P_CART_FULL;
        else {
            enum v8a_result rc = v8a_issue_sd(t, route, r->step, (unsigned)slot,
                                               &a->ticket);
            if (rc == V8A_ERROR) return false;
            if (rc == V8A_WAIT) a->reason = V8P_CART_FULL;
            else {
                a->reason = V8P_ISSUED;
                p->cart[p->sent++ % V8A_SLOTS] = a->ticket;
                p->next_padded = 0;
            }
        }
    }
    return true;
}

static bool issue_pi(struct v8p *p, unsigned limit, struct v8p_action *a)
{
    struct v8a_transport *t = p->io;
    if (p->copied == p->count) return true;
    const struct v8p_request *r = &p->plan[p->copied];
    a->op_id = r->op_id;
    if (p->copied >= limit) a->reason = V8P_DEPENDENCY;
    else if (t->pi >= 0) a->reason = V8P_PI_BUSY;
    else if (p->copied == p->sent) a->reason = V8P_DEPENDENCY;
    else {
        struct v8a_ticket source = p->cart[p->copied % V8A_SLOTS];
        const struct v8a_slot *s = &t->cs[source.slot];
        int slot = available(t, true, r->ram_mask, s->band.valid);
        if (slot == -2) {
            a->reason = V8P_NO_GRANT;
            return false;
        }
        if (s->state == V8A_ACTIVE) a->reason = V8P_SD_BUSY;
        else if (slot < 0) a->reason = V8P_RAM_FULL;
        else {
            a->reason = V8P_FAULT;
            enum v8a_result rc = v8a_issue_pi(t, source, (unsigned)slot, &a->ticket);
            if (rc == V8A_ERROR) return false;
            if (rc == V8A_WAIT) a->reason = V8P_SD_BUSY;
            else {
                a->reason = V8P_ISSUED;
                p->ram[p->copied++ % V8A_SLOTS] = a->ticket;
            }
        }
    }
    return true;
}

static unsigned first_position(uint32_t mask)
{
    return (unsigned)__builtin_ctz(mask); /* nonempty by live anchor */
}

static bool offer(struct v8p *p, struct v8p_ready ready, struct v8p_report *out)
{
    if (p->used == p->count) return true;
    const struct v8p_request *r = &p->plan[p->used];
    struct v8p_use *u = &out->use;
    unsigned e = expert(p, r);
    uint32_t members = p->members[e];
    uint32_t pending = p->payload ? p->remaining : members;
    u->action.op_id = r->op_id;
    u->position = first_position(pending);
    for (u->rank = 0; u->rank < 4; ++u->rank)
        if (p->route[u->position].expert[u->rank] == e) break;
    if (p->used < p->copied) u->action.ticket = p->ram[p->used % V8A_SLOTS];
    if (p->outstanding) u->action.reason = V8P_CONSUMER;
    else if (p->used >= ready.use || !(ready.positions & (1u << u->position)))
        u->action.reason = V8P_DEPENDENCY;
    else if (p->used == p->sent) u->action.reason = out->sd.reason;
    else if (p->used == p->copied) {
        /* A closed PI edge can overlap an unobserved SD completion.
         * Charge the head's earlier unfinished stage first, once. */
        unsigned slot = p->cart[p->used % V8A_SLOTS].slot;
        u->action.reason = p->io->cs[slot].state == V8A_ACTIVE
                           ? V8P_SD_BUSY : out->pi.reason;
    }
    else {
        if (!p->payload) {
            u->action.reason = V8P_FAULT;
            enum v8a_result rc = v8a_join(p->io, u->action.ticket, &p->payload, &p->band);
            if (rc == V8A_ERROR) return false;
            if (rc == V8A_WAIT) {
                u->action.reason = V8P_PI_BUSY;
                return true;
            }
            p->remaining = pending;
        }
        u->action.reason = V8P_OFFERED;
        u->first = pending == members;
        u->last = !(pending & (pending - 1u));
        u->band = p->band;
        u->payload = p->payload;
        p->outstanding = true;
    }
    return true;
}

bool v8p_pump(struct v8p *p, struct v8p_ready ready, struct v8p_report *out)
{
    if (!out) return false;
    *out = (struct v8p_report){0};
    if (!p || p->stopped || !p->io) return false;
    if (ready.sd > p->count || ready.pi > p->count || ready.use > p->count ||
        v8a_progress(p->io) == V8A_ERROR) {
        out->use.action.reason = V8P_FAULT;
        if (p->used < p->count) out->use.action.op_id = p->plan[p->used].op_id;
        p->stopped = true;
        return false;
    }
    if (!issue_sd(p, ready.sd, &out->sd) ||
        !issue_pi(p, ready.pi, &out->pi) ||
        !offer(p, ready, out)) {
        p->stopped = true;
        return false;
    }
    return true;
}

bool v8p_finish(struct v8p *p, const struct v8p_use *u)
{
    if (!p || p->stopped || !p->outstanding || !u) return false;
    struct v8a_ticket ticket = p->ram[p->used % V8A_SLOTS];
    if (u->action.reason != V8P_OFFERED ||
        u->action.op_id != p->plan[p->used].op_id ||
        u->action.ticket.slot != ticket.slot ||
        u->action.ticket.generation != ticket.generation ||
        u->position != first_position(p->remaining) || u->rank >= 4 ||
        p->route[u->position].expert[u->rank] != expert(p, &p->plan[p->used]))
        return false;
    p->outstanding = false;
    p->remaining &= p->remaining - 1u;
    if (!p->remaining) {
        if (!v8a_release(p->io, ticket)) {
            p->stopped = true;
            return false;
        }
        p->payload = NULL;
        ++p->used;
    }
    return true;
}

enum v8a_result v8p_abort(struct v8p *p, bool consumers_idle)
{
    if (!p || !p->io) return V8A_ERROR;
    p->stopped = true;
    enum v8a_result rc = v8a_drain(p->io);
    if (rc != V8A_READY) return rc;
    if (!consumers_idle) return V8A_WAIT;
    if (p->payload && !v8a_release(p->io, p->ram[p->used % V8A_SLOTS]))
        return V8A_ERROR;
    p->payload = NULL;
    p->outstanding = false;
    return V8A_READY;
}

bool v8p_charge(struct v8p_cost *c, const struct v8p_report *r,
                const uint64_t *ticks, bool exclusive_wait)
{
    if (!c || !r || (unsigned)r->sd.reason >= V8P_REASONS ||
        (unsigned)r->pi.reason >= V8P_REASONS ||
        (unsigned)r->use.action.reason >= V8P_REASONS ||
        (exclusive_wait && r->use.action.reason <= V8P_OFFERED)) return false;
    if (!ticks) {
        ++c->unpriced;
        return true;
    }
    if (*ticks > UINT64_MAX - c->elapsed) return false;
    c->elapsed += *ticks;
    c->sd[r->sd.reason] += *ticks;
    c->pi[r->pi.reason] += *ticks;
    if (exclusive_wait) c->wait[r->use.action.reason] += *ticks;
    return true;
}
/* Codex GPT-6 · 01a2bfff-4f15-7981-bd5b-7fcc6dfe70c3 · trial-r79 */
