#include "v8_staged_runner.h"

typedef struct v8s_runner runner;
enum { BOUNDARY = V8X_BANDS };

static const struct v8x_batch *batch(const runner *r)
{
    return r->cfg.plan->batches + r->index;
}

static void emit(runner *r, enum v8s_kind kind, unsigned i, uint32_t consumer,
                 enum v8a_poll sample, const struct v8p_report *report)
{
    if (!r->cfg.observe) return;
    const struct v8x_batch *b = r->index < r->cfg.plan->count ? batch(r) : NULL;
    if (kind == V8S_DOWN_DONE) b = batch(r) - 1;
    struct v8s_event e = {
        .source=r->cfg.source, .kind=kind, .batch=b, .consumer_id=consumer,
        .sample=sample, .report=report
    };
    if (b && i < BOUNDARY) {
        e.op = &b->ops[i];
        e.cart = r->cart[i];
        e.ram = r->ram[i];
    }
    r->cfg.observe(r->cfg.observer, &e);
}

static void event(runner *r, enum v8s_kind kind, unsigned i)
{
    emit(r, kind, i, 0, V8A_BUSY, NULL);
}

static void fail(runner *r, unsigned i)
{
    if (r->state == V8S_FAILED) return;
    r->state = V8S_FAILED;
    uint32_t consumer = i == r->policy.used ? r->active.consumer_id : 0;
    emit(r, V8S_FAILURE, i, consumer, V8A_BUSY, NULL);
}

/* The transport calls these observers synchronously. It remains the only
 * owner of engine state, slot transitions, preparation and generation IDs.
 * Flush a retired cart before any same-checkpoint reassignment. */
static void retired_cart(runner *r)
{
    unsigned i = r->pi_index;
    if (!(r->cart_live & r->ram_live & (1u << i))) return;
    if (r->io.cs[r->cart[i].slot].state != V8A_FREE) return;
    r->cart_live &= ~(1u << i);
    event(r, r->state == V8S_FAILED ? V8S_CART_CANCEL : V8S_CART_RELEASE, i);
}

static bool lookup(void *ctx, unsigned layer, enum v8a_role role, unsigned expert,
                   unsigned row, struct v8a_band *out)
{
    runner *r = ctx;
    retired_cart(r);
    return r->cfg.ops->lookup(r->cfg.backend, layer, role, expert, row, out);
}

static bool issue_sd(void *ctx, uint32_t sector, uint32_t sectors, uint32_t cart)
{
    runner *r = ctx;
    unsigned i = r->sd_index = r->policy.sent;
    unsigned slot = (unsigned)r->io.sd;
    r->cart[i] = (struct v8a_ticket){slot, r->io.cs[slot].generation};
    r->cart_live |= 1u << i;
    bool ok = r->cfg.ops->sd_issue(r->cfg.backend, sector, sectors, cart);
    if (ok) event(r, V8S_SD_ISSUE, i);
    else fail(r, i);
    return ok;
}

static enum v8a_poll poll_sd(void *ctx)
{
    runner *r = ctx;
    retired_cart(r);
    unsigned i = r->sd_index;
    enum v8a_poll result = r->cfg.ops->sd_poll(r->cfg.backend);
    emit(r, V8S_SD_SAMPLE, i, 0, result, NULL);
    if (result == V8A_DONE && r->state == V8S_RUNNING) event(r, V8S_SD_READY, i);
    if (result != V8A_DONE && result != V8A_BUSY) fail(r, i);
    return result;
}

static bool prepare(void *ctx, void *ram, uint32_t bytes,
                    const struct v8a_band *band, bool full)
{
    runner *r = ctx;
    retired_cart(r);
    bool ok = r->cfg.ops->prepare(r->cfg.backend, ram, bytes, band, full);
    if (!ok) fail(r, r->policy.copied);
    return ok;
}

static bool issue_pi(void *ctx, uint32_t cart, void *ram, uint32_t bytes)
{
    runner *r = ctx;
    unsigned i = r->pi_index = r->policy.copied;
    unsigned slot = (unsigned)r->io.pi;
    r->ram[i] = (struct v8a_ticket){slot, r->io.rs[slot].generation};
    r->ram_live |= 1u << i;
    bool ok = r->cfg.ops->pi_issue(r->cfg.backend, cart, ram, bytes);
    if (ok) event(r, V8S_PI_ISSUE, i);
    else fail(r, i);
    return ok;
}

static enum v8a_poll poll_pi(void *ctx)
{
    runner *r = ctx;
    unsigned i = r->pi_index;
    enum v8a_poll result = r->cfg.ops->pi_poll(r->cfg.backend);
    emit(r, V8S_PI_SAMPLE, i, 0, result, NULL);
    if (result == V8A_DONE && r->state == V8S_RUNNING) event(r, V8S_PI_READY, i);
    if (result != V8A_DONE && result != V8A_BUSY) fail(r, i);
    return result;
}

/* v8x_validate requires a complete synchronous callback table. Never
 * dispatch through it. The staged path uses only the manifest lookup. */
static bool no_read(void *c, const struct v8x_batch *b, const struct v8x_op *o,
                    const void **p)
{ (void)c; (void)b; (void)o; (void)p; return false; }
static bool no_project(void *c, const struct v8x_batch *b, const struct v8x_op *o,
                       unsigned i, const void *p)
{ (void)c; (void)b; (void)o; (void)i; (void)p; return false; }
static bool no_release(void *c, const struct v8x_op *o)
{ (void)c; (void)o; return false; }
static bool no_batch(void *c, const struct v8x_batch *b)
{ (void)c; (void)b; return false; }

enum v8x_result v8s_init(runner *r, const struct v8s_config *cfg)
{
    if (!r || r->state != V8S_EMPTY || !cfg || !cfg->ops ||
        (unsigned)cfg->source > V8S_SD_PI) return V8X_INVALID;
    const struct v8a_ops *a = cfg->ops;
    if (!a->lookup || !a->sd_issue || !a->sd_poll || !a->pi_issue ||
        !a->pi_poll || !a->prepare) return V8X_INVALID;
    const struct v8x_grant *g = cfg->grant;
    if (!g || !g->staged || !cfg->carts || !cfg->rams ||
        cfg->carts > g->carts || cfg->rams > g->rams ||
        g->image_bytes % V8A_SECTOR) return V8X_GRANT;
    const struct v8x_callbacks check = {
        a->lookup, no_read, no_project, no_release, no_batch, no_batch
    };
    enum v8x_result rc = v8x_validate(cfg->plan, cfg->live, g, &check, cfg->backend);
    if (rc != V8X_OK) return rc;
    for (unsigned k = 0; k < cfg->plan->count; ++k) {
        const struct v8x_batch *b = &cfg->plan->batches[k];
        if (!b->down_id) return V8X_EDGE; /* staged v1 requires whole fanout */
        for (unsigned i = 0; i < V8X_BANDS; ++i) {
            if (b->ops[i].cart != i % cfg->carts ||
                b->ops[i].ram != i % cfg->rams) return V8X_GRANT;
        }
    }
    /* Only physical cart SDRAM ranges are admissible payload sources.
     * The backend must establish PWD0 before accepting a PI issue. */
    for (unsigned i = 0; i < g->carts; ++i)
        if (g->cart[i].addr < 0x10000000u ||
            (uint64_t)g->cart[i].addr + g->cart[i].capacity > 0x14000000u)
            return V8X_GRANT;
    r->wrapped = (struct v8a_ops){
        lookup, issue_sd, poll_sd, issue_pi, poll_pi, prepare,
        .pi_during_sd = a->pi_during_sd
    };
    if (!v8a_init(&r->io, &r->wrapped, r, g->image_bytes / V8A_SECTOR,
                   g->cart, g->carts, g->ram, g->rams)) return V8X_GRANT;
    r->cfg = *cfg;
    r->state = V8S_ENTRY;
    return V8X_OK;
}

bool v8s_admit(runner *r, uint32_t completed_id)
{
    if (!r || r->state != V8S_ENTRY) return false;
    uint32_t expected = r->index ? batch(r)[-1].down_id : r->cfg.plan->route_id;
    if (!completed_id || completed_id != expected) return false;
    if (r->index) {
        event(r, V8S_DOWN_DONE, BOUNDARY);
        /* Native down may have written the shared landing. */
        for (unsigned i = 0; i < r->io.rams; ++i)
            if (!v8a_forget_ram(&r->io, i)) {
                fail(r, BOUNDARY);
                return false;
            }
    }
    if (r->index == r->cfg.plan->count) {
        r->state = V8S_DONE;
        return true;
    }
    if (!v8p_bind_batch(&r->policy, &r->io, r->cfg.live, batch(r), r->requests)) {
        fail(r, BOUNDARY);
        return false;
    }
    for (unsigned i = 0; i < V8X_BANDS; ++i)
        r->cart[i] = r->ram[i] = (struct v8a_ticket){0};
    r->consumer = 0;
    r->state = V8S_RUNNING;
    event(r, V8S_ADMIT, BOUNDARY);
    return true;
}

enum v8a_result v8s_step(runner *r, uint32_t ready_tiles, struct v8s_work *out)
{
    if (!out) return V8A_ERROR;
    *out = (struct v8s_work){0};
    if (!r || r->state != V8S_RUNNING) return V8A_ERROR;
    struct v8p *p = &r->policy;
    /* Permit only the next command on each rail in this batch. The pump
     * observes retirements before testing the ticket and slot guards. */
    struct v8p_ready ready = {
        p->sent + (p->sent < p->count),
        p->copied + (p->copied < p->sent),
        p->used + 1, ready_tiles
    };
    struct v8p_report report;
    bool ok = v8p_pump(p, ready, &report);
    retired_cart(r);
    unsigned i = p->used;
    emit(r, V8S_CHECKPOINT, i, 0, V8A_BUSY, &report);
    if (!ok) {
        fail(r, i);
        return V8A_ERROR;
    }
    if (!report.use.payload) return V8A_WAIT;
    const struct v8x_op *op = &batch(r)->ops[i];
    const struct v8x_consumer *c = &batch(r)->consumers[r->consumer];
    const struct v8p_use *u = &report.use;
    if (u->position != c->tile || u->rank != c->rank || u->action.op_id != op->op_id ||
        u->action.ticket.generation != r->ram[i].generation ||
        u->payload != r->io.ram[op->ram].addr || u->band.valid != op->valid_bytes ||
        (uint64_t)u->band.sector * V8A_SECTOR != op->image_offset ||
        u->last != (r->consumer + 1 == batch(r)->count)) {
        fail(r, i);
        return V8A_ERROR;
    }
    *out = r->active = (struct v8s_work){op, c, op->first_consumer_id+r->consumer, *u};
    if (u->first) event(r, V8S_JOIN, i);
    emit(r, V8S_OFFER, i, out->consumer_id, V8A_BUSY, NULL);
    return V8A_READY;
}

bool v8s_finish(runner *r, const struct v8s_work *w, enum v8a_result result)
{
    if (!r || r->state != V8S_RUNNING || !w || !r->active.consumer_id ||
        w->consumer_id != r->active.consumer_id || w->op != r->active.op ||
        w->consumer != r->active.consumer || w->use.payload != r->active.use.payload ||
        w->use.position != r->active.use.position || w->use.rank != r->active.use.rank ||
        w->use.action.op_id != r->active.use.action.op_id ||
        w->use.action.ticket.slot != r->active.use.action.ticket.slot ||
        w->use.action.ticket.generation != r->active.use.action.ticket.generation)
        return false;
    if (result == V8A_WAIT) return true;
    unsigned i = r->policy.used;
    if (result != V8A_READY) {
        fail(r, i);
        return false;
    }
    emit(r, V8S_ACK, i, w->consumer_id, V8A_BUSY, NULL);
    if (!v8p_finish(&r->policy, &r->active.use)) {
        fail(r, i);
        return false;
    }
    if (r->active.use.last) {
        r->ram_live &= ~(1u << i);
        emit(r, V8S_RAM_RELEASE, i, w->consumer_id, V8A_BUSY, NULL);
        r->consumer = 0;
    } else ++r->consumer;
    r->active = (struct v8s_work){0};
    if (r->policy.used == V8X_BANDS) r->state = V8S_DRAIN;
    return true;
}

bool v8s_drained(runner *r, enum v8a_result result)
{
    if (!r || r->state != V8S_DRAIN) return false;
    if (result == V8A_WAIT) return true;
    if (result != V8A_READY || r->io.sd >= 0 || r->io.pi >= 0 ||
        r->ram_live || r->cart_live) {
        fail(r, BOUNDARY);
        return false;
    }
    event(r, V8S_BATCH_DRAIN, BOUNDARY);
    ++r->index;
    r->state = V8S_ENTRY;
    return true;
}

enum v8a_result v8s_abort(runner *r, bool consumers_idle)
{
    if (!r || r->state == V8S_EMPTY || r->state == V8S_DONE) return V8A_ERROR;
    if (r->state == V8S_CANCELLED) return V8A_READY;
    fail(r, r->active.consumer_id ? r->policy.used : BOUNDARY);
    enum v8a_result rc = r->policy.io ? v8p_abort(&r->policy, consumers_idle)
                                     : v8a_drain(&r->io);
    for (unsigned i = 0; i < V8X_BANDS; ++i) {
        uint32_t bit = 1u << i;
        if ((r->cart_live & bit) && r->io.cs[r->cart[i].slot].state == V8A_FREE) {
            r->cart_live &= ~bit;
            event(r, V8S_CART_CANCEL, i);
        }
        if ((r->ram_live & bit) && r->io.rs[r->ram[i].slot].state == V8A_FREE) {
            r->ram_live &= ~bit;
            event(r, V8S_RAM_CANCEL, i);
        }
    }
    if (rc != V8A_READY) return rc;
    if (!consumers_idle) return V8A_WAIT;
    if (r->cart_live || r->ram_live) return V8A_ERROR;
    r->active = (struct v8s_work){0};
    r->state = V8S_CANCELLED;
    event(r, V8S_ABORT_DRAIN, BOUNDARY);
    return V8A_READY;
}
/* Codex GPT-6 · 01a2bfff-4f15-7981-bd5b-7fcc6dfe70c3 · trial-r79 */
