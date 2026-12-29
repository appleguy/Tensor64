#include "v8_async_transport.h"

static bool overlaps(uint64_t a, uint32_t n, uint64_t b, uint32_t m)
{
    return a <= b ? b - a < n : a - b < m;
}

bool v8a_init(struct v8a_transport *t, const struct v8a_ops *ops, void *context,
              uint32_t sectors, const struct v8a_cart *cart, unsigned carts,
              const struct v8a_ram *ram, unsigned rams)
{
    if (!t || !ops || !ops->lookup || !ops->sd_issue || !ops->sd_poll ||
        !ops->pi_issue || !ops->pi_poll || !ops->prepare || !sectors ||
        !cart || !carts || carts > V8A_SLOTS || !ram || !rams || rams > V8A_SLOTS)
        return false;
    for (unsigned i = 0; i < carts; ++i) {
        if (!cart[i].capacity || (cart[i].addr | cart[i].capacity) % V8A_SECTOR ||
            (uint64_t)cart[i].addr + cart[i].capacity > (uint64_t)UINT32_MAX + 1)
            return false;
        for (unsigned j = 0; j < i; ++j)
            if (overlaps(cart[i].addr, cart[i].capacity, cart[j].addr, cart[j].capacity))
                return false;
    }
    for (unsigned i = 0; i < rams; ++i) {
        uintptr_t addr = (uintptr_t)ram[i].addr;
        if (!addr || !ram[i].capacity || (addr | ram[i].capacity) % 16 ||
            ram[i].capacity - 1 > UINTPTR_MAX - addr)
            return false;
        for (unsigned j = 0; j < i; ++j)
            if (overlaps(addr, ram[i].capacity, (uintptr_t)ram[j].addr, ram[j].capacity))
                return false;
    }
    *t = (struct v8a_transport){
        .ops = ops, .context = context, .image_sectors = sectors,
        .carts = carts, .rams = rams, .sd = -1, .pi = -1, .pi_cart = -1
    };
    for (unsigned i = 0; i < carts; ++i) t->cart[i] = cart[i];
    for (unsigned i = 0; i < rams; ++i) t->ram[i] = ram[i];
    return true;
}

static bool valid_band(const struct v8a_transport *t, const struct v8a_band *b,
                       unsigned cart)
{
    return b->padded && b->padded % V8A_SECTOR == 0 &&
           b->padded <= t->cart[cart].capacity &&
           b->sector < t->image_sectors &&
           b->padded / V8A_SECTOR <= t->image_sectors - b->sector &&
           b->payload < V8A_SECTOR && b->payload < b->padded &&
           b->payload % 16 == 0 && b->valid && b->valid % 8 == 0 &&
           b->valid <= b->padded - b->payload;
}

enum v8a_result v8a_issue_sd(struct v8a_transport *t, const struct v8a_route *route,
    struct v8a_step step, unsigned cart, struct v8a_ticket *out)
{
    if (!out || t->fault || !route || route->layer >= 12 || step.rank >= 4 ||
        (unsigned)step.role > V8A_DOWN || cart >= t->carts ||
        t->generation == UINT64_MAX)
        return V8A_ERROR;
    for (unsigned i = 0; i < 4; ++i) {
        if (route->expert[i] >= 24) return V8A_ERROR;
        for (unsigned j = 0; j < i; ++j)
            if (route->expert[i] == route->expert[j]) return V8A_ERROR;
    }
    if (t->sd >= 0 || t->pi >= 0 || t->cs[cart].state != V8A_FREE)
        return V8A_WAIT;
    struct v8a_band b;
    if (!t->ops->lookup(t->context, route->layer, step.role,
                        route->expert[step.rank], step.row_start, &b))
        return V8A_ERROR;
    return v8a_issue_extent(t, &b, cart, out);
}

enum v8a_result v8a_issue_extent(struct v8a_transport *t, const struct v8a_band *b,
    unsigned cart, struct v8a_ticket *out)
{
    if (!out || !b || t->fault || cart >= t->carts ||
        t->generation == UINT64_MAX || !valid_band(t, b, cart))
        return V8A_ERROR;
    if (t->sd >= 0 || t->pi >= 0 || t->cs[cart].state != V8A_FREE)
        return V8A_WAIT;
    t->cs[cart] = (struct v8a_slot){V8A_ACTIVE, ++t->generation, *b};
    t->sd = (int)cart;
    if (!t->ops->sd_issue(t->context, b->sector, b->padded / V8A_SECTOR, t->cart[cart].addr)) {
        t->fault = true;
        return V8A_ERROR;
    }
    *out = (struct v8a_ticket){cart, t->generation};
    return V8A_READY;
}

enum v8a_result v8a_issue_pi(struct v8a_transport *t, struct v8a_ticket cart,
    unsigned ram, struct v8a_ticket *out)
{
    if (!out || t->fault || cart.slot >= t->carts || ram >= t->rams ||
        t->generation == UINT64_MAX)
        return V8A_ERROR;
    struct v8a_slot *source = &t->cs[cart.slot];
    if (!cart.generation || source->generation != cart.generation ||
        source->state == V8A_FREE || source->state == V8A_HELD)
        return V8A_ERROR;
    if (source->state != V8A_COMPLETE || t->pi >= 0 ||
        (t->sd >= 0 && !t->ops->pi_during_sd) ||
        t->rs[ram].state != V8A_FREE)
        return V8A_WAIT;
    struct v8a_band b = source->band;
    struct v8a_ram dest = t->ram[ram];
    if (b.valid > dest.capacity) return V8A_ERROR;
    if (!t->ops->prepare(t->context, dest.addr, dest.capacity, &b,
                         !dest.read_only || !t->reused[ram])) {
        t->fault = true;
        return V8A_ERROR;
    }
    source->state = V8A_HELD;
    t->rs[ram] = (struct v8a_slot){V8A_ACTIVE, ++t->generation, b};
    t->pi = (int)ram;
    t->pi_cart = (int)cart.slot;
    if (!t->ops->pi_issue(t->context, t->cart[cart.slot].addr + b.payload,
                          dest.addr, b.valid)) {
        t->fault = true;
        return V8A_ERROR;
    }
    *out = (struct v8a_ticket){ram, t->generation};
    return V8A_READY;
}

/* UNCERTAIN latches a fault without returning either lease. */
static bool retired(struct v8a_transport *t, enum v8a_poll status)
{
    if (status == V8A_BUSY) return false;
    if (status != V8A_DONE) t->fault = true;
    return status == V8A_DONE || status == V8A_FAILED_IDLE;
}

static void poll_engines(struct v8a_transport *t)
{
    if (t->pi >= 0 && retired(t, t->ops->pi_poll(t->context))) {
        t->rs[t->pi].state = t->fault ? V8A_FREE : V8A_COMPLETE;
        t->cs[t->pi_cart].state = V8A_FREE;
        t->pi = t->pi_cart = -1;
    }
    if (t->pi < 0 && t->sd >= 0 && retired(t, t->ops->sd_poll(t->context))) {
        t->cs[t->sd].state = t->fault ? V8A_FREE : V8A_COMPLETE;
        t->sd = -1;
    }
}

enum v8a_result v8a_progress(struct v8a_transport *t)
{
    if (t->fault) return V8A_ERROR;
    poll_engines(t);
    if (t->fault) return V8A_ERROR;
    return t->pi >= 0 || t->sd >= 0 ? V8A_WAIT : V8A_READY;
}

enum v8a_result v8a_join(struct v8a_transport *t, struct v8a_ticket ticket,
    const void **payload, struct v8a_band *band)
{
    if (!payload || !band) return V8A_ERROR;
    *payload = NULL;
    if (t->fault || ticket.slot >= t->rams || !ticket.generation)
        return V8A_ERROR;
    struct v8a_slot *s = &t->rs[ticket.slot];
    if (s->generation != ticket.generation) return V8A_ERROR;
    if (s->state == V8A_ACTIVE) return V8A_WAIT;
    if (s->state != V8A_COMPLETE) return V8A_ERROR;
    s->state = V8A_HELD;
    *payload = t->ram[ticket.slot].addr;
    *band = s->band;
    return V8A_READY;
}

bool v8a_release(struct v8a_transport *t, struct v8a_ticket ticket)
{
    if (ticket.slot >= t->rams) return false;
    struct v8a_slot *s = &t->rs[ticket.slot];
    if (s->state != V8A_HELD || s->generation != ticket.generation) return false;
    s->state = V8A_FREE;
    t->reused[ticket.slot] = true;
    return true;
}

bool v8a_forget_ram(struct v8a_transport *t, unsigned ram)
{
    if (ram >= t->rams || t->rs[ram].state != V8A_FREE) return false;
    t->reused[ram] = false;
    return true;
}

enum v8a_result v8a_drain(struct v8a_transport *t)
{
    t->fault = true;
    poll_engines(t);
    if (t->pi >= 0 || t->sd >= 0) return V8A_WAIT;
    for (unsigned i = 0; i < t->carts; ++i) t->cs[i].state = V8A_FREE;
    for (unsigned i = 0; i < t->rams; ++i)
        if (t->rs[i].state != V8A_HELD) t->rs[i].state = V8A_FREE;
    return V8A_READY;
}
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · GPT-6.2 Sol · trial-dlq.12.45.24 */
