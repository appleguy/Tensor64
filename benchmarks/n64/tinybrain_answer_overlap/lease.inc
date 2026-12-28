/* One SC64 SD command and one PI read may be live, on different pages.
 * Backend status and command operations must be called at PI idle. */
#ifndef TB_SERIAL
#define TB_SERIAL 0
#endif

enum { PAGE = 0x20000, STAGE_SECTOR = 512, MAX_SECTORS = 254 };
enum lease_state { EMPTY, SD, CART_READY, PI, RAM_READY };
enum fault { NONE, BAD_PLAN, SD_FAILED, PI_FAILED, HAND_BACK };
enum edge { LOCAL, MATRIX, EXPERT_EDGE, EDGES };

static struct lease {
    struct ahead_request request;
    enum lease_state state;
    unsigned page;
    enum edge edge;
} pending;

static struct {
    struct ahead_request current, next;
    enum edge edge;
    bool valid;
} plan;

static struct {
    uint64_t calls, sectors, sdk_calls, sdk_sectors, sd_calls, sd_sectors;
    uint64_t pi_calls, pi_bytes, sd_poll, pi_poll, work, tail, drain;
    uint64_t offers[EDGES], sd[EDGES], pi[EDGES];
} stats;

static bool enabled, sd_live, pi_live;
static enum fault fault;
static uint32_t scratch;

static bool same(struct ahead_request req, void *dst, uint32_t lba, uint32_t n)
{
    return req.dst == dst && req.lba == lba && req.count == n;
}

static bool eligible(struct ahead_request req)
{
    return req.count >= 2 && req.count <= MAX_SECTORS &&
           tb_landing_id(req.dst, req.count * STAGE_SECTOR) >= 0;
}

static int offer(struct ahead_request current, struct ahead_request next, enum edge edge)
{
    if (!enabled || !eligible(current) || !eligible(next) ||
        tb_landing_id(current.dst, current.count * STAGE_SECTOR) ==
        tb_landing_id(next.dst, next.count * STAGE_SECTOR))
        return 0;
    if (fault || plan.valid || pending.state == PI) {
        fault = BAD_PLAN;
        return -1;
    }
    plan.current = current;
    plan.next = next;
    plan.edge = edge;
    plan.valid = true;
    ++stats.offers[edge];
    return 0;
}

static uint32_t cart_addr(unsigned page)
{
    return 0x10000000u + scratch + page * PAGE + STAGE_SECTOR;
}

static bool begin_sd(struct lease *owner)
{
    if (sd_live || pi_live || !stock_sd_select(owner->request.lba)) {
        fault = SD_FAILED;
        return false;
    }
    sd_live = true;
    stock_sd_start(cart_addr(owner->page), owner->request.count);
    ++stats.sd_calls;
    stats.sd_sectors += owner->request.count;
    ++stats.sd[owner->edge];
    return true;
}

static bool finish_sd(struct lease *owner, bool wait)
{
    uint32_t status = 0x80000000u;
    if (pi_live || !stock_sd_status(wait, &status)) {
        if (wait || pi_live) fault = SD_FAILED;
        return false;
    }
    sd_live = false;
    if (status & 0x40000000u) {
        fault = SD_FAILED;
        return false;
    }
    owner->state = CART_READY;
    return true;
}

static bool begin_pi(struct lease *owner)
{
    const unsigned bytes = owner->request.count * STAGE_SECTOR;
    if (pi_live || !stock_pi_start(owner->request.dst, cart_addr(owner->page), bytes)) {
        fault = PI_FAILED;
        return false;
    }
    pi_live = true;
    owner->state = PI;
    ++stats.pi_calls;
    stats.pi_bytes += bytes;
    ++stats.pi[owner->edge];
    return true;
}

static bool finish_pi(struct lease *owner)
{
    const int result = stock_pi_finish();
    if (result != 1) {
        pi_live = result < 0;
        fault = PI_FAILED;
        return false;
    }
    pi_live = false;
    owner->state = RAM_READY;
    return true;
}

int tb_band_progress(bool terminal, bool paired_q4)
{
    (void)paired_q4;
    if (TB_SERIAL || pending.state == EMPTY || pending.state == RAM_READY)
        return 0;
    const uint64_t begin = tick();
    if (pending.state == PI) {
        if (!terminal) ++stats.pi_poll;
        if (terminal || !stock_pi_busy())
            finish_pi(&pending);
    } else if (!terminal && pending.state == SD) {
        ++stats.sd_poll;
        if (finish_sd(&pending, false))
            begin_pi(&pending);
    }
    if (terminal) stats.tail += tick() - begin;
    else stats.work += tick() - begin;
    return fault ? -1 : 0;
}

static int stock_read(void *dst, uint32_t lba, uint32_t n, bool direct)
{
    if (fault)
        return -1;
    bool carried = pending.state != EMPTY;
    if (!carried && !plan.valid) {
        ++stats.sdk_calls;
        const int rc = __real_cart_card_rd_dram(dst, lba, n);
        if (!rc) stats.sdk_sectors += n;
        return rc;
    }
    if (!direct || (carried && !same(pending.request, dst, lba, n)) ||
        (plan.valid && !same(plan.current, dst, lba, n))) {
        fault = BAD_PLAN;
        return -1;
    }
    struct lease current = carried ? pending : (struct lease){
        {dst, lba, n}, SD, 0, LOCAL
    };
    if (((TB_SERIAL || !carried) && !begin_sd(&current)) ||
        (current.state == SD && !finish_sd(&current, true)))
        return -1;
    if (current.state != CART_READY && current.state != RAM_READY) {
        fault = BAD_PLAN;
        return -1;
    }

    pending.state = EMPTY;
    if (plan.valid) {
        pending = (struct lease){plan.next, SD, current.page ^ 1u, plan.edge};
        plan.valid = false;
        /* Serialized pending is a planned descriptor with no live owner. */
        if (!TB_SERIAL && !begin_sd(&pending))
            return -1;
    }
    if (current.state == CART_READY &&
        (!begin_pi(&current) || !finish_pi(&current)))
        return -1;
    return 0;
}

static bool drain(void)
{
    const uint64_t begin = tick();
    const bool dropped = pending.state != EMPTY || plan.valid;
    if (pi_live) {
        int rc = stock_pi_finish();
        pi_live = rc < 0;
        if (!fault) fault = PI_FAILED;
    }
    if (sd_live && !pi_live) {
        uint32_t status;
        sd_live = !stock_sd_status(true, &status);
        if (!fault) fault = SD_FAILED;
    }
    stats.drain += tick() - begin;
    pending.state = EMPTY;
    plan.valid = false;
    if (dropped && !fault) fault = BAD_PLAN;
    return !pi_live && !sd_live;
}
