/* The logical plan lasts until the next ordinary callback; a pending SD owner
 * can last longer, across PI and the current CPU consumer. */
static struct {
    struct ahead_request current, next;
    bool valid;
} plan;
static struct {
    struct ahead_request request;
    unsigned page;
    bool valid;
} pending;
static uint64_t dual_issued, dual_joined, dual_paired, dual_abandoned, dual_issue_ticks;
static bool drain_pending;

static void invalidate_dual(void)
{
    plan.valid = false;
    if (pending.valid) {
        pending.valid = false;
        pending.request = (struct ahead_request){0};
        drain_pending = true;
        ++dual_abandoned;
    }
}

static bool same_request(struct ahead_request req, bool direct, void *dst,
                         uint32_t lba, uint32_t count)
{
    return direct && req.dst == dst && req.lba == lba && req.count == count;
}

int tb_dual_offer(struct ahead_request current, struct ahead_request next)
{
    if (fast_error)
        return -1;
    if (plan.valid) {
        fast_error = FAST_SD;
        return -1;
    }
    if (dual_available &&
        use_fast(true, true, (uintptr_t)current.dst, current.lba, current.count) &&
        use_fast(true, true, (uintptr_t)next.dst, next.lba, next.count)) {
        plan.current = current;
        plan.next = next;
        plan.valid = true;
    }
    return 0;
}

static int dual_read(void *dst, uint32_t lba, uint32_t count, bool direct)
{
    const bool carried = pending.valid;
    if ((carried && !same_request(pending.request, direct, dst, lba, count)) ||
        (plan.valid && !same_request(plan.current, direct, dst, lba, count))) {
        fast_error = FAST_SD;
        return -1;
    }
    const unsigned page = carried ? pending.page : 0;
    uint32_t status;
    if ((!carried && stage_begin(lba, count, page)) || !sc_join(&status)) {
        fast_error = fast_error ? fast_error : FAST_SD;
        return -1;
    }
    pending.valid = false;
    dual_joined += carried;
    if (plan.valid) {
        const uint64_t begin = tick();
        const unsigned other = page ^ 1u;
        plan.valid = false;
        const int rc = stage_begin(plan.next.lba, plan.next.count, other);
        dual_issue_ticks += tick() - begin;
        if (rc)
            return -1;
        pending.request = plan.next;
        pending.page = other;
        pending.valid = true;
        ++dual_issued;
    }
    /* PI always consumes the successfully joined old page. This routine
     * restores the boot tuple and FAST off before returning. */
    if (stage_pi(dst, count, page))
        return -1;
    dual_paired += pending.valid;
    return 0;
}

static void dual_discard(void)
{
    invalidate_dual();
    if (drain_pending) {
        uint32_t status;
        drain_pending = false;
        /* May retire an old command; never publish it or start another. */
        cleanup_blocked = !sc_idle(&status);
        if (!fast_error)
            fast_error = FAST_SD;
    }
}
