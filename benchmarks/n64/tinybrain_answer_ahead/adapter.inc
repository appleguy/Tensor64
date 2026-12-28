/* Included after the pinned FAST declarations and before measured_read. */
static struct ahead_slot ahead;
static uint64_t ahead_issued, ahead_joined, ahead_issue_ticks, ahead_finish_ticks;
static uint64_t ahead_abandoned;
static bool ahead_needs_drain;

static void abandon_ahead(void)
{
    if (ahead.pending) {
        ahead.pending = false;
        ahead.owner = (struct ahead_request){0};
        ahead_needs_drain = true;
        ++ahead_abandoned;
    }
}

/* Modal ownership belongs to the native, extent-bound reader. No cart work
 * happens if that reader cannot map the next whole, direct request. */
int tb_answer_offer(struct ahead_request req)
{
    if (fast_error)
        return -1;
    if (ahead.pending) {
        abandon_ahead();
        fast_error = FAST_SD;
        return -1;
    }
    if (!use_fast(fast_available, true, (uintptr_t)req.dst, req.lba, req.count))
        return 0;

    uint64_t begin = tick();
    const int rc = stage_begin(req.lba, req.count);
    uint64_t elapsed = tick() - begin;
    /* Keep an accounting ticket on failure, with no publishable owner. */
    ahead = (struct ahead_slot){
        .owner = rc ? (struct ahead_request){0} : req,
        .issue_ticks = elapsed,
        .pending = true,
    };
    ahead_issued += rc == 0;
    ahead_issue_ticks += elapsed;
    return 0;
}

static int finish_ahead(void *dst, uint32_t lba, uint32_t count, bool direct)
{
    if (!ahead_matches(&ahead, direct, dst, lba, count)) {
        abandon_ahead();
        fast_error = FAST_SD;
        return -1;   /* Cleanup drains without publishing to this destination. */
    }
    if (stage_finish(dst, count)) {
        abandon_ahead();
        return -1;
    }
    ahead.pending = false;
    ++ahead_joined;
    return 0;
}

static void discard_ahead(void)
{
    abandon_ahead();
    if (ahead_needs_drain) {
        uint32_t status;
        cleanup_blocked = !sc_idle(&status);
        ahead_needs_drain = false;
        if (!fast_error)
            fast_error = FAST_SD;
    }
}
