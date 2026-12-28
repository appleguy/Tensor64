static int dual_read(void *dst, uint32_t lba, uint32_t count, bool direct)
{
    const bool carried = pending.valid;
    if ((carried && !same_request(pending.request, direct, dst, lba, count)) ||
        (plan.valid && !same_request(plan.current, direct, dst, lba, count))) {
        fast_error = FAST_SD;
        return -1;
    }
    const unsigned page = carried ? pending.page : 0;
    const size_t entry = resident_find(lba, count);
    const bool pinned = entry < RESIDENT_COUNT;
    const bool hit = pinned && resident_live[entry];
    const uint32_t target = resident_target(entry, page);
    uint32_t status;
    if (hit && carried) {
        fast_error = FAST_SD;
        return -1;
    }
    if (!hit && ((!carried && stage_begin(lba, count, target)) || !sc_join(&status))) {
        fast_error = fast_error ? fast_error : FAST_SD;
        return -1;
    }
    pending.valid = false;
    dual_joined += carried;
    if (plan.valid) {
        plan.valid = false;
        const size_t next = resident_find(plan.next.lba, plan.next.count);
        /* An exact successor may be the currently joined pin itself. */
        if (next == RESIDENT_COUNT || (next != entry && !resident_live[next])) {
            const uint64_t begin = tick();
            const unsigned other = page ^ 1u;
            const int rc = stage_begin(plan.next.lba, plan.next.count,
                                       resident_target(next, other));
            dual_issue_ticks += tick() - begin;
            if (rc)
                return -1;
            pending.request = plan.next;
            pending.page = other;
            pending.valid = true;
            ++dual_issued;
        }
    }
    if (stage_pi(dst, count, target))
        return -1;
    if (pinned) {
        resident_live[entry] = true;
        resident_fills += !hit;
        resident_hits += hit;
        resident_sectors += hit ? count : 0;
    }
    dual_paired += pending.valid;
    return 0;
}
