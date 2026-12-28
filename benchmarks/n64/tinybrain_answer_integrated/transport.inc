extern int tb_landing_id(const void *dst, unsigned bytes);

enum source_kind { SCRATCH, RESIDENT_FILL, RESIDENT_HIT, SOURCE_KINDS };
enum transfer_state { EMPTY, SD_PENDING, CART_READY, PI_OWNED, RAM_READY };

struct transfer {
    struct ahead_request request;
    uint32_t cart;
    size_t entry;
    enum source_kind kind;
    enum transfer_state state;
};

static struct {
    struct ahead_request current, next;
    bool valid;
} plan;
static struct transfer pending;
static bool drain_pending;
static uint64_t dual_issued, dual_joined, dual_paired, dual_abandoned, dual_issue_ticks;

/* MANIFEST */

static uint64_t launches[SOURCE_KINDS], launch_bytes[SOURCE_KINDS];
static uint64_t paired_launches, sd_checks, pi_checks, progress_ticks, terminal_ticks;
static uint64_t copy_count, copy_ticks;

static void invalidate_dual(void)
{
    plan.valid = false;
    if (pending.state != EMPTY)
        ++dual_abandoned;
    pending = (struct transfer){0};
    resident_clear();
    resident_bound = false;
}

static bool same_request(struct ahead_request req, bool direct, void *dst,
                         uint32_t lba, uint32_t count)
{
    return direct && req.dst == dst && req.lba == lba && req.count == count;
}

int tb_dual_offer(struct ahead_request current, struct ahead_request next)
{
    if (fast_error || plan.valid || pending.state == PI_OWNED) {
        if (!fast_error)
            fast_error = FAST_PI;
        return -1;
    }
    if (!dual_available ||
        !use_fast(true, true, (uintptr_t)current.dst, current.lba, current.count) ||
        !use_fast(true, true, (uintptr_t)next.dst, next.lba, next.count))
        return 0;

    const int current_band = tb_landing_id(current.dst, current.count * SD_SECTOR);
    const int next_band = tb_landing_id(next.dst, next.count * SD_SECTOR);
    if (current_band < 0 || next_band < 0 || current_band == next_band)
        return 0;

    plan.current = current;
    plan.next = next;
    plan.valid = true;
    return 0;
}

static int select_source(struct transfer *next, struct ahead_request request,
                         const struct transfer *previous)
{
    const unsigned page = previous && previous->cart == CART;
    size_t entry = resident_find(request.lba, request.count);
    if (entry < RESIDENT_COUNT && previous && previous->entry == entry &&
        previous->state != RAM_READY && !resident_live[entry])
        entry = RESIDENT_COUNT; /* A cold pin currently leased by PI cannot be overwritten. */

    const bool hit = entry < RESIDENT_COUNT && resident_live[entry];
    *next = (struct transfer){
        .request = request, .cart = resident_target(entry, page), .entry = entry,
        .kind = hit ? RESIDENT_HIT : entry < RESIDENT_COUNT ? RESIDENT_FILL : SCRATCH,
        .state = hit ? CART_READY : SD_PENDING
    };
    if (hit)
        return 0;

    if (drain_pending || stage_begin(request.lba, request.count, next->cart)) {
        fast_error = fast_error ? fast_error : FAST_SD;
        return -1;
    }
    drain_pending = true;
    return 0;
}

static int confirm_sd(struct transfer *owner, uint32_t status)
{
    drain_pending = (status & 0x80000000u) != 0;
    if (drain_pending || (status & 0x40000000u)) {
        fast_error = FAST_SD;
        return -1;
    }
    owner->state = CART_READY;
    return 0;
}

static void publish(struct transfer *owner)
{
    if (owner->kind == RESIDENT_FILL) {
        resident_live[owner->entry] = true;
        ++resident_fills;
    } else if (owner->kind == RESIDENT_HIT) {
        ++resident_hits;
        resident_sectors += owner->request.count;
    }
    owner->state = RAM_READY;
}

static int finish_pi(void)
{
    if (!band_dma_finish()) {
        fast_error = FAST_PI;
        return -1;
    }
    publish(&pending);
    return 0;
}

int tb_band_progress(bool terminal, bool paired_q4)
{
    if (!TB_RDRAM_OVERLAP || pending.state == EMPTY || pending.state == RAM_READY)
        return 0;
    const uint64_t start = tick();
    int rc = 0;
    if (pending.state == PI_OWNED) {
        if (!terminal)
            ++pi_checks;
        if (terminal || !band_pi_busy())
            rc = finish_pi();
    } else if (!terminal) {
        if (pending.state == SD_PENDING) {
            ++sd_checks;
            const uint32_t status = band_sd_status();
            if (!(status & 0x80000000u))
                rc = confirm_sd(&pending, status);
        }
        if (!rc && pending.state == CART_READY) {
            const unsigned bytes = pending.request.count * SD_SECTOR;
            if (band_dma_begin(pending.request.dst, bytes, pending.cart)) {
                pending.state = PI_OWNED;
                ++launches[pending.kind];
                launch_bytes[pending.kind] += bytes;
                paired_launches += paired_q4;
            } else {
                fast_error = FAST_PI;
                rc = -1;
            }
        }
    }
    if (rc)
        invalidate_dual();
    if (terminal)
        terminal_ticks += tick() - start;
    else
        progress_ticks += tick() - start;
    return rc;
}

void tb_band_copy(void *dst, const void *src)
{
    const uint64_t start = tick();
    memcpy(dst, src, SD_SECTOR);
    copy_ticks += tick() - start;
    ++copy_count;
}

static int dual_read(void *dst, uint32_t lba, uint32_t count, bool direct)
{
    const bool carried = pending.state != EMPTY;
    if ((carried && !same_request(pending.request, direct, dst, lba, count)) ||
        (plan.valid && !same_request(plan.current, direct, dst, lba, count))) {
        fast_error = FAST_SD;
        return -1;
    }
    struct transfer current = pending;
    if (!carried && select_source(&current, (struct ahead_request){dst, lba, count}, NULL))
        return -1;
    if (current.state == SD_PENDING) {
        uint32_t status = 0x80000000u;
        const bool joined = sc_join(&status);
        if (confirm_sd(&current, status) || !joined) {
            fast_error = FAST_SD;
            return -1;
        }
    }
    if (current.state != CART_READY && current.state != RAM_READY) {
        fast_error = FAST_PI;
        return -1;
    }

    pending = (struct transfer){0};
    dual_joined += carried && current.kind != RESIDENT_HIT;
    if (plan.valid) {
        const uint64_t start = tick();
        plan.valid = false;
        const int rc = select_source(&pending, plan.next, &current);
        dual_issue_ticks += tick() - start;
        if (rc)
            return -1;
        dual_issued += pending.state == SD_PENDING;
    }
    if (current.state == CART_READY) {
        if (stage_pi(dst, count, current.cart))
            return -1;
        publish(&current);
        dual_paired += pending.state == SD_PENDING;
    }
    return 0;
}

static void dual_discard(void)
{
    if (pending.state == PI_OWNED) {
        band_dma_finish();
        fast_error = FAST_PI;
    }
    invalidate_dual();
    if (drain_pending) {
        uint32_t status;
        cleanup_blocked = !sc_idle(&status);
        drain_pending = cleanup_blocked;
        if (!fast_error)
            fast_error = FAST_SD;
    }
}
