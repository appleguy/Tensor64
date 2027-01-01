/* One speculative LIST slot in a certified cold first-token attention window. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

enum { LAYERS = 12, MARGIN = 2048, WIDTH = 128 };
enum { LIST = 0x1fff0050u, TAIL = 0x1fff0054u, RING = 0x1fff0800u };
enum { ON = 0x80000000u, BUSY = 0x8000u, SETTLED = 0x4000u };
enum { ECHO_MASK = 0xf000603fu, START133 = 0x5dd45353u };
enum { CHECK_GUARD = 4688u, SETTLE_LIMIT = 70312500u };

struct controller;
extern uint32_t h6_front, h6_early;
extern uint16_t h6_front_limit, h6_back_limit, h6_reads;
extern uint32_t h6_posted, h6_head, h6_joined, h6_base;
extern volatile uint32_t h6_sd_put, h6_sd_done, h6_pi_put, h6_pi_done;
extern volatile uint8_t h6_pi_busy, h6_extra_open, h6_gap_open;
#ifdef HEAD6_EMPTY_GAP
extern volatile uint32_t h6_gap_made;
extern uint32_t h6_calls, h6_stages, h6_armed, h6_restored;
extern volatile uint32_t h6_failure;
extern volatile uint8_t h6_quiesced;
extern void h6_queue_step(struct controller *, uint32_t);
#endif
extern uint32_t h6_phase;
extern uint8_t h6_rom_there;
extern struct controller h6_controller;
extern uint32_t h6_peek(struct controller *, uint32_t);
extern void h6_poke(struct controller *, uint32_t, uint32_t);
extern void h6_retain(struct controller *, unsigned);
extern void h6_disable_interrupts(void), h6_enable_interrupts(void);

#ifdef HEAD6_LIFECYCLE
struct head6_instruction {
    volatile uint32_t *address;
    uint32_t native, active;
};
extern const struct head6_instruction head6_patch_table[];
extern void head6_writeback(const volatile void *, unsigned);
extern void head6_invalidate_instruction(const volatile void *, unsigned);

static void set_hooks(bool enabled)
{
    h6_disable_interrupts();
    for (const struct head6_instruction *p = head6_patch_table; p->address; ++p)
        if (*p->address != (enabled ? p->native : p->active))
            h6_retain(&h6_controller, 254);
    for (const struct head6_instruction *p = head6_patch_table; p->address; ++p) {
        *p->address = enabled ? p->active : p->native;
        head6_writeback(p->address, sizeof(uint32_t));
        head6_invalidate_instruction(p->address, sizeof(uint32_t));
    }
    h6_enable_interrupts();
}

void head6_start_cold(void)
{
    set_hooks(true);
}
#endif

struct layer_log {
    unsigned front, back, queued, budget, reads, empty, done;
};
static struct {
    unsigned layer, completed, queued, first_front, observed_front, sampled;
    unsigned sample_after, capacity, budget, deadline, late, dropped;
#ifdef HEAD6_EMPTY_GAP
    unsigned filler_after, filler_checks, filler_retired;
    unsigned forced_checks, longest_boundary;
#endif
    bool enabled, disabled;
    struct layer_log layer_log[LAYERS];
} head = {.layer = LAYERS, .completed = HEAD_END, .queued = HEAD_END};
volatile uint32_t head6_pending __attribute__((section(".data"))) = 0;

#ifdef HEAD6_DIAG
enum {
    D_ENTER, D_INELIGIBLE, D_POSITION, D_PENDING, D_LAST, D_PI_BUSY, D_PI_QUEUE,
    D_SD_QUEUE, D_EXTRA, D_GAP, D_LIST, D_ROOM, D_BUDGET, D_SECTORS,
    D_RECHECK_BUSY, D_RECHECK_FRONT, D_POST, D_COUNT
};
static unsigned diag[D_COUNT];
#define DIAG(reason) (++diag[reason])
#else
#define DIAG(reason) ((void)0)
#endif

static uint32_t count(void)
{
    uint32_t ticks;
    __asm__ volatile("mfc0 %0,$9" : "=r"(ticks));
    return ticks;
}

static unsigned min(unsigned a, unsigned b)
{
    return a < b ? a : b;
}

static unsigned distance(unsigned end, unsigned start)
{
    return end > start ? end - start : 0;
}

static void limits(void)
{
    h6_back_limit = head.queued;
    h6_front_limit = min(HEAD_SPLIT, head.queued);
}

void head6_init_state(void)
{
    limits();
}

static bool legacy_gap_owns_list(void)
{
#ifdef HEAD6_EMPTY_GAP
    return h6_gap_open && h6_gap_made;
#else
    return h6_gap_open;
#endif
}

static bool idle(void)
{
    return !h6_pi_busy && h6_pi_done == h6_pi_put && h6_sd_done == h6_sd_put &&
           !h6_extra_open && !legacy_gap_owns_list() && h6_head == h6_posted;
}

#ifdef HEAD6_EMPTY_GAP
static bool filler_can_retire(void)
{
    return h6_extra_open && !head6_pending && !h6_pi_busy && !legacy_gap_owns_list() &&
           h6_pi_done == h6_pi_put && h6_sd_done == h6_sd_put &&
           !(*(volatile const uint32_t *)0xa4600010u & 3u);
}

static void retire_filler(uint32_t now)
{
    if ((int32_t)(now - head.filler_after) < 0 && head.filler_checks)
        return;
    if (!filler_can_retire())
        return;
    h6_disable_interrupts();
    if (filler_can_retire()) {
        ++head.filler_checks;
        head.filler_after = now + 4 * CHECK_GUARD;
        uint32_t status = h6_peek(&h6_controller, LIST);
        unsigned tail = h6_posted & 63u;
        if ((status & (ECHO_MASK | BUSY | 0x003f0000u)) ==
            (ON | (tail << 16) | tail)) {
            h6_queue_step(&h6_controller, count());
            head.filler_retired += !h6_extra_open;
        }
    }
    h6_enable_interrupts();
}
#endif

#ifdef HEAD6_DIAG
static unsigned idle_reason(void)
{
    if (h6_pi_busy) return D_PI_BUSY;
    if (h6_pi_done != h6_pi_put) return D_PI_QUEUE;
    if (h6_sd_done != h6_sd_put) return D_SD_QUEUE;
    if (h6_extra_open) return D_EXTRA;
    if (legacy_gap_owns_list()) return D_GAP;
    if (h6_head != h6_posted) return D_LIST;
    return D_COUNT;
}
#endif

static unsigned service_ticks(unsigned sectors)
{
    /* A single, nonjoining descriptor, including a distant card start. */
    return START_TICKS + SECTOR_TICKS * sectors;
}

static void boundary(unsigned layer, unsigned serial_bytes)
{
    unsigned front = head.observed_front;
    if (layer == 0)
        head.first_front = front;
    unsigned remaining = LAYERS - layer;
    unsigned ordinary = layer ? distance(front, head.first_front) * remaining / layer : 0;
    unsigned gap = distance(head.queued, h6_front);
    unsigned budget = min(gap, distance(gap + MARGIN, ordinary));
    unsigned per_layer = layer ? head.sampled / layer : serial_bytes / SECTOR_BOUND_BYTES;
    unsigned after_this = per_layer * (remaining > 1 ? remaining - 2 : 0);
    head.enabled |= budget > after_this;
    head.budget = budget;
    head.layer = layer;
    head.layer_log[layer] = (struct layer_log){
        .front = front, .back = head.completed, .queued = head.queued, .budget = budget,
    };
}

static void discard(void)
{
    /* Only our descriptor was outstanding. Lift the software counters to the
     * next multiple of 64, preserving every ordinary queue-relative ordinal
     * when the reopened hardware ring resets to slot zero. */
    h6_poke(&h6_controller, LIST, 0);
    uint32_t deadline = count() + SETTLE_LIMIT;
    while ((h6_peek(&h6_controller, LIST) & (ON | BUSY | SETTLED)) != SETTLED) {
        if ((int32_t)(count() - deadline) >= 0)
            h6_retain(&h6_controller, 252);   /* Card itself failed to settle. */
    }
    h6_poke(&h6_controller, LIST, START133);
    if (h6_peek(&h6_controller, LIST) != ON)
        h6_retain(&h6_controller, 252);       /* Card itself failed to reopen. */
    unsigned delta = -h6_head & 63u;
    h6_head += delta;
    h6_posted = h6_head;
    h6_base += delta;
    h6_joined += delta;
    head.queued = head.completed;
    head6_pending = false;
    head.disabled = true;
    ++head.dropped;
    limits();
}

/* A normal queue visit never observes the speculative slot. Once HEAD has
 * retired it we publish the suffix and move the queue's absolute base. */
static void service(bool force)
{
    unsigned tail = (h6_head + 1u) & 63u;
    uint32_t status = h6_peek(&h6_controller, LIST);
    unsigned frontier = status >> 16 & 63u;
    struct layer_log *log = head.layer_log + head.layer;

    if ((status & ECHO_MASK) != (ON | tail)) {
        discard();
    } else if (frontier == tail) {
#ifdef HEAD6_EMPTY_GAP
        if (h6_joined == h6_posted) {
            /* A parked native queue has no drain to claim this completion. */
            ++h6_joined;
            ++h6_calls;
            ++h6_armed;
            ++h6_restored;
        }
        ++h6_stages;
#endif
        ++h6_head;
        ++h6_posted;
        ++h6_base;
        head.completed = head.queued;
        head6_pending = false;
        ++log->done;
    } else if (force || frontier != (h6_head & 63u)) {
        discard();
    } else {
        ++log->empty;
        head.deadline = count() + CHECK_GUARD;
    }
}

#ifdef HEAD6_EMPTY_GAP
static void require_pi_idle(void)
{
    const volatile uint32_t *status = (const volatile uint32_t *)0xa4600010u;
    uint32_t deadline = count() + 2 * 46875;
    for (;;) {
        uint32_t flags = *status;
        if (flags & 4u) {
            h6_failure = 100;
            break;
        }
        if (!(flags & 3u))
            return;
        if ((int32_t)(count() - deadline) >= 0) {
            h6_failure = 101;
            break;
        }
    }
    /* A PI fault keeps its timing and ownership. */
    h6_quiesced = 0;
    for (;;) {}
}
#endif

void head6_before_step(void)
{
    if (head6_pending && (h6_sd_put != h6_sd_done || h6_pi_put != h6_pi_done)) {
#ifdef HEAD6_EMPTY_GAP
        require_pi_idle();
#endif
        service(true);
    }
}

void head6_before_boundary(void)
{
    if (!head6_pending)
        return;
#ifdef HEAD6_EMPTY_GAP
    uint32_t started = count();
#endif
    h6_disable_interrupts();
#ifdef HEAD6_EMPTY_GAP
    require_pi_idle();
#else
    while (*(volatile uint32_t *)0xa4600010u & 3u) {}
#endif
    if (head6_pending)
        service(true);
    h6_enable_interrupts();
#ifdef HEAD6_EMPTY_GAP
    ++head.forced_checks;
    unsigned elapsed = count() - started;
    if (elapsed > head.longest_boundary)
        head.longest_boundary = elapsed;
#endif
}

void head6_after_launch(unsigned layer, unsigned visit, unsigned shape, unsigned bytes)
{
    DIAG(D_ENTER);
    unsigned position = visit >> 16, band = visit & 0xffffu;
    unsigned positions = shape >> 16, bands = shape & 0xffffu;
    if (h6_rom_there || h6_phase != 1 || head.disabled || layer >= LAYERS ||
        position >= positions || band >= bands || !bytes) {
        DIAG(D_INELIGIBLE);
        return;
    }

    /* Position zero has earlier attention work unless this is its final band.
     * The last layer does not have a certified fixed-demand boundary. */
    unsigned left = (positions - position) * bands - band - 1;
    if (!position && band + 1 != bands) {
        DIAG(D_POSITION);
        return;
    }

    uint32_t now = count();
#ifdef HEAD6_EMPTY_GAP
    if (layer + 1 < LAYERS && left * bytes > RESERVE_BYTES)
        retire_filler(now);
#endif
#ifdef HEAD6_DIAG
    unsigned reason = idle_reason();
    bool empty = reason == D_COUNT;
#else
    bool empty = idle();
#endif
    if (empty)
        head.observed_front = h6_front;
    if (layer != head.layer)
        boundary(layer, positions * bands * bytes);
    if (head6_pending) {
        DIAG(D_PENDING);
        if (empty && (int32_t)(now - head.deadline) >= 0) {
            h6_disable_interrupts();
            if (head6_pending && idle())
                service(false);
            h6_enable_interrupts();
        }
        return;
    }
    if (layer + 1 >= LAYERS) {
        DIAG(D_LAST);
        return;
    }

    unsigned room = distance(left * bytes, RESERVE_BYTES) / SECTOR_BOUND_BYTES;
    if (!empty || !room) {
#ifdef HEAD6_DIAG
        if (!empty) DIAG(reason);
        else DIAG(D_ROOM);
#endif
        return;
    }
    if ((int32_t)(now - head.sample_after) >= 0 || !head.sampled) {
        unsigned sample = min(WIDTH, room);
        head.sampled += sample;
        head.sample_after = now + service_ticks(sample) + CHECK_GUARD;
    }
    if (!head.enabled || !head.budget) {
        DIAG(D_BUDGET);
        return;
    }

    unsigned end = head.completed;
    unsigned lower = end > HEAD_SPLIT ? HEAD_SPLIT : 0;
    unsigned sectors = min(min(WIDTH, room), min(head.budget, distance(end, h6_front)));
    sectors = min(sectors, end - lower);
    if (!sectors) {
        DIAG(D_SECTORS);
        return;
    }
    unsigned first = end - sectors;
    unsigned source = first >= HEAD_SPLIT ? PREVIEW_ADJUST + first * 512u : ROWS_BASE + first * 512u;

    h6_disable_interrupts();
    if (!idle()) {
        DIAG(D_RECHECK_BUSY);
    } else if (first < h6_front) {
        DIAG(D_RECHECK_FRONT);
    } else {
        unsigned job = RING + 16u * (h6_head & 63u);
        h6_poke(&h6_controller, job, ((sectors - 1u) << 4) | 5u);
        h6_poke(&h6_controller, job + 4, source - 0x10000000u);
        h6_poke(&h6_controller, job + 8, sectors * 512u);
        h6_poke(&h6_controller, job + 12, HEAD_LBA + first);
        head.deadline = count() + service_ticks(sectors) + CHECK_GUARD;
        head6_pending = true;
        head.queued = first;
        head.budget -= sectors;
        limits();
        ++head.layer_log[layer].reads;
        ++h6_reads;
        DIAG(D_POST);
        h6_poke(&h6_controller, TAIL, (h6_head + 1u) & 63u);
    }
    h6_enable_interrupts();
}

void head6_output(unsigned front)
{
    if (h6_rom_there || h6_phase != 1) {
        h6_early = front;
        return;
    }
    head6_before_boundary();
    head.late = distance(head.completed, front);
    h6_early = HEAD_END - head.late;
#ifdef HEAD6_LIFECYCLE
    head.budget = 0;
    head.enabled = false;
#endif
}

#ifdef HEAD6_LIFECYCLE
void head6_retire(void)
{
    /* pv_fetch joined the ordinary prefix to the completed suffix. Publish
       that full prefix before the native IRQ path regains its static bounds. */
    h6_front = HEAD_END;
    set_hooks(false);
}
#endif

void head6_report(void)
{
    if (h6_rom_there)
        return;
    for (unsigned i = 0; i < LAYERS; ++i) {
        const struct layer_log *log = head.layer_log + i;
        fprintf(stderr, "TBDS,HEAD6,l=%u,front=%u,back=%u,queued=%u,budget=%u,reads=%u,empty=%u,done=%u\n",
                i, log->front, log->back, log->queued, log->budget, log->reads, log->empty, log->done);
    }
    fprintf(stderr, "TBDS,HEAD6END,late=%u,dropped=%u\n", head.late, head.dropped);
#ifdef HEAD6_EMPTY_GAP
    fprintf(stderr, "TBDS,HEAD6FILLER,checks=%u,retired=%u\n",
            head.filler_checks, head.filler_retired);
    fprintf(stderr, "TBDS,HEAD6BOUNDARY,checks=%u,max_ticks=%u\n",
            head.forced_checks, head.longest_boundary);
#endif
#ifdef HEAD6_DIAG
    fprintf(stderr,
            "TBDS,HEAD6SKIP,enter=%u,ineligible=%u,position=%u,pending=%u,last=%u,"
            "pi_busy=%u,pi_queue=%u,sd_queue=%u,extra=%u,gap=%u,list=%u,room=%u,"
            "budget=%u,sectors=%u,recheck_busy=%u,recheck_front=%u,post=%u\n",
            diag[D_ENTER], diag[D_INELIGIBLE], diag[D_POSITION], diag[D_PENDING],
            diag[D_LAST], diag[D_PI_BUSY], diag[D_PI_QUEUE], diag[D_SD_QUEUE],
            diag[D_EXTRA], diag[D_GAP], diag[D_LIST], diag[D_ROOM], diag[D_BUDGET],
            diag[D_SECTORS], diag[D_RECHECK_BUSY], diag[D_RECHECK_FRONT], diag[D_POST]);
#endif
}

/* — t64-build (gpt-6.2-sol, medium) */
