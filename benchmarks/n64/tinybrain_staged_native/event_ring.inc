/* T64 generic recorder backend. The generated adapter supplies C0, PI and USB.
 * Author: Codex (GPT-6.2 Sol), thread 01a2cd26-b088-7bd3-a448-15cd6a419db9. */
struct t64er_event { uint32_t tick, id, meta; };
_Static_assert(sizeof(struct t64er_event) == 12, "recorder wire stride");
static _Alignas(64) struct t64er_event t64er_ring[ER_CAP] __attribute__((section(".bss.event_ring")));
static struct t64er_anchor { uint32_t mark, lo, cart, hi; } t64er_anchor[16];
static uint32_t t64er_base, t64er_elapsed, t64er_next, t64er_used, t64er_bad, t64er_anchors;
static volatile bool t64er_live;
static bool t64er_open, t64er_closed;
static volatile const unsigned t64er_record __attribute__((section(".data.t64er_controls"))) = ER_RECORD;

static inline uint32_t t64er_now(void)
{
    uint32_t t;
    __asm__ volatile(".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\n.set pop"
                     : "=r"(t) :: "memory");
    return t;
}

static inline uint32_t t64er_hold(void)
{
    uint32_t status = C0_STATUS();
    C0_WRITE_STATUS(status & ~1u);
    __asm__ volatile("nop\nnop\nnop\nnop" ::: "memory");
    return status;
}

/* A foreground producer or the PI handler. Callers may supply an earlier
 * hardware-observation timestamp, so emission order need not be time order. */
void __attribute__((noinline)) t64er_at(uint32_t absolute, unsigned resource,
                                    unsigned kind, uint32_t id, uint32_t bytes)
{
    if (!t64er_live) return;
    uint32_t status = t64er_hold();
    uint32_t ordinal = t64er_next++;
    if (ordinal - ER_FIRST < ER_CAP) {
        uint32_t tick = absolute - t64er_base;
        if (bytes >= (1u << 24) || tick >= 0x80000000u) {
            ++t64er_bad;
            /* Preserve the ordinal and keep subsequent rows decodable. */
            t64er_ring[t64er_used++] = (struct t64er_event){0, ordinal, 0};
        } else {
            t64er_ring[t64er_used++] = (struct t64er_event){
                tick, id, resource << 29 | kind << 24 | bytes
            };
        }
    }
    C0_WRITE_STATUS(status);
}

void t64er_put(unsigned resource, unsigned kind, uint32_t id, uint32_t bytes)
{
    if (t64er_live) t64er_at(t64er_now(), resource, kind, id, bytes);
}

static void t64er_sample_cart(unsigned marker)
{
    if (t64er_anchors == sizeof(t64er_anchor) / sizeof(*t64er_anchor)) return;
    uint32_t status = t64er_hold();
    /* PI is idle and register access already uses the boot tuple. */
    if (!(*PI_STATUS & 3u) && v8c_tuple() == V8C_BOOT) {
        uint32_t lo = t64er_now();
        uint32_t cart = v8c_read(0x1fff0058u);
        uint32_t hi = t64er_now();
        t64er_anchor[t64er_anchors++] = (struct t64er_anchor){marker, lo, cart, hi};
    }
    C0_WRITE_STATUS(status);
}

static void t64er_boundary(unsigned token, uint32_t phase_tick)
{
    uint32_t status = t64er_hold();
    if (t64er_open) {
        t64er_elapsed = phase_tick - t64er_base;
        t64er_live = false;
        t64er_open = false;
        t64er_closed = true;
    }
    if (token == ER_TOKEN && !t64er_closed) {
        t64er_base = phase_tick;
        t64er_open = true;
        t64er_live = t64er_record != 0;
    }
    C0_WRITE_STATUS(status);
    if (ER_CART) t64er_sample_cart(token);
}

static void t64er_report(void)
{
    if (ER_CART) t64er_sample_cart(128);
    debugf(TAG ",RING,v=1,i=%u,hz=46875000,base=%u,ticks=%u,first=%u,cap=%u,total=%u,rows=%u,bad=%u,closed=%u,record=%u\n",
           ER_TOKEN, (unsigned)t64er_base, (unsigned)t64er_elapsed, ER_FIRST, ER_CAP,
           (unsigned)t64er_next, (unsigned)t64er_used, (unsigned)t64er_bad,
           (unsigned)t64er_closed, t64er_record);
    for (unsigned i = 0; i < t64er_anchors; ++i)
        debugf(TAG ",RING_CLOCK,id=%u,lo=%u,cart=%u,hi=%u\n",
               (unsigned)t64er_anchor[i].mark, (unsigned)t64er_anchor[i].lo,
               (unsigned)t64er_anchor[i].cart, (unsigned)t64er_anchor[i].hi);
    static const char hex[] = "0123456789abcdef";
    const unsigned count = t64er_used;
    for (unsigned i = 0; i < count;) {
        unsigned at = i, n = 0;
        char buf[8 * 24 + 1];
        for (; i < count && i - at < 8; ++i) {
            const struct t64er_event *r = &t64er_ring[i];
            const uint32_t words[] = {r->tick, r->id, r->meta};
            for (unsigned j = 0; j < 3; ++j)
                for (int bit = 28; bit >= 0; bit -= 4)
                    buf[n++] = hex[(words[j] >> bit) & 15u];
        }
        buf[n] = 0;
        debugf(TAG ",RING_DATA,at=%u,%s\n", (unsigned)(ER_FIRST + at), buf);
    }
    /* Post-capture microprobe. Compare emitter disabled vs making stores into
     * freshly visited ring lines. Bracket the whole loop in the same clock. */
    const unsigned probes = ER_CAP < 64 ? ER_CAP : 64;
    unsigned samples[2];
    for (unsigned run = 0; run < 2; ++run) {
        t64er_next = ER_FIRST;
        t64er_used = 0;
        t64er_base = t64er_now();
        t64er_live = run != 0;
        uint32_t start = t64er_now();
        for (unsigned j = 0; j < probes; ++j) t64er_put(ER_CLOCK, ER_MARK, j, 0);
        samples[run] = t64er_now() - start;
    }
    t64er_live = false;
    debugf(TAG ",RING_END,rows=%u,probes=%u,disabled=%u,stores=%u\n",
           count, probes, samples[0], samples[1]);
}
