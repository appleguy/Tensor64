#ifndef T64_V8_IMAGE_C_PAGES_H
#define T64_V8_IMAGE_C_PAGES_H

/* Opt in after ahead and head_pi. Exclusive ordinary Image C session, no
 * LIST, follower, or concurrent user of either guarded range. The caller
 * validates the actual grants, live manifest and bypass route before submit.
 * One completed SD page stays leased through the original reader's fused
 * PI and the last consumer. Only the independent FAST register may be
 * accessed while s is pending, apart from its own boot-profile CMD poll. */
enum { V8C_PAGE_B = 0x12010800u, V8C_PAGE_BYTES = 56u * 512u };
_Static_assert(V8C_CART == 0x12000200u && V8C_MAX == 128 &&
               V8C_CART + V8C_MAX * 512u + 4 <= V8C_PAGE_B - 4 &&
               V8C_PAGE_B + V8C_PAGE_BYTES + 4 <= 0x12020000u,
               "two disjoint guarded pages required");

struct v8c_page {
    uint32_t key, lba, sectors;
};
static struct {
    struct v8_image_c *owner;
    struct v8c_page pending, held;
    uint32_t epoch, guards[2], posted, calls;
    enum { V8P_EMPTY, V8P_READY, V8P_CLAIMED, V8P_JOINED } state;
} v8c_pages;

static inline bool v8c_pages_pending(void)
{
    return v8c_pages.pending.key != 0;
}
static inline bool v8c_pages_live(void)
{
    return v8c_pages_pending() || v8c_pages.state != V8P_EMPTY;
}
static inline uint32_t v8c_page_source(unsigned page)
{
    return page ? V8C_PAGE_B : V8C_CART;
}

static inline void v8c_pages_check(struct v8_image_c *c)
{
    if (v8c_pages.owner != c || c->epoch != v8c_pages.epoch ||
        v8c_hp_pending() || v8c_ahead_pending())
        v8c_retain(v8c_pages.owner ? v8c_pages.owner : c, 240);
    v8c_ahead_check(c);
}

static inline void v8c_pages_begin(struct v8_image_c *c)
{
    if (v8c_pages.owner) v8c_retain(v8c_pages.owner, 240);
    v8c_pages.owner = c;
    v8c_pages.epoch = c->epoch;
    v8c_pages_check(c);
    /* v8_image_c_begin and finish own the two outer guards of A. */
    v8c_pages.guards[0] = v8c_peek(c, V8C_PAGE_B - 4);
    v8c_pages.guards[1] = v8c_peek(c, V8C_PAGE_B + V8C_PAGE_BYTES);
}

/* key packs phase, layer, expert, band as four bytes. A wave starts
 * on A. Its only legal successor is the next band of the same wave. */
static inline void v8c_pages_submit(struct v8_image_c *c, uint32_t key,
                                    uint32_t lba, uint32_t sectors, unsigned page)
{
    v8c_pages_check(c);
    unsigned band = key & 255u;
    if (v8c_pages_pending() || v8c_pages.state == V8P_CLAIMED ||
        !(key >> 24) || (key >> 24) > 4 || ((key >> 16) & 255u) >= 12 ||
        ((key >> 8) & 255u) >= 24 || band >= 28 || page != (band & 1u) ||
        (band < 16 ? sectors != 56 : (sectors != 37 && sectors != 53)) ||
        lba < V8C_PACKED_FIRST || !v8c_admitted(lba, sectors))
        v8c_retain(c, 241);
    if (v8c_pages.state == V8P_EMPTY) {
        if (band != 0 && band != 16) v8c_retain(c, 242);
    } else if (key != v8c_pages.held.key + 1 || band == 16 ||
               sectors != v8c_pages.held.sectors || lba == v8c_pages.held.lba) {
        v8c_retain(c, 242);
    }
    v8c_pages.pending = (struct v8c_page){key, lba, sectors};
    if (!v8c_command(c, 'I', lba, 0) || (c->last_sd & 255u) != 'I')
        v8c_retain(c, 243);
    v8c_pages_check(c);
    v8c_poke(c, V8C_ARG0, v8c_page_source(page));
    v8c_poke(c, V8C_ARG1, sectors);
    v8c_pages.posted = v8c_clock();
    v8c_poke(c, V8C_CMD, 's');
}

/* Charge the caller's submit separately. Only the exposed wait goes into
 * the SD rail. A fast command may already have completed at first poll. */
static inline void v8c_pages_ready(struct v8_image_c *c, uint32_t key,
                                   uint32_t lba, uint32_t sectors, unsigned page)
{
    v8c_pages_check(c);
    if (v8c_pages.state != V8P_EMPTY || !key || page != (key & 1u) ||
        v8c_pages.pending.key != key || v8c_pages.pending.lba != lba ||
        v8c_pages.pending.sectors != sectors)
        v8c_retain(c, 244);
    uint32_t start = v8c_clock();
    do {
        c->last_sd = v8c_peek(c, V8C_CMD);
        if ((c->last_sd & 0x400000ffu) != 's' || sc64aux_pi_reset_count() != c->epoch ||
            v8c_clock() - v8c_pages.posted >= TICKS_FROM_MS(6500))
            v8c_retain(c, 245);
    } while (c->last_sd & 0x80000000u);
    c->sd_ticks += v8c_clock() - start;
    ++c->stages;
    v8c_pages.held = v8c_pages.pending;
    v8c_pages.pending = (struct v8c_page){0};
    v8c_pages.state = V8P_READY;
}

/* Called only for a validated nonresident mr_address result. No status
 * sample here. A pending CMD belongs to the successor, never this PI. */
static inline uint32_t v8c_pages_claim(struct v8_image_c *c, uint32_t key,
                                      uint32_t lba, uint32_t sectors)
{
    v8c_pages_check(c);
    if (v8c_pages.state != V8P_READY || v8c_pages.held.key != key ||
        v8c_pages.held.lba != lba || v8c_pages.held.sectors != sectors)
        v8c_retain(c, 246);
    v8c_pages.calls = c->calls;
    v8c_pages.state = V8P_CLAIMED;
    return v8c_page_source(key & 1u);
}

static inline void v8c_pages_join(struct v8_image_c *c, uint32_t key)
{
    v8c_pages_check(c);
    if (v8c_pages.state != V8P_CLAIMED || key != v8c_pages.held.key ||
        c->calls != v8c_pages.calls + 1 || (c->last_mode >> 16) != 0x5b06)
        v8c_retain(c, 247);
    v8c_pages.state = V8P_JOINED;
}

/* Caller certifies final SP, DMA and fold completion before release. */
static inline void v8c_pages_release(struct v8_image_c *c, uint32_t key)
{
    v8c_pages_check(c);
    if (v8c_pages.state != V8P_JOINED || key != v8c_pages.held.key)
        v8c_retain(c, 248);
    v8c_pages.held = (struct v8c_page){0};
    v8c_pages.state = V8P_EMPTY;
}

static inline void v8c_pages_finish(struct v8_image_c *c)
{
    if (!v8c_pages.owner) return;
    if (v8c_pages_live()) v8c_retain(v8c_pages.owner, 249);
    v8c_pages_check(c);
    if (v8c_peek(c, V8C_PAGE_B - 4) != v8c_pages.guards[0] ||
        v8c_peek(c, V8C_PAGE_B + V8C_PAGE_BYTES) != v8c_pages.guards[1])
        v8c_retain(c, 250);
    v8c_pages.owner = NULL;
}
#endif
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79 */
