#ifndef T64_V8_IMAGE_C_AHEAD_H
#define T64_V8_IMAGE_C_AHEAD_H
#include <stddef.h>

/* Opt-in, single-owner extension to v8_image_c.h. Insert after v8c_command.
 * Only the next bypassed band of the same batch may use the vacated V8C_CART.
 * V8C_AHEAD_DOWN adds 37/53-sector down to the 56-sector gate/up path.
 * The guest checks the exact role, row, expert and layer and releases
 * the current RDRAM packet after its last SP DMA and fold, before joining.
 * There is no other cart traffic between submit and join except CMD polls.
 * The guest charges submit and optional samples outside the reader. */
static struct {
    struct v8_image_c *owner;
    uint32_t lba, posted;
    bool ready;
#ifdef V8C_AHEAD_DOWN
    uint8_t sectors;
#endif
} v8c_ahead;

static inline bool v8c_ahead_pending(void)
{
    return v8c_ahead.owner != NULL;
}

static inline void v8c_ahead_expect(struct v8_image_c *c, uint32_t lba, uint32_t sectors)
{
    /* Safe at the entrance to every read, including synchronous misses. */
    if (!v8c_ahead_pending()) return;
#ifdef V8C_AHEAD_DOWN
    const uint32_t expected = v8c_ahead.sectors;
#else
    const uint32_t expected = 56;
#endif
    if (v8c_ahead.owner != c || v8c_ahead.lba != lba || sectors != expected)
        v8c_retain(v8c_ahead.owner, 210);
}

static inline void v8c_ahead_check(struct v8_image_c *c)
{
    if (!c->active || !c->acquired || c->failure || c->quiesced ||
        c->calls != c->armed || c->calls != c->restored ||
        sc64aux_pi_reset_count() != c->epoch || v8c_tuple() != V8C_BOOT)
        v8c_retain(c, 211);
}

static inline int v8c_ahead_submit(struct v8_image_c *c, uint32_t lba, uint32_t sectors)
{
    if (v8c_ahead_pending()) v8c_retain(v8c_ahead.owner, 212);
    if (!c || !c->active || !c->acquired || c->failure) return -1;
    bool supported = sectors == 56;
#ifdef V8C_AHEAD_DOWN
    supported = supported || sectors == 37 || sectors == 53;
#endif
    if (!supported || lba < V8C_PACKED_FIRST || !v8c_admitted(lba, sectors))
        return v8c_fail(c, 213);
    v8c_ahead_check(c);
    /* The FPGA ignores argument and command writes while pending. Finish I
     * before touching either argument for s. No command IRQ request. */
    if (!v8c_command(c, 'I', lba, 0) || (c->last_sd & 0xffu) != 'I')
        v8c_retain(c, 214);
    v8c_poke(c, V8C_ARG0, V8C_CART);
    v8c_poke(c, V8C_ARG1, sectors);
    v8c_ahead.owner = c;
    v8c_ahead.lba = lba;
#ifdef V8C_AHEAD_DOWN
    v8c_ahead.sectors = sectors;
#endif
    v8c_ahead.ready = false;
    v8c_ahead.posted = v8c_clock();
    v8c_poke(c, V8C_CMD, 's');
    return 0;
}

/* One boot-profile status sample. 0 busy, 1 successful completion. No
 * observed busy edge is required. Polling never publishes or consumes. */
static inline int v8c_ahead_poll(struct v8_image_c *c)
{
    if (!v8c_ahead_pending() || v8c_ahead.owner != c)
        v8c_retain(v8c_ahead_pending() ? v8c_ahead.owner : c, 215);
    v8c_ahead_check(c);
    uint32_t status = v8c_peek(c, V8C_CMD);
    c->last_sd = status;
    if ((status & 0x400000ffu) != 's' || sc64aux_pi_reset_count() != c->epoch)
        v8c_retain(c, 216);
    if (status & 0x80000000u) {
        if (v8c_ahead.ready || v8c_clock() - v8c_ahead.posted >= TICKS_FROM_MS(6500))
            v8c_retain(c, 217);
        return 0;
    }
    v8c_ahead.ready = true;
    return 1;
}

/* Call in the matching read instead of the blocking I+s and ++stages.
 * The existing cache, mode-6 PI, restore and publication path follows.
 * Rebase the caller's t=selected=ready after this function returns. */
static inline int v8c_ahead_join(struct v8_image_c *c, uint32_t lba, uint32_t sectors)
{
    if (!v8c_ahead_pending()) v8c_retain(c, 215);
    v8c_ahead_expect(c, lba, sectors);
    uint32_t start = v8c_clock();
    while (!v8c_ahead_poll(c)) {}
    c->sd_ticks += v8c_clock() - start;
    ++c->stages;
    v8c_ahead.owner = NULL;
    return 0;
}

/* Before any handback commands, including on a failed consumer. */
static inline void v8c_ahead_finish(struct v8_image_c *c)
{
    if (v8c_ahead_pending()) {
        if (v8c_ahead.owner != c) v8c_retain(v8c_ahead.owner, 215);
        v8c_retain(c, 218);
    }
}
#endif
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79 */
